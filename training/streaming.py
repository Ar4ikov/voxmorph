"""Block-streaming re-implementation of Beatrice 2 inference with explicit state I/O.

Upstream Beatrice (``beatrice_core``) only ships offline (whole-utterance) PyTorch code; its
official real-time engine is a closed C++ VST. This module rewrites the inference path so that

* one call processes one block of ``frames_per_block`` x 10 ms of audio at ``sample_rate``,
* every piece of memory (conv histories, attention caches, overlap-add tails, oscillator
  phase, noise counter) is an explicit tensor packed into a few flat ``state_*`` tensors,
* the graph only uses ONNX-friendly ops (no torch.fft, no NonZero/ScatterND/Loop, no RNG) so
  it exports with ``torch.onnx.export`` (opset 17) and runs in onnxruntime (CPU/CUDA/DirectML).

Mathematically it follows ``ConverterNetwork.forward`` (eval mode) exactly, except for:

1. the self-attention of the PhoneExtractor sees at most ``attn_window`` past positions per
   phase (offline it sees the whole utterance; training clips are 4 s = 100 positions),
2. noise excitation comes from a fixed pseudo-random table (``NOISE_TABLE_LEN`` samples)
   indexed by a counter state, and the oscillator starts at phase 0,
3. a pulse whose phase wraps exactly between two 10 ms frames is rendered with the IR of the
   later frame (sub-sample timing is preserved),
4. sample-rate conversion (``sample_rate`` -> 16 kHz analysis, 24 kHz synthesis -> ``sample_rate``)
   is done in-graph with windowed-sinc matrices (adds ~1 ms each way).

``deterministic_offline_patch`` makes the upstream offline model use the same noise table /
initial phase so the streaming rewrite can be verified sample-accurately against it.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_SR = 16000  # Beatrice analysis rate
OUT_SR = 24000  # Beatrice synthesis rate
HOP_IN = 160
HOP_OUT = 240
NOISE_TABLE_LEN = 1 << 17  # 5.46 s at 24 kHz
FRAME_GRID_SHIFT = 40  # samples @16 kHz: phone-extractor look-ahead (upstream pads 40 each side)
MAX_PULSES = 16  # pitch <= 55*2^(447/96) Hz ~ 1390 Hz -> <= 15 pulses per 10 ms frame
SUPPORTED_SAMPLE_RATES = (16000, 24000, 44100, 48000)


def noise_table(seed: int = 1234) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(NOISE_TABLE_LEN, generator=g)


# --------------------------------------------------------------------------------------------
# state packing


class StatePacker:
    """Packs many small state tensors into a few flat ``[1, N]`` tensors (one per group)."""

    def __init__(self):
        self.groups: dict[str, list[tuple[str, tuple[int, ...]]]] = {}
        self.offsets: dict[str, tuple[str, int, int, tuple[int, ...]]] = {}

    def add(self, group: str, name: str, shape: tuple[int, ...]):
        items = self.groups.setdefault(group, [])
        start = sum(int(np.prod(s)) for _, s in items)
        items.append((name, tuple(shape)))
        self.offsets[name] = (group, start, start + int(np.prod(shape)), tuple(shape))

    def sizes(self) -> dict[str, int]:
        return {g: sum(int(np.prod(s)) for _, s in items) for g, items in self.groups.items()}

    def unpack(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {}
        for name, (g, a, b, shape) in self.offsets.items():
            out[name] = tensors[g][:, a:b].reshape((1,) + shape)
        return out

    def pack(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        res = {}
        for g, items in self.groups.items():
            res[g] = torch.cat([values[n].reshape(1, -1) for n, _ in items], dim=1)
        return res


# --------------------------------------------------------------------------------------------
# helpers


def sinc_resample_matrix(sr_in: int, sr_out: int, frames: int, half_width_s: float = 0.001):
    """Causal windowed-sinc resampler for one block of ``frames`` x 10 ms.

    Returns (matrix [out_len, hist + in_len], hist, delay_out_samples). Output sample q of the
    current block (time q/sr_out - delay) is a weighted sum of the last ``hist`` history input
    samples followed by the ``in_len`` new ones. The 10 ms pattern repeats, so it is constant.
    """
    in_len = sr_in * frames // 100
    out_len = sr_out * frames // 100
    fc = 0.45 * min(sr_in, sr_out)
    hw = half_width_s
    # delay so that the newest output only needs inputs that already arrived
    delay = hw + 1.0 / sr_in
    delay_out = delay * sr_out
    hist = int(math.ceil((2 * hw + 2.0 / sr_in) * sr_in)) + 2
    n = np.arange(-hist, in_len)  # input indices relative to block start
    q = np.arange(out_len)
    t = q[:, None] / sr_out - delay - n[None, :] / sr_in  # seconds
    beta = 8.0
    w = np.where(np.abs(t) < hw, np.i0(beta * np.sqrt(np.clip(1 - (t / hw) ** 2, 0, 1))) / np.i0(beta), 0.0)
    h = 2 * fc * np.sinc(2 * fc * t) * w
    h = h / np.maximum(h.sum(1, keepdims=True), 1e-9)  # unit DC gain
    return torch.tensor(h, dtype=torch.float32), hist, delay_out


def sconv(x: torch.Tensor, hist: torch.Tensor | None, weight: torch.Tensor, bias, groups: int = 1):
    """Streaming conv1d: x [1,C,T] new frames, hist [1,C,k-1] previous inputs."""
    if hist is None or hist.shape[-1] == 0:
        return F.conv1d(x, weight, bias, groups=groups), hist
    full = torch.cat([hist, x], dim=2)
    y = F.conv1d(full, weight, bias, groups=groups)
    return y, full[:, :, -hist.shape[-1]:]


def eff_weight(m: nn.Module) -> torch.Tensor:
    return m.weight.detach().clone()


# --------------------------------------------------------------------------------------------
# streaming ConvNeXt stacks


class SStack(nn.Module):
    """Streaming ConvNeXtStack (after upstream ``merge_weights``)."""

    def __init__(self, stack: nn.Module, packer: StatePacker, group: str, prefix: str,
                 attn_window: int = 0, kv_const: torch.Tensor | None = None):
        super().__init__()
        self.s = stack
        self.prefix = prefix
        self.group = group
        ch = stack.embed.out_channels
        cin = stack.embed.in_channels
        k = stack.embed.kernel_size[0]
        packer.add(group, f"{prefix}.embed", (cin, k - 1))
        self.use_mha = stack.use_mha
        self.cross = stack.cross_attention
        for i, blk in enumerate(stack.convnext):
            kk = blk.dwconv.kernel_size[0]
            packer.add(group, f"{prefix}.b{i}", (ch, kk - 1))
            if self.use_mha and not self.cross:
                packer.add(group + "_kv", f"{prefix}.b{i}.k", (4 * attn_window, ch))
                packer.add(group + "_kv", f"{prefix}.b{i}.v", (4 * attn_window, ch))
        self.attn_window = attn_window
        if self.use_mha and self.cross:
            # precompute constant keys / values of the cross attention from the speaker embedding
            ks, vs = [], []
            for blk in stack.convnext:
                mha = blk.mha
                kv = F.linear(kv_const, mha.kv_projection.weight, mha.kv_projection.bias)  # [L, qk+vo]
                k_, v_ = kv.split([mha.qk_channels, mha.vo_channels], dim=1)
                L = kv.shape[0]
                ks.append(k_.view(L, mha.num_heads, mha.head_qk_channels).transpose(0, 1).contiguous())
                vs.append(v_.view(L, mha.num_heads, mha.head_vo_channels).transpose(0, 1).contiguous())
            self.register_buffer("cross_k", torch.stack(ks))  # [n_blocks, H, L, d]
            self.register_buffer("cross_v", torch.stack(vs))

    def block(self, i, blk, x, st, out_st, attn_bias=None, valid_out=None):
        if self.use_mha:
            identity = x
            n = blk.attn_norm(x.transpose(1, 2))  # [1,T,C]
            if self.cross:
                mha = blk.mha
                q = F.linear(n, mha.q_projection.weight, mha.q_projection.bias)
                T = q.shape[1]
                q = q.view(T, mha.num_heads, mha.head_qk_channels).transpose(0, 1)  # [H,T,d]
                att = torch.softmax(q @ self.cross_k[i].transpose(1, 2) / math.sqrt(mha.head_qk_channels), dim=-1)
                o = (att @ self.cross_v[i]).transpose(0, 1).reshape(1, T, mha.vo_channels)
                o = F.linear(o, mha.out_projection.weight, mha.out_projection.bias)
            else:
                mha = blk.mha
                C = mha.embed_dim
                H = mha.num_heads
                d = C // H
                qkv = F.linear(n, mha.in_proj_weight, mha.in_proj_bias)  # [1,T,3C]
                q, k, v = qkv.split(C, dim=2)
                T = q.shape[1]
                kname, vname = f"{self.prefix}.b{i}.k", f"{self.prefix}.b{i}.v"
                K = torch.cat([st[kname], k], dim=1)  # [1,L+T,C]
                V = torch.cat([st[vname], v], dim=1)
                Lc = st[kname].shape[1]
                out_st[kname] = K[:, -Lc:]
                out_st[vname] = V[:, -Lc:]
                qh = q.view(T, H, d).transpose(0, 1)
                Kh = K.view(Lc + T, H, d).transpose(0, 1)
                Vh = V.view(Lc + T, H, d).transpose(0, 1)
                att = torch.softmax(qh @ Kh.transpose(1, 2) / math.sqrt(d) + attn_bias, dim=-1)
                o = (att @ Vh).transpose(0, 1).reshape(1, T, C)
                o = F.linear(o, mha.out_proj.weight, mha.out_proj.bias)
            x = identity + o.transpose(1, 2)
        identity = x
        name = f"{self.prefix}.b{i}"
        xc = x if valid_out is None else x * valid_out
        y, out_st[name] = sconv(xc, st[name], blk.dwconv.weight, blk.dwconv.bias, groups=x.shape[1])
        y = y.transpose(1, 2)
        y = blk.norm(y)
        y = F.linear(y, blk.pwconv1.weight, blk.pwconv1.bias)
        y = F.gelu(y, approximate="tanh")
        y = F.linear(y, blk.pwconv2.weight, blk.pwconv2.bias)
        return identity + y.transpose(1, 2)

    def forward(self, x, st, out_st, attn_bias=None, valid_in=None, valid_out=None):
        """valid_in / valid_out: [1,1,T] masks of frames that exist (start-up frames before the
        stream start are zeroed before entering conv histories, matching offline zero padding)."""
        name = f"{self.prefix}.embed"
        if valid_in is not None:
            x = x * valid_in
        x, out_st[name] = sconv(x, st[name], self.s.embed.weight, self.s.embed.bias)
        x = self.s.norm(x.transpose(1, 2)).transpose(1, 2)
        for i, blk in enumerate(self.s.convnext):
            x = self.block(i, blk, x, st, out_st, attn_bias, valid_out)
        return self.s.final_layer_norm(x.transpose(1, 2)).transpose(1, 2)


# --------------------------------------------------------------------------------------------


@dataclass
class StreamConfig:
    sample_rate: int = 24000
    frames_per_block: int = 2
    attn_window: int = 100  # past positions per attention phase (x4 frames x 10 ms) = 4 s, the training context
    max_pulses: int = 12  # glottal pulses per 10 ms frame (12 -> f0 up to ~1.1 kHz incl. pitch shift)
    vq_mix: float = 0.0  # 0 = no kNN-style VQ of phone features, 1 = full VQ (upstream eval)
    speaker_id: int = 0
    formant_shift: float = 0.0


class StreamingBeatrice(nn.Module):
    def __init__(self, phone_extractor, pitch_estimator, net_g, cfg: StreamConfig):
        super().__init__()
        assert cfg.sample_rate in SUPPORTED_SAMPLE_RATES, cfg.sample_rate
        self.cfg = cfg
        Fb = cfg.frames_per_block
        self.F = Fb
        import sys

        b = sys.modules["beatrice_core"]  # loaded by beatrice_compat.load_module()
        # fresh copies (deepcopy fails on weight_norm'ed modules), then fold weights like upstream dump
        pe = b.PhoneExtractor().eval()
        pe.load_state_dict({k: v.detach().float().cpu() for k, v in phone_extractor.state_dict().items()})
        pe.remove_weight_norm()
        # only the backbone: upstream PhoneExtractor.merge_weights also folds the input LayerNorm
        # affine into the embed conv bias, which is wrong at zero-padded (start-up) positions
        pe.backbone.merge_weights()
        pi = b.PitchEstimator().eval()
        pi.load_state_dict({k: v.detach().float().cpu() for k, v in pitch_estimator.state_dict().items()})
        pi.merge_weights()
        sd = {k: v.detach().cpu() for k, v in net_g.state_dict().items()}
        ng = b.ConverterNetwork(nn.Module(), nn.Module(), sd["embed_speaker.weight"].shape[0],
                                net_g.pitch_bins, sd["embed_phone.weight"].shape[0], net_g.vq.topk)
        ng.load_state_dict(sd)
        ng = ng.float().eval().requires_grad_(False)
        ng.merge_weights()
        pe.requires_grad_(False)
        pi.requires_grad_(False)
        voc = ng.vocoder
        self.pe, self.pi, self.voc = pe, pi, voc
        self.embed_phone = ng.embed_phone
        self.embed_pitch_features = ng.embed_pitch_features
        self.register_buffer("emb_qpitch", ng.embed_quantized_pitch.weight.detach().clone())
        spk = torch.tensor([cfg.speaker_id])
        fidx = torch.tensor([int(round((cfg.formant_shift + 2.0) * 2.0))])
        self.register_buffer("emb_const", (ng.embed_speaker(spk) + ng.embed_formant_shift(fidx)).detach()[0][None, :, None])
        kv_const = ng.key_value_speaker_embedding(spk).view(
            ng.key_value_speaker_embedding_length, ng.key_value_speaker_embedding_channels).detach()
        if cfg.vq_mix > 0:
            cb = ng.vq.codebooks[cfg.speaker_id].float()
            self.register_buffer("vq_codebook", F.normalize(cb, dim=1))
            self.vq_topk = ng.vq.topk

        P = StatePacker()
        self.packer = P
        sr = cfg.sample_rate
        # input resampler sr -> 16k
        if sr != IN_SR:
            m, h, d_in = sinc_resample_matrix(sr, IN_SR, Fb)
            self.register_buffer("rs_in", m)
            P.add("audio", "rs_in_hist", (h,))
        else:
            d_in = 0.0
        # output resampler 24k -> sr
        if sr != OUT_SR:
            m, h, d_out = sinc_resample_matrix(OUT_SR, sr, Fb)
            self.register_buffer("rs_out", m)
            P.add("audio", "rs_out_hist", (h,))
        else:
            d_out = 0.0
        self.resampler_delay_s = d_in / IN_SR + d_out / sr
        P.add("audio", "hist16", (560,))
        P.add("audio", "ola_tail", (512,))
        P.add("audio", "noise_tail", (240,))
        P.add("audio", "pf_tail", (528,))
        P.add("audio", "scalars", (4,))  # osc phase, noise counter, attn frames seen, frames seen
        self.s_phone = SStack(pe.backbone, P, "phone", "pb", attn_window=cfg.attn_window)
        self.s_pitch = SStack(pi.backbone, P, "pitch", "pt")
        self.s_prenet = SStack(voc.prenet, P, "voc", "pre", kv_const=kv_const)
        self.s_ir = SStack(voc.ir_generator, P, "voc", "ir")
        self.s_ap = SStack(voc.aperiodicity_generator, P, "voc", "ap")
        self.s_pf = SStack(voc.post_filter_generator, P, "voc", "pf")

        # ---- constants
        Lc = 4 * cfg.attn_window
        i = torch.arange(Fb)[:, None]
        kk = torch.arange(Lc + Fb)[None, :]
        rel = (Lc + i) - kk
        allowed = (rel >= 0) & (rel % 4 == 0) & (rel // 4 < cfg.attn_window)
        self.register_buffer("attn_allowed", allowed.float())
        self.register_buffer("attn_kidx", kk.float())
        # pitch features: frame gather [F+1, 560] from the 560+160F buffer
        fr = torch.arange(Fb + 1)[:, None] * HOP_IN + torch.arange(560)[None, :]
        self.register_buffer("pf_frames_idx", fr)
        n = torch.arange(560, dtype=torch.float64)
        b = torch.arange(64, dtype=torch.float64)
        ang = 2 * math.pi * n[:, None] * b[None, :] / 560
        self.register_buffer("dft560_c", torch.cos(ang).float())
        self.register_buffer("dft560_s", (-torch.sin(ang)).float())
        self.register_buffer("ones304", torch.ones(1, 1, 304))
        self.register_buffer("cos_win560", torch.signal.windows.cosine(560))
        # IR synthesis
        bb = torch.arange(257, dtype=torch.float64)
        mm = torch.arange(512, dtype=torch.float64)
        wgt = torch.full((257,), 2.0, dtype=torch.float64)
        wgt[0] = 1.0
        wgt[256] = 1.0
        ang = 2 * math.pi * bb[:, None] * mm[None, :] / 512
        self.register_buffer("irfft512_r", (wgt[:, None] * torch.cos(ang) / 512).float())
        self.register_buffer("irfft512_i", (-wgt[:, None] * torch.sin(ang) / 512).float())
        self.register_buffer("bins257", torch.arange(257, dtype=torch.float32))
        ph = torch.zeros(257)
        ph[1::2] = math.pi
        self.register_buffer("phase_offset", ph)
        # noise
        self.register_buffer("noise_table", noise_table())
        n = torch.arange(480, dtype=torch.float64)
        b = torch.arange(241, dtype=torch.float64)
        ang = 2 * math.pi * n[:, None] * b[None, :] / 480
        self.register_buffer("dft480_c", torch.cos(ang).float())
        self.register_buffer("dft480_s", (-torch.sin(ang)).float())
        wgt = torch.full((241,), 2.0, dtype=torch.float64)
        wgt[0] = 1.0
        wgt[240] = 1.0
        self.register_buffer("irfft480_r", (wgt[:, None] * torch.cos(ang.T) / 480).float())
        self.register_buffer("irfft480_i", (-wgt[:, None] * torch.sin(ang.T) / 480).float())
        self.register_buffer("hann480", torch.hann_window(480))
        self.register_buffer("ola_idx_base", torch.arange(752)[None, :])
        self.register_buffer("pulse_k", torch.arange(1, cfg.max_pulses + 1, dtype=torch.float32))

    # ---------------------------------------------------------------------------- metadata
    @property
    def block(self) -> int:
        return self.cfg.sample_rate * self.F // 100

    def state_specs(self):
        return [(f"state_in_{g}", f"state_out_{g}", [1, n]) for g, n in self.packer.sizes().items()]

    def zero_states(self):
        return [torch.zeros(1, n) for _, _, (_, n) in self.state_specs()]

    def nominal_latency_samples(self) -> float:
        """Algorithmic latency at ``sample_rate`` (derivation in training/README.md).

        40 samples @16 kHz phone lookahead + 2 frames prenet lookahead + 120 samples @24 kHz
        post-filter centring, plus resampler delays. Verified empirically by export_vxm.py.
        """
        model_s = 40 / IN_SR + 2 * HOP_OUT / OUT_SR + 120 / OUT_SR
        return (model_s + self.resampler_delay_s) * self.cfg.sample_rate

    # ---------------------------------------------------------------------------- forward
    def forward(self, audio: torch.Tensor, pitch_shift: torch.Tensor, *states: torch.Tensor):
        cfg = self.cfg
        Fb = self.F
        names = list(self.packer.groups.keys())
        st = self.packer.unpack(dict(zip(names, states)))
        out = {}
        sc = st["scalars"].reshape(4)
        phase, ncount, nseen, nframes = sc[0], sc[1], sc[2], sc[3]
        jidx = nframes + torch.arange(Fb, dtype=torch.float32)  # phone frame index of this block
        v1 = (jidx >= 1.0).float()[None, None, :]
        v2 = (jidx >= 2.0).float()[None, None, :]

        # ---- input resampling -> 16 kHz
        x = audio.reshape(1, -1)
        if cfg.sample_rate != IN_SR:
            full = torch.cat([st["rs_in_hist"].reshape(1, -1), x], dim=1)
            out["rs_in_hist"] = full[:, -st["rs_in_hist"].shape[-1]:]
            s16 = full @ self.rs_in.t()  # [1, 160F]
        else:
            s16 = x
        buf = torch.cat([st["hist16"].reshape(1, -1), s16], dim=1)  # [1, 560+160F]
        out["hist16"] = buf[:, -560:]

        # ---- phone extractor (one 240-sample window per frame, stride 160)
        fe = self.pe.feature_extractor
        h = buf[:, None, 560 - 80:]
        for conv in (fe.conv0, fe.conv1, fe.conv2, fe.conv3, fe.conv4, fe.conv5):
            h = F.gelu(F.conv1d(h, conv.weight, None, stride=conv.stride), approximate="tanh")
        h = self.pe.feature_projection.norm(h.transpose(1, 2)).transpose(1, 2)
        Lc = 4 * cfg.attn_window
        valid = (self.attn_kidx >= (Lc - nseen)).float()
        allowed = self.attn_allowed * valid
        allowed = torch.maximum(allowed, (self.attn_allowed * (self.attn_kidx >= Lc).float()))
        attn_bias = (allowed - 1.0) * 1e9
        out["nseen"] = torch.clamp(nseen + Fb, max=float(Lc))
        h = self.s_phone(h, st, out, attn_bias)
        phone = F.conv1d(F.gelu(h, approximate="tanh"), self.pe.head.weight, self.pe.head.bias)  # [1,128,F]
        if cfg.vq_mix > 0:
            q = F.normalize(phone, dim=1, eps=1e-6)[0].t()  # [F,128]
            sim = q @ self.vq_codebook.t()  # [F,512]
            _, idx = sim.topk(self.vq_topk, dim=1)
            g = self.vq_codebook[idx].mean(1)  # [F,128]
            phone = (1 - cfg.vq_mix) * phone + cfg.vq_mix * g.t()[None]
        phone = phone * torch.rsqrt(phone.square().mean(1, keepdim=True) + torch.finfo(torch.float).eps)

        # ---- pitch features for frames ending at each new frame end (+ the previous one)
        frames = buf[0][self.pf_frames_idx]  # [F+1, 560]
        re = frames @ self.dft560_c
        im = frames @ self.dft560_s
        logp = torch.log10(torch.sqrt(re * re + im * im) + 1e-5)
        dr = re[1:] * re[:-1] + im[1:] * im[:-1]
        di = im[1:] * re[:-1] - re[1:] * im[:-1]
        dabs = torch.sqrt(dr * dr + di * di) + 1e-5
        instf = torch.cat([logp[1:], dr / dabs, di / dabs], dim=1)  # [F,192]
        y = frames[1:]  # [F,560]
        tail = y[:, 256:]  # [F,304]
        # corr[L] = sum_n y[255-L+n] tail[n]; computed as a grouped conv with the tail as kernel
        cc = F.conv1d(y[None], tail[:, None, :], groups=Fb)[0]  # [F,257], cc[s] = sum_n y[s+n] tail[n]
        corr = cc[:, :256].flip(1)
        segE = F.conv1d((y * y)[:, None, :], self.ones304)[:, 0, :256].flip(1)
        e0 = (tail * tail).sum(-1, keepdim=True)
        cd = torch.sqrt(torch.clamp(e0 + segE - 2.0 * corr, min=0.0) * (2.0 / 304))  # [F,256]
        energy = torch.log10(torch.clamp(((y * self.cos_win560) ** 2).sum(-1), min=1e-3)) * 0.5  # [F]
        pi = self.pi
        a = F.gelu(F.conv1d(instf.t()[None], pi.instfreq_embed_0.weight, pi.instfreq_embed_0.bias), approximate="tanh")
        a = F.conv1d(a, pi.instfreq_embed_1.weight, pi.instfreq_embed_1.bias)
        c = F.gelu(F.conv1d(cd.t()[None], pi.corr_embed_0.weight, pi.corr_embed_0.bias), approximate="tanh")
        c = F.conv1d(c, pi.corr_embed_1.weight, pi.corr_embed_1.bias)
        hp = self.s_pitch(F.gelu(a + c, approximate="tanh"), st, out, valid_in=v1, valid_out=v2)
        logits = F.conv1d(hp, pi.head.weight, pi.head.bias)[0].t()  # [F,448] (frame j-2)

        # ---- sample_pitch (upstream PitchEstimator.sample_pitch, return_features=True)
        p = torch.softmax(logits, dim=1)
        unv = p[:, :1]
        p = torch.cat([torch.full_like(unv, -100.0), p[:, 1:]], dim=1)
        band = p[:, 0:445] + p[:, 1:446] + p[:, 2:447] + p[:, 3:448]
        qb = band.argmax(dim=1, keepdim=True)  # [F,1]
        bp = band.gather(1, qb)
        bpo = 96
        hpb = band.gather(1, torch.clamp(qb - bpo, min=1))
        hpb = torch.where(qb <= bpo, torch.zeros_like(hpb), hpb)
        dpb = band.gather(1, torch.clamp(qb + bpo, max=448 - 4))
        dpb = torch.where(qb > 448 - 4 - bpo, torch.zeros_like(dpb), dpb)
        ar = torch.arange(448, device=p.device)[None, :]
        mask = (qb <= ar) & (ar < qb + 4)
        qp = (p * mask.float()).argmax(dim=1)  # [F]
        shift = torch.round(pitch_shift.reshape(1) * 8.0).long()
        qp = torch.where(qp == 0, qp, torch.clamp(qp + shift, 1, 447))
        pitch_hz = 55.0 * torch.pow(2.0, qp.float() / 96.0)  # [F]
        feats = torch.cat([energy[None], unv.t(), (hpb / (bp + 1e-6)).t(), (dpb / (bp + 1e-6)).t()], dim=0)[None]

        xg = (F.conv1d(phone, self.embed_phone.weight, self.embed_phone.bias)
              + self.emb_qpitch[qp].t()[None]
              + F.conv1d(feats, self.embed_pitch_features.weight, self.embed_pitch_features.bias)
              + self.emb_const)
        xg = F.silu(xg)

        # ---- vocoder networks (output frames lag 2 frames)
        xv = self.s_prenet(xg, st, out, valid_out=v2)
        if getattr(self, "debug", None) is not None:
            self.debug.setdefault("phone", []).append(phone[0])
            self.debug.setdefault("qp", []).append(qp)
            self.debug.setdefault("feats", []).append(feats[0])
            self.debug.setdefault("xg", []).append(xg[0])
        voc = self.voc
        ir = F.conv1d(F.silu(self.s_ir(xv, st, out, valid_in=v2, valid_out=v2)), voc.ir_generator_post.weight, voc.ir_generator_post.bias)
        apc = F.conv1d(F.silu(self.s_ap(xv, st, out, valid_in=v2, valid_out=v2)), voc.aperiodicity_generator_post.weight, None)
        pfl = F.conv1d(F.silu(self.s_pf(xv, st, out, valid_in=v2, valid_out=v2)), voc.post_filter_generator_post.weight, None)
        # upstream converts quantized pitch to Hz *before* delaying it by 2 frames for the
        # embedding, so vocoder frame v=j-2 uses the pitch decoded from logits u=j-2 (= now)
        vpitch = pitch_hz

        ola_tail = st["ola_tail"].reshape(-1)
        noise_tail = st["noise_tail"].reshape(-1)
        pf_tail = st["pf_tail"].reshape(-1)
        chunks = []
        for f in range(Fb):
            amp = torch.exp(ir[0, :257, f])
            phs = torch.cat([ir.new_zeros(1), ir[0, 257:, f], ir.new_zeros(1)]) + self.phase_offset
            inc = vpitch[f] / OUT_SR * v2[0, 0, f]  # oscillator idles during start-up frames
            # pulses: integer phase crossings k in (phase, phase + 240 inc]
            k = self.pulse_k
            ok = (k <= phase + 240.0 * inc) & (inc > 0) & (v2[0, 0, f] > 0)
            inc_safe = torch.clamp(inc, min=1e-6)
            sstar = torch.where(ok, (k - phase) / inc_safe - 1.0, torch.zeros_like(k))
            i0 = torch.clamp(torch.ceil(sstar) - 1.0, 0.0, 239.0)
            frac = sstar - i0
            dph = self.bins257[None, :] * (-2 * math.pi / 512) * frac[:, None]  # [M,257]
            ang = phs[None, :] + dph
            irk = (amp * torch.cos(ang)) @ self.irfft512_r + (amp * torch.sin(ang)) @ self.irfft512_i
            irk = irk * voc.ir_window[None, :] * ok.float()[:, None]  # [M,512]
            idx = self.ola_idx_base - i0.long()[:, None]  # [M,752]
            inside = (idx >= 0) & (idx < 512)
            vals = irk.gather(1, torch.clamp(idx, 0, 511)) * inside.float()
            ob = torch.cat([ola_tail, ola_tail.new_zeros(240)]) + vals.sum(0)
            chunk_p = ob[:240]
            ola_tail = ob[240:]
            phase = phase + 240.0 * inc
            phase = phase - torch.floor(phase)
            # aperiodic noise (rectangular-window STFT of uniform noise, shaped, hann OLA)
            nidx = ncount + torch.arange(480, dtype=torch.float32)
            nidx = nidx - NOISE_TABLE_LEN * torch.floor(nidx / NOISE_TABLE_LEN)
            exc = self.noise_table[nidx.long()] - 0.5
            nr = exc @ self.dft480_c
            ni = exc @ self.dft480_s
            gain = torch.cat([apc.new_zeros(1), apc[0, :, f]]) * v2[0, 0, f]
            nfr = (nr * gain) @ self.irfft480_r + (ni * gain) @ self.irfft480_i
            nfr = nfr * self.hann480
            nb = torch.cat([noise_tail, noise_tail.new_zeros(240)]) + nfr
            chunk_a = nb[:240]
            noise_tail = nb[240:]
            ncount = ncount + 240.0
            ncount = ncount - NOISE_TABLE_LEN * torch.floor(ncount / NOISE_TABLE_LEN)
            # post filter: 512-tap FIR per frame, overlap-add
            filt = pfl[0, :, f] + torch.cat([pfl.new_ones(1), pfl.new_zeros(511)])
            sgl = chunk_p + chunk_a
            # full linear convolution (240 + 512 - 1 = 751 samples, padded to 768) as a conv with
            # a per-frame (dynamic) kernel
            spad = torch.cat([sgl.new_zeros(511), sgl, sgl.new_zeros(528)])
            yf = F.conv1d(spad[None, None], filt.flip(0)[None, None])[0, 0]
            pb = torch.cat([pf_tail, pf_tail.new_zeros(240)]) + yf
            chunks.append(pb[:240])
            if getattr(self, "debug", None) is not None:
                self.debug.setdefault("chunk_p", []).append(chunk_p)
                self.debug.setdefault("chunk_a", []).append(chunk_a)
                self.debug.setdefault("vpitch", []).append(vpitch[f:f + 1])
                self.debug.setdefault("ir", []).append(ir[0, :, f])
                self.debug.setdefault("apc", []).append(apc[0, :, f])
                self.debug.setdefault("xv", []).append(xv[0, :, f])
            pf_tail = pb[240:]
        out["ola_tail"] = ola_tail
        out["noise_tail"] = noise_tail
        out["pf_tail"] = pf_tail
        out["scalars"] = torch.stack([phase, ncount, out.pop("nseen"), torch.clamp(nframes + Fb, max=1e6)])
        y24 = torch.cat(chunks)[None]  # [1, 240F]

        # ---- output resampling
        if cfg.sample_rate != OUT_SR:
            full = torch.cat([st["rs_out_hist"].reshape(1, -1), y24], dim=1)
            out["rs_out_hist"] = full[:, -st["rs_out_hist"].shape[-1]:]
            y = full @ self.rs_out.t()
        else:
            y = y24
        packed = self.packer.pack(out)
        return (y,) + tuple(packed[g] for g in names)


# --------------------------------------------------------------------------------------------
# deterministic offline reference


def deterministic_offline_patch(b, start_offset: int = 2 * HOP_OUT):
    """Patch upstream ``overlap_add``/``generate_noise`` to use phase 0 and the noise table.

    ``start_offset``: noise-table position of offline frame 0 (the streaming model consumes two
    warm-up vocoder frames before the first real one).
    """
    table = noise_table()
    orig_ola = b.overlap_add

    def det_overlap_add(ir_amp, ir_phase, window, pitch, hop_length=240, delay=0, sr=24000.0):
        # identical to upstream except the random initial phase (here: phase of sample 0 = f0/sr)
        rand = torch.rand
        try:
            torch.rand = lambda n, device=None: pitch[:, 0] / sr
            return orig_ola(ir_amp, ir_phase, window, pitch, hop_length, delay, sr)
        finally:
            torch.rand = rand

    orig_noise = b.generate_noise

    def det_generate_noise(aperiodicity, delay=0):
        rand = torch.rand

        def table_rand(bsz, n, device=None):
            idx = (start_offset + torch.arange(n)) % NOISE_TABLE_LEN
            return table[idx][None].expand(bsz, n).to(device).clone()

        try:
            torch.rand = table_rand
            return orig_noise(aperiodicity, delay)
        finally:
            torch.rand = rand

    b.overlap_add = det_overlap_add
    b.generate_noise = det_generate_noise
    return b


def disable_attention_dropout(module: nn.Module) -> nn.Module:
    """Upstream ``CrossAttention`` calls SDPA with ``dropout_p=0.1`` even in eval mode, which
    makes offline inference stochastic. Inference (and our streaming graph) uses no dropout."""
    for mod in module.modules():
        if hasattr(mod, "dropout") and isinstance(getattr(mod, "dropout"), float):
            mod.dropout = 0.0
    return module


def run_streaming(model: StreamingBeatrice, wav: torch.Tensor, pitch_shift: float = 0.0):
    """Run the torch streaming model over a 1-D waveform (at model sample rate)."""
    blk = model.block
    n = (wav.numel() // blk) * blk
    states = model.zero_states()
    ps = torch.tensor([pitch_shift], dtype=torch.float32)
    outs = []
    with torch.inference_mode():
        for i in range(0, n, blk):
            y, *states = model(wav[i:i + blk][None], ps, *states)
            outs.append(y[0])
    return torch.cat(outs)
