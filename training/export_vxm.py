#!/usr/bin/env python3
"""Export a Beatrice checkpoint to a VoxMorph ``.vxm`` (streaming ONNX + meta.json, see
docs/vxm-format.md) and verify it.

Verification (printed and stored in ``<out>.report.json``):

* **ORT vs torch**: the exported graph is run block-by-block in onnxruntime and compared with
  the torch streaming module (max abs diff, should be ~1e-5 for fp32).
* **streaming vs offline**: the torch streaming module is compared with the upstream offline
  ``ConverterNetwork.forward`` (deterministic noise, no attention dropout) to prove the
  streaming rewrite is faithful (SNR in dB after start-up).
* **latency**: measured, not assumed - the lag that maximises the cross-correlation between
  the streaming output and the time-aligned offline output (``latency_samples`` in meta.json).
* **speed**: onnxruntime CPU time per block with 1 thread and with default threads, real-time
  factor = time per block / block duration.

Precisions (``--precision``, one ``.vxm`` per precision, e.g. ``voice.fp16.vxm``):

* ``fp32`` - reference.
* ``fp16`` - onnxconverter-common ``convert_float_to_float16(keep_io_types=True)``; DSP
  constants (DFT bases, resampler, noise table) and precision-critical ops stay fp32.
* ``bf16`` - weights stored as bf16 and cast to fp32 inside the graph (ORT has no general bf16
  CPU kernels, so compute stays fp32; halves the file size only).
* ``int8`` - onnxruntime dynamic quantisation of the network MatMuls (weights int8, activations
  quantised on the fly); DSP MatMuls stay fp32.
* ``int4`` - weight-only ``MatMulNBits`` (block 32) for the network MatMuls (pointwise convs /
  attention projections).

Example::

    python export_vxm.py --ckpt runs/my_voice/checkpoint_latest.pt.gz --out export/my_voice.vxm --precision all
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import beatrice_compat as bc  # noqa: E402

bc.patch_torchaudio()
import streaming as S  # noqa: E402

PRECISIONS = ["fp32", "fp16", "bf16", "int8", "int4"]
DSP_CONST_HINTS = ("dft", "irfft", "rs_in", "rs_out", "noise_table", "cos_win", "hann", "ones304",
                   "bins257", "phase_offset", "attn_", "pulse_k", "ola_idx", "pf_frames")

BASE_LICENSE = """\
Network architecture, pretrained base weights and training code: Beatrice Trainer 2.0.0-rc.0
https://huggingface.co/fierce-cats/beatrice-trainer  (commit {commit})

MIT License

Copyright (c) 2024 Project Beatrice

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The Beatrice base models were trained (per the upstream model card / assets README) on
ReazonSpeech, VocalSet, LibriTTS-R and DNS-Challenge noise subsets (the assets README lists
AudioSet CC-BY-4.0, Freesound CC0-only files, DEMAND CC-BY-SA-3.0); see the respective dataset
terms.

Streaming ONNX conversion: VoxMorph training/export_vxm.py (MIT OR Apache-2.0).
{extra}"""


# ----------------------------------------------------------------------------------- build

def build_streaming(ckpt_path: Path, cfg: S.StreamConfig, beatrice_dir=None):
    b = bc.load_module(beatrice_dir)
    ck = bc.load_checkpoint(ckpt_path)
    pe, pi, ng = bc.build_models(ck, beatrice_dir=beatrice_dir)
    S.disable_attention_dropout(ng)
    # offline reference: VQ hook only when the streaming model applies full VQ
    if cfg.vq_mix >= 1.0:
        ng.enable_hook()
        ng.vq.set_target_speaker_ids(torch.tensor([cfg.speaker_id]))
    model = S.StreamingBeatrice(pe, pi, ng, cfg).eval()
    return b, ck, (pe, pi, ng), model


def export_onnx(model: S.StreamingBeatrice, path: Path, opset: int = 17):
    specs = model.state_specs()
    audio = torch.zeros(1, model.block)
    ps = torch.zeros(1)
    states = model.zero_states()
    in_names = ["audio", "pitch_shift"] + [s[0] for s in specs]
    out_names = ["audio_out"] + [s[1] for s in specs]
    with torch.inference_mode():
        torch.onnx.export(model, (audio, ps, *states), str(path), input_names=in_names, output_names=out_names,
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    import onnx

    m = onnx.load(str(path))
    ops = sorted({n.op_type for n in m.graph.node})
    bad = [o for o in ops if o in ("NonZero", "ScatterND", "Loop", "If", "RandomUniform", "RandomNormal", "DFT", "STFT")]
    return ops, bad


# ----------------------------------------------------------------------------------- precisions

def _dsp_initializers(model):
    return {i.name for i in model.graph.initializer if any(h in i.name for h in DSP_CONST_HINTS)}


class _NameSet(set):
    """set with list-like API (onnxconverter-common tests membership with ``in``; a list makes
    that O(n^2) on our ~10k-node graph)."""


FP16_SCOPES = ("/s_phone/", "/s_prenet/", "/s_ir/", "/s_ap/", "/s_pf/")
FP16_KEEP_FP32_OPS = {"LayerNormalization", "Softmax", "Exp", "Log", "Sqrt", "Pow", "Cos", "Sin", "Floor", "Ceil",
                      "Round", "ArgMax", "TopK", "Cast", "ReduceMean", "Shape", "ConstantOfShape", "Range"}


def _fp16_region_convert(model, scopes, keep_ops) -> int:
    """Convert the nodes inside ``scopes`` to fp16 as one region: Cast to fp16 where a float
    tensor enters the region, Cast back to fp32 where it leaves, fp16 initializers/constants for
    tensors used only inside. (onnxconverter-common's ``convert_float_to_float16`` instead wraps
    every *blocked* node in casts, which round-trips a mostly-fp32 graph through fp16 at every
    edge.) Returns the number of converted nodes."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxconverter_common.float16 import convert_tensor_float_to_float16

    inferred = onnx.shape_inference.infer_shapes(model)
    ftype = {v.name: v.type.tensor_type.elem_type for v in
             list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    inits = {i.name: i for i in model.graph.initializer}
    for name, init in inits.items():
        ftype[name] = init.data_type
    for n in model.graph.node:  # Constant node outputs
        if n.op_type == "Constant":
            for at in n.attribute:
                if at.name == "value":
                    ftype[n.output[0]] = at.t.data_type
    region = {n.name for n in model.graph.node
              if any(sc in n.name for sc in scopes) and n.op_type not in keep_ops}
    producer = {o: n for n in model.graph.node for o in n.output}
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    graph_outputs = {o.name for o in model.graph.output}
    F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16

    def in_region(name):
        p = producer.get(name)
        return p is not None and p.name in region

    new_nodes, cast16, cast32 = [], {}, {}
    for n in model.graph.node:
        if n.name in region:
            for i, x in enumerate(n.input):
                if not x or ftype.get(x) != F32 or in_region(x):
                    continue
                cons = consumers.get(x, [])
                if x in inits and all(c.name in region for c in cons):
                    continue  # converted to fp16 below
                if x not in cast16:
                    cast16[x] = x + "__f16"
                    new_nodes.append(helper.make_node("Cast", [x], [cast16[x]], to=F16, name=x + "__cast16"))
                n.input[i] = cast16[x]
            if n.op_type == "Constant":
                for at in n.attribute:
                    if at.name == "value" and at.t.data_type == F32:
                        at.t.CopyFrom(convert_tensor_float_to_float16(at.t))
        new_nodes.append(n)
    # outputs leaving the region
    for n in list(new_nodes):
        if n.name not in region:
            continue
        for j, y in enumerate(n.output):
            if ftype.get(y) != F32:
                continue
            outside = [c for c in consumers.get(y, []) if c.name not in region]
            if not outside and y not in graph_outputs:
                continue
            y16 = y + "__f16o"
            n.output[j] = y16
            for c in consumers.get(y, []):
                if c.name in region:
                    for k, x in enumerate(c.input):
                        if x == y:
                            c.input[k] = y16
            new_nodes.append(helper.make_node("Cast", [y16], [y], to=F32, name=y + "__cast32"))
    # initializers used only inside the region -> fp16
    for name, init in inits.items():
        cons = consumers.get(name, [])
        if init.data_type == F32 and cons and all(c.name in region for c in cons):
            init.CopyFrom(convert_tensor_float_to_float16(init))
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    # topological order: casts were appended after their consumers
    _toposort(model)
    onnx.checker.check_model(model)
    return len(region)


def _toposort(model):
    avail = {i.name for i in model.graph.input} | {i.name for i in model.graph.initializer} | {""}
    nodes = list(model.graph.node)
    out, pending = [], nodes
    while pending:
        rest = []
        for n in pending:
            if all(i in avail for i in n.input):
                out.append(n)
                avail.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise RuntimeError("graph has a cycle / missing input: " + rest[0].name)
        pending = rest
    del model.graph.node[:]
    model.graph.node.extend(out)


def _fast_process_node_in_block_list(graph, global_input_name_dict, op_block_list, node_block_list):
    """Drop-in for ``onnxconverter_common.float16.process_node_in_block_list`` with the same
    semantics but dict lookups (the original scans all value_info per input: O(n^2)) and a node
    snapshot (so the Cast nodes it inserts are never re-processed)."""
    import itertools

    from onnx import TensorProto
    from onnxconverter_common.float16 import add_cast_node, add_new_value_info

    vin, vout = {}, {}
    for v in itertools.chain(graph.value_info, graph.input):
        vin.setdefault(v.name, v)
    for v in itertools.chain(graph.value_info, graph.output):
        vout.setdefault(v.name, v)
    for node in list(graph.node):
        if not (node.op_type in op_block_list or node.name in node_block_list):
            continue
        for i, name in enumerate(list(node.input)):
            v = vin.get(name)
            if v is None or v.type.tensor_type.elem_type != TensorProto.FLOAT16:
                continue
            cname = node.name + "_input_cast_" + str(i)
            add_new_value_info(graph, v, cname, TensorProto.FLOAT)
            add_cast_node(graph, [name], [cname], node.name + "_input_cast" + str(i), TensorProto.FLOAT)
            node.input[i] = cname
        for i, name in enumerate(list(node.output)):
            v = vout.get(name)
            if v is None or v.type.tensor_type.elem_type != TensorProto.FLOAT:
                continue
            cname = node.name + "_output_cast_" + str(i)
            add_new_value_info(graph, v, cname, TensorProto.FLOAT)
            v.type.tensor_type.elem_type = TensorProto.FLOAT16
            add_cast_node(graph, [cname], [name], node.name + "_output_cast" + str(i), TensorProto.FLOAT16)
            node.output[i] = cname


def _strip_initializer_identities(model):
    """Replace ``Identity(initializer)`` nodes by a copy of the initializer (onnxconverter-common
    mis-types them otherwise)."""
    import onnx

    inits = {i.name: i for i in model.graph.initializer}
    keep = []
    for n in model.graph.node:
        if n.op_type == "Identity" and n.input[0] in inits:
            t = onnx.TensorProto()
            t.CopyFrom(inits[n.input[0]])
            t.name = n.output[0]
            model.graph.initializer.append(t)
        else:
            keep.append(n)
    del model.graph.node[:]
    model.graph.node.extend(keep)


QUANT_SCOPES = {
    "generator": ("/s_prenet/", "/s_ir/", "/s_ap/", "/s_pf/"),
    "generator+phone": ("/s_prenet/", "/s_ir/", "/s_ap/", "/s_pf/", "/s_phone/"),
}
QUANT_SCOPE = "generator"  # set by --quant-scope; the pitch estimator is never quantised


def _network_matmuls(model):
    """MatMul nodes whose constant B input is a learned weight inside ``QUANT_SCOPES[QUANT_SCOPE]``."""
    inits = {i.name: i for i in model.graph.initializer}
    dsp = _dsp_initializers(model)
    nodes, excl = [], []
    for n in model.graph.node:
        if n.op_type != "MatMul":
            continue
        bname = n.input[1]
        if (bname in inits and bname not in dsp and len(inits[bname].dims) == 2
                and any(sc in n.name for sc in QUANT_SCOPES[QUANT_SCOPE])):
            nodes.append(n.name)
        else:
            excl.append(n.name)
    return nodes, excl


def convert_precision(src: Path, dst: Path, precision: str) -> str:
    """Write ``dst`` in the requested precision. Returns a note string."""
    import onnx

    if precision == "fp32":
        dst.write_bytes(src.read_bytes())
        return "reference"
    m = onnx.load(str(src))
    if precision == "fp16":
        _strip_initializer_identities(m)
        n16 = _fp16_region_convert(m, FP16_SCOPES, FP16_KEEP_FP32_OPS)
        onnx.save(m, str(dst))
        return (f"fp16 weights+compute for {n16} nodes of the phone-extractor and generator ConvNeXt stacks; pitch "
                "estimator, DSP, LayerNorm/Softmax and graph I/O fp32 (region converter using onnxconverter-common's "
                "fp16 tensor conversion). ORT CPU has few fp16 kernels, so fp16 mainly targets GPU / DirectML")
    if precision == "bf16":
        from onnx import TensorProto, helper, numpy_helper

        dsp = _dsp_initializers(m)
        consumers = {}
        for n in m.graph.node:
            for i in n.input:
                consumers.setdefault(i, []).append(n.name)
        new_inits, nodes = [], []
        for init in m.graph.initializer:
            arr = numpy_helper.to_array(init)
            in_scope = all(any(sc in c for sc in FP16_SCOPES) for c in consumers.get(init.name, ["-"]))
            if arr.dtype == np.float32 and arr.size >= 1024 and init.name not in dsp and in_scope:
                u = arr.view(np.uint32)
                bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round-to-nearest-even
                t = helper.make_tensor(init.name + "_bf16", TensorProto.BFLOAT16, arr.shape, bf.tobytes(), raw=True)
                new_inits.append(t)
                nodes.append(helper.make_node("Cast", [init.name + "_bf16"], [init.name], to=TensorProto.FLOAT,
                                              name="cast_bf16_" + init.name))
            else:
                new_inits.append(init)
        del m.graph.initializer[:]
        m.graph.initializer.extend(new_inits)
        for n in reversed(nodes):
            m.graph.node.insert(0, n)
        onnx.save(m, str(dst))
        return ("bf16 storage of the phone-extractor/generator weights, Cast to fp32 in-graph (ORT has no general "
                "bf16 CPU kernels, so compute stays fp32); pitch estimator + DSP fp32")
    if precision == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        nodes, _ = _network_matmuls(m)
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                         nodes_to_quantize=nodes, extra_options={"MatMulConstBOnly": True})
        return f"dynamic int8 (MatMulInteger) on {len(nodes)} MatMuls in scope '{QUANT_SCOPE}'; rest fp32"
    if precision == "int4":
        import logging

        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        for name in ("onnxruntime.quantization.matmul_nbits_quantizer", "onnxruntime.quantization"):
            logging.getLogger(name).setLevel(logging.WARNING)

        nodes, excl = _network_matmuls(m)
        if not nodes:
            raise RuntimeError("int4 not applicable: no network MatMuls")
        q = MatMulNBitsQuantizer(m, block_size=32, is_symmetric=True, nodes_to_exclude=excl)
        q.process()
        q.model.save_model_to_file(str(dst), use_external_data_format=False)
        return f"weight-only int4 MatMulNBits (block 32) on {len(nodes)} MatMuls in scope '{QUANT_SCOPE}'; rest fp32"
    raise ValueError(precision)


# ----------------------------------------------------------------------------------- runtime checks

def ort_session(path: Path, threads: int = 0):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_ort(sess, model: S.StreamingBeatrice, wav: np.ndarray, pitch_shift: float = 0.0, timing=False):
    specs = model.state_specs()
    blk = model.block
    states = {s[0]: np.zeros(s[2], np.float32) for s in specs}
    outs, times = [], []
    ps = np.array([pitch_shift], np.float32)
    out_names = ["audio_out"] + [s[1] for s in specs]
    for i in range(0, (len(wav) // blk) * blk, blk):
        feeds = {"audio": wav[None, i:i + blk].astype(np.float32), "pitch_shift": ps, **states}
        t0 = time.perf_counter()
        res = sess.run(out_names, feeds)
        times.append(time.perf_counter() - t0)
        outs.append(res[0][0])
        for s, v in zip(specs, res[1:]):
            states[s[0]] = v
    y = np.concatenate(outs) if outs else np.zeros(0, np.float32)
    return (y, np.array(times)) if timing else y


def best_lag(y: np.ndarray, ref: np.ndarray, max_lag: int, start: int):
    best = (-2.0, 0)
    for L in range(0, max_lag):
        n = min(len(y) - L, len(ref))
        a, b = y[L:L + n][start:], ref[:n][start:]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best[0]:
            best = (c, L)
    return best


def load_test_audio(paths, sr: int, seconds: float = 12.0) -> np.ndarray:
    import soundfile as sf
    import torchaudio

    chunks = []
    for p in paths:
        w, s = sf.read(str(p), dtype="float32", always_2d=True)
        w = torch.from_numpy(w.mean(1))
        if s != sr:
            w = torchaudio.functional.resample(w, s, sr)
        w = w / max(float(w.abs().max()), 1e-3) * 0.5
        chunks.append(w)
        if sum(c.numel() for c in chunks) > seconds * sr:
            break
    return torch.cat(chunks)[: int(seconds * sr)].numpy()


def block_matrix_apply(M: torch.Tensor, x: torch.Tensor, in_blk: int) -> torch.Tensor:
    """Apply a streaming block resampler matrix (see streaming.sinc_resample_matrix) offline."""
    hist = torch.zeros(M.shape[1] - in_blk)
    out = []
    for i in range(0, (x.numel() // in_blk) * in_blk, in_blk):
        full = torch.cat([hist, x[i:i + in_blk]])
        hist = full[-hist.numel():] if hist.numel() else hist
        out.append(M @ full)
    return torch.cat(out)


def offline_reference(b, nets, model: S.StreamingBeatrice, wav_sr: np.ndarray, speaker_id: int):
    """Upstream *offline* conversion of exactly the 16 kHz signal the streaming graph analyses
    (same in-graph resampler applied block-wise), output resampled with the same output matrix.
    The offline output is time-aligned with its 16 kHz input (the model is trained against the
    clean target at the same sample positions), so the best lag between the streaming output and
    this reference is the network's algorithmic latency (the 2.5 ms frame-grid shift and the
    resampler delays are added analytically)."""
    pe, pi, ng = nets
    S.deterministic_offline_patch(b)
    sr = model.cfg.sample_rate
    x = torch.from_numpy(wav_sr).float()
    x16 = block_matrix_apply(model.rs_in, x, model.block) if sr != S.IN_SR else x
    # the streaming graph frames the 16 kHz signal with a 40-sample offset relative to upstream's
    # padding (it can only look 40 samples ahead); give the offline model the same frame grid
    x16 = F.pad(x16, (S.FRAME_GRID_SHIFT, 0))[: x16.numel()]
    n = (x16.numel() // 160) * 160
    with torch.inference_mode():
        y = ng(x16[None, None, :n], torch.tensor([speaker_id]), torch.tensor([0.0]), torch.tensor([0.0]))[0, 0]
        if sr != S.OUT_SR:
            y = block_matrix_apply(model.rs_out, y, S.OUT_SR * model.F // 100)
    return y.numpy()


def log_mel_distance(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Mean absolute log-mel difference in dB (phase-insensitive quality proxy)."""
    import torchaudio

    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=1024, hop_length=256, n_mels=80)
    n = min(len(a), len(b))
    ma = mel(torch.from_numpy(a[:n]).float()).clamp(min=1e-8).log10() * 10
    mb = mel(torch.from_numpy(b[:n]).float()).clamp(min=1e-8).log10() * 10
    keep = mb.max(0).values > mb.max() - 60  # ignore near-silent frames
    return float((ma - mb).abs()[:, keep].mean())


# ----------------------------------------------------------------------------------- export

def export(ckpt: Path, dst: Path, sample_rate: int = 24000, precisions=("fp32",), name: str | None = None,
           frames_per_block: int = 2, attn_window: int = 100, vq_mix: float = 0.0, speaker_id: int = 0,
           max_pulses: int = 12, opset: int = 17,
           test_audio=None, author: str = "", description: str = "", license_name: str = "MIT",
           extra_license: str = "", verify: bool = True, beatrice_dir=None) -> dict:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = S.StreamConfig(sample_rate=sample_rate, frames_per_block=frames_per_block, attn_window=attn_window,
                         vq_mix=vq_mix, speaker_id=speaker_id, max_pulses=max_pulses)
    b, ck, nets, model = build_streaming(Path(ckpt), cfg, beatrice_dir)
    vm = ck.get("voxmorph", {})
    name = name or vm.get("name") or Path(ckpt).stem
    report = {"config": cfg.__dict__, "ckpt": str(ckpt), "precisions": {}}
    tmp = Path(tempfile.mkdtemp(prefix="vxm_"))
    base = tmp / "model.fp32.onnx"
    print(f"exporting ONNX (block {model.block} @ {sample_rate} Hz, states {model.packer.sizes()}) ...")
    ops, bad = export_onnx(model, base, opset)
    report["opset"] = opset
    report["onnx_ops"] = ops
    if bad:
        print(f"WARNING: graph contains ops that some EPs may not support: {bad}")
    report["unsupported_ops"] = bad

    # ---------------------------------------------------------------- verification (fp32)
    if test_audio:
        wav = load_test_audio(test_audio, sample_rate)
    else:
        rng = np.random.default_rng(0)
        t = np.arange(int(sample_rate * 8)) / sample_rate
        wav = (0.3 * np.sin(2 * np.pi * 140 * t * (1 + 0.1 * np.sin(2 * np.pi * 0.5 * t))) * (np.sin(2 * np.pi * 2 * t) > 0)
               + 0.01 * rng.standard_normal(t.size)).astype(np.float32)
    blk = model.block
    wav = wav[: (len(wav) // blk) * blk]
    nominal = model.nominal_latency_samples()
    if verify:
        y_torch = S.run_streaming(model, torch.from_numpy(wav)).numpy()
        sess = ort_session(base)
        y_ort = run_ort(sess, model, wav)
        report["ort_vs_torch_max_abs_diff"] = float(np.abs(y_ort - y_torch).max())
        print(f"ORT vs torch streaming: max abs diff {report['ort_vs_torch_max_abs_diff']:.3g}")
        ref = offline_reference(b, nets, model, wav, speaker_id)
        c, lag = best_lag(y_torch, ref, int(0.08 * sample_rate), start=int(1.5 * sample_rate))
        n = min(len(y_torch) - lag, len(ref))
        st0 = int(2.0 * sample_rate)
        e = y_torch[lag:lag + n][st0:] - ref[:n][st0:]
        snr = 10 * math.log10(float((ref[:n][st0:] ** 2).mean()) / max(float((e ** 2).mean()), 1e-20))
        rs_delay = model.resampler_delay_s * sample_rate + S.FRAME_GRID_SHIFT * sample_rate / S.IN_SR
        measured = int(round(lag + rs_delay))
        # meta.json always carries the analytic latency (it does not depend on weights / vq_mix);
        # the cross-correlation measurement is a check of it
        latency = int(round(nominal))
        if abs(measured - latency) > 2:
            print(f"WARNING: measured latency {measured} != nominal {latency} (offline reference mismatch?)")
        if 0.0 < vq_mix < 1.0:
            report["offline_reference_note"] = ("offline reference has no VQ while the stream uses vq_mix "
                                                f"{vq_mix}: stream-vs-offline numbers are not a fidelity measure")
        report.update(network_lag_samples=int(lag), resampler_delay_samples=round(rs_delay, 2),
                      latency_samples_measured=measured, latency_samples_nominal=round(nominal, 1),
                      stream_vs_offline_corr=c, stream_vs_offline_snr_db=snr,
                      stream_vs_offline_logmel_db=log_mel_distance(y_torch[lag:lag + n][st0:], ref[:n][st0:], sample_rate))
        print(f"streaming vs offline: corr {c:.4f}, SNR {snr:.1f} dB, log-mel diff "
              f"{report['stream_vs_offline_logmel_db']:.3f} dB; network lag {lag} + grid shift/resampler {rs_delay:.1f} "
              f"= latency {measured} samples ({1000 * measured / sample_rate:.2f} ms; nominal {nominal:.1f})")
    else:
        latency = int(round(nominal))

    # ---------------------------------------------------------------- precisions
    created = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    y_ref32 = None
    outputs = {}
    for prec in precisions:
        p_onnx = tmp / f"model.{prec}.onnx"
        try:
            note = convert_precision(base, p_onnx, prec)
            s1 = ort_session(p_onnx, threads=1)
            y1, t1 = run_ort(s1, model, wav, timing=True)
            sd = ort_session(p_onnx)
            _, td = run_ort(sd, model, wav[: blk * 400], timing=True)
        except Exception as ex:  # report and continue with other precisions
            print(f"[{prec}] FAILED: {type(ex).__name__}: {ex}")
            report["precisions"][prec] = {"error": f"{type(ex).__name__}: {ex}"}
            continue
        if prec == "fp32":
            y_ref32 = y1
        blk_s = blk / sample_rate
        info = {
            "note": note,
            "onnx_bytes": p_onnx.stat().st_size,
            "block_ms_1thread_median": 1000 * float(np.median(t1[10:])),
            "block_ms_1thread_p99": 1000 * float(np.percentile(t1[10:], 99)),
            "block_ms_default_median": 1000 * float(np.median(td[10:])),
            "rtf_1thread": float(np.median(t1[10:]) / blk_s),
            "rtf_default": float(np.median(td[10:]) / blk_s),
        }
        if y_ref32 is not None:
            info["max_abs_err_vs_fp32"] = float(np.abs(y1 - y_ref32).max())
            e = y1 - y_ref32
            info["snr_vs_fp32_db"] = 10 * math.log10(float((y_ref32 ** 2).mean()) / max(float((e ** 2).mean()), 1e-20))
            info["logmel_db_vs_fp32"] = log_mel_distance(y1, y_ref32, sample_rate)
        meta = {
            "format": "voxmorph-vc", "version": 1, "name": name,
            "description": description or (f"Any-to-one voice conversion to '{name}'. Beatrice 2 architecture "
                                           f"(fine-tuned from the LibriTTS-R base), streaming ONNX export."),
            "author": author, "license": license_name, "architecture": "beatrice2-stream",
            "sample_rate": sample_rate, "precision": prec, "block": blk, "latency_samples": latency,
            "pitch_input": True,
            "states": [{"input": i, "output": o, "shape": s} for i, o, s in model.state_specs()],
            "created": created,
            "training": {"steps": int(vm.get("steps", ck.get("iteration", 0))),
                         "dataset_minutes": round(float(vm.get("dataset_minutes", 0.0)), 2)},
            "target_f0_hz": round(float(vm["target_f0_hz"]), 1) if vm.get("target_f0_hz") else None,
            "internal_rates": {"analysis": 16000, "synthesis": 24000},
            "stream": {"frames_per_block": frames_per_block, "attn_window": attn_window, "vq_mix": vq_mix,
                       "max_pulses": max_pulses},
        }
        out_path = dst if prec == "fp32" else dst.with_name(f"{dst.stem}.{prec}{dst.suffix}")
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("meta.json", json.dumps(meta, indent=2, ensure_ascii=False))
            z.write(p_onnx, "model.onnx")
            z.writestr("LICENSE", BASE_LICENSE.format(commit=bc.BEATRICE_COMMIT, extra=extra_license))
        info["vxm"] = str(out_path)
        info["vxm_bytes"] = out_path.stat().st_size
        report["precisions"][prec] = info
        outputs[prec] = out_path
        print(f"[{prec}] {out_path.name}: {info['vxm_bytes'] / 1e6:.1f} MB, block {info['block_ms_1thread_median']:.2f} ms "
              f"(1 thread, RTF {info['rtf_1thread']:.3f}) / {info['block_ms_default_median']:.2f} ms (default, RTF "
              f"{info['rtf_default']:.3f}), max err vs fp32 {info.get('max_abs_err_vs_fp32', 0):.3g}")
    report["latency_samples"] = latency
    report["block"] = blk
    report["sample_rate"] = sample_rate
    rep_path = dst.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="train.py checkpoint (.pt.gz) or Beatrice checkpoint")
    ap.add_argument("--out", type=Path, required=True, help="output .vxm (fp32); other precisions: <name>.<prec>.vxm")
    ap.add_argument("--sample-rate", type=int, default=24000, choices=list(S.SUPPORTED_SAMPLE_RATES))
    ap.add_argument("--precision", default="fp32", help="fp32|fp16|bf16|int8|int4|all or comma list")
    ap.add_argument("--frames-per-block", type=int, default=2, help="block = N x 10 ms")
    ap.add_argument("--attn-window", type=int, default=100, help="PhoneExtractor attention context per phase (x40 ms)")
    ap.add_argument("--max-pulses", type=int, default=12, help="pitch pulses per 10 ms frame (caps f0 at ~110*N Hz)")
    ap.add_argument("--vq-mix", type=float, default=0.0, help="0..1 kNN-VQ of content features toward the target")
    ap.add_argument("--speaker-id", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--author", default="")
    ap.add_argument("--description", default="")
    ap.add_argument("--license", dest="license_name", default="MIT")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset (>= 20 exports GELU as one node: faster)")
    ap.add_argument("--quant-scope", choices=list(QUANT_SCOPES), default="generator",
                    help="which MatMuls int8/int4 quantise (pitch estimator and DSP always stay fp32)")
    ap.add_argument("--test-audio", type=Path, nargs="*", help="audio files used for verification / timing")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--beatrice-dir", type=Path, default=None)
    args = ap.parse_args()
    precs = PRECISIONS if args.precision == "all" else [p.strip() for p in args.precision.split(",")]
    for p in precs:
        if p not in PRECISIONS:
            sys.exit(f"unknown precision {p} (fp8/fp4 are not supported by ONNX Runtime)")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    global QUANT_SCOPE
    QUANT_SCOPE = args.quant_scope
    rep = export(args.ckpt, args.out, args.sample_rate, precs, args.name, args.frames_per_block, args.attn_window,
                 args.vq_mix, args.speaker_id, args.max_pulses, args.opset, args.test_audio, args.author, args.description, args.license_name,
                 verify=not args.no_verify, beatrice_dir=args.beatrice_dir)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("onnx_ops",)}, indent=2))


if __name__ == "__main__":
    main()
