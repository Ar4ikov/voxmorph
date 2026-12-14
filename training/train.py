#!/usr/bin/env python3
"""Fine-tune a Beatrice 2 voice-conversion model on one target speaker (any-to-one).

Starts from the pretrained Beatrice base (LibriTTS-R, 200 speakers) and adapts the waveform
generator to the target voice; the pretrained PhoneExtractor / PitchEstimator stay frozen.
The training step is a faithful re-implementation of upstream Beatrice Trainer 2.0.0-rc.0
(losses, GradBalancer, augmentation with noise / reverb / formant shift, exponential LR), with:

* VoxMorph ``metrics.jsonl`` logging (docs/metrics-jsonl.md) incl. validation and events,
* small-GPU knobs (``--batch``, ``--wav-seconds``, ``--vram-gb``, fp16/bf16 autocast),
* rolling checkpoints (``--keep``), ``--resume``, optional export at the end.

Data layout (``--data``): a directory with ``wav/`` (or audio files directly), optional
``val.txt`` / ``train.txt`` listing file names (one per line; ``val.txt`` files are held out).
Any sample rate / mono audio works; clips of 2-30 s are ideal, 10+ minutes total recommended.

Example (server, 3090 with ~4.5 GB free)::

    python train.py --data data/my_voice --out runs/my_voice --steps 10000 --batch 4

Laptop (6 GB GPU, Windows)::

    python train.py --data D:/voice --out runs/me --steps 6000 --batch 3 --wav-seconds 3 --num-workers 2
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import beatrice_compat as bc  # noqa: E402

bc.patch_torchaudio()

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a", ".aif", ".aiff"}


class Metrics:
    """Appends one JSON object per line to ``<out>/metrics.jsonl`` (flushes every line)."""

    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def log(self, step: int, **kw):
        rec = {"t": round(time.time(), 3), "step": int(step)}
        rec.update(kw)
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()


def list_audio(data: Path) -> tuple[list[Path], list[Path]]:
    root = data / "wav" if (data / "wav").is_dir() else data
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    val_names = set()
    if (data / "val.txt").is_file():
        val_names = {ln.strip() for ln in (data / "val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    train_names = None
    if (data / "train.txt").is_file():
        train_names = {ln.strip() for ln in (data / "train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    val = [p for p in files if p.name in val_names or str(p.relative_to(root)) in val_names]
    train = [p for p in files if p not in val and (train_names is None or p.name in train_names
                                                   or str(p.relative_to(root)) in train_names)]
    if not val and len(train) > 20:  # hold out ~3 % if no val.txt
        rnd = random.Random(0)
        val = rnd.sample(train, max(2, len(train) // 30))
        train = [p for p in train if p not in val]
    return train, val


def audio_minutes(files) -> float:
    import soundfile as sf

    return sum(sf.info(str(f)).duration for f in files) / 60.0


def compressed_optim(b, opt):
    return b.get_compressed_optimizer_state_dict(opt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint_latest.pt.gz")
    ap.add_argument("--lr", type=float, default=5e-5, help="generator and discriminator LR (upstream 5e-5)")
    ap.add_argument("--warmup", type=int, default=None, help="LR warm-up steps (default: steps/2 like upstream)")
    ap.add_argument("--wav-seconds", type=float, default=4.0, help="training excerpt length (upstream 4 s)")
    ap.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=0.0, help="cap this process' CUDA memory (0 = no cap)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--keep", type=int, default=3, help="keep this many step checkpoints")
    ap.add_argument("--sample-rate", type=int, default=24000, choices=[16000, 24000, 44100, 48000],
                    help="default I/O rate for export (the network itself always runs at 16k in / 24k out)")
    ap.add_argument("--export", action="store_true", help="export <out>/export/voice.vxm when done")
    ap.add_argument("--name", default=None, help="voice name for export (default: data dir name)")
    ap.add_argument("--beatrice-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    b = bc.load_module(args.beatrice_dir)
    root = b.BEATRICE_DIR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.vram_gb > 0:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb / total))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    latest = out / "checkpoint_latest.pt.gz"
    if latest.exists() and not args.resume:
        sys.exit(f"{latest} exists: use --resume or another --out")
    metrics = Metrics(out / "metrics.jsonl")

    train_files, val_files = list_audio(args.data)
    if not train_files:
        sys.exit(f"no audio found in {args.data}")
    minutes = audio_minutes(train_files)
    print(f"train files: {len(train_files)} ({minutes:.1f} min), val files: {len(val_files)}")

    # hyper-parameters (upstream defaults unless overridden)
    h = dict(b.dict_default_hparams)
    h.update(batch_size=args.batch, n_steps=args.steps, learning_rate_g=args.lr, learning_rate_d=args.lr,
             warmup_steps=args.warmup if args.warmup is not None else args.steps // 2,
             wav_length=int(round(args.wav_seconds * 100)) * 240, num_workers=args.num_workers,
             use_amp=use_amp)
    h = b.AttrDict(h)

    noise_files = sorted(list((root / h.in_noise_wav_dir).rglob("*.wav")) + list((root / h.in_noise_wav_dir).rglob("*.flac")))
    ir_files = sorted(list((root / h.in_ir_wav_dir).rglob("*.wav")) + list((root / h.in_ir_wav_dir).rglob("*.flac")))
    ds = b.WavDataset(
        [(f, 0) for f in train_files], h.in_sample_rate, h.out_sample_rate, h.wav_length, h.segment_length,
        noise_files, ir_files, h.augmentation_snr_candidates, h.augmentation_formant_shift_probability,
        h.augmentation_formant_shift_semitone_min, h.augmentation_formant_shift_semitone_max,
        h.augmentation_reverb_probability, h.augmentation_lpf_probability, h.augmentation_lpf_cutoff_freq_candidates,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=h.batch_size, shuffle=True, num_workers=h.num_workers, collate_fn=ds.collate,
        pin_memory=device.type == "cuda", drop_last=True, persistent_workers=h.num_workers > 0,
    )

    print("estimating target mean F0 ...")
    f0_files = random.Random(0).sample(train_files, min(20, len(train_files)))
    target_f0 = b.compute_mean_f0(f0_files)
    print(f"target mean F0: {target_f0:.1f} Hz")

    pe = b.PhoneExtractor().to(device).eval().requires_grad_(False)
    pe.load_state_dict(bc.load_checkpoint(root / bc.PRETRAINED_PHONE)["phone_extractor"], strict=False)
    pi = b.PitchEstimator().to(device).eval().requires_grad_(False)
    pi.load_state_dict(bc.load_checkpoint(root / bc.PRETRAINED_PITCH)["pitch_estimator"])
    net_g = b.ConverterNetwork(pe, pi, 1, h.pitch_bins, h.hidden_channels, h.vq_topk, h.training_time_vq,
                               h.phone_noise_ratio, h.floor_noise_level).to(device)
    net_d = b.MultiPeriodDiscriminator(san=h.san).to(device)
    optim_g = torch.optim.AdamW(net_g.parameters(), h.learning_rate_g, betas=h.adam_betas, eps=h.adam_eps)
    optim_d = torch.optim.AdamW(net_d.parameters(), h.learning_rate_d, betas=h.adam_betas, eps=h.adam_eps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    balancer = b.GradBalancer(
        weights={"loss_loudness": h.grad_weight_loudness, "loss_mel": h.grad_weight_mel,
                 "loss_adv": h.grad_weight_adv, "loss_fm": h.grad_weight_fm}
        | ({"loss_ap": h.grad_weight_ap} if h.grad_weight_ap else {}),
        ema_decay=h.grad_balancer_ema_decay,
    )

    start = 0
    if args.resume:
        ck = bc.load_checkpoint(latest)
        net_g.load_state_dict(ck["net_g"], strict=False)
        net_d.load_state_dict(ck["net_d"], strict=False)
        optim_g.load_state_dict(b.get_decompressed_optimizer_state_dict(ck["optim_g"]))
        optim_d.load_state_dict(b.get_decompressed_optimizer_state_dict(ck["optim_d"]))
        balancer.load_state_dict(ck["grad_balancer"])
        scaler.load_state_dict(ck["grad_scaler"])
        start = ck["iteration"]
        net_g.enable_hook()
        print(f"resumed at step {start}")
    else:
        ck = bc.load_checkpoint(root / bc.PRETRAINED_BASE)
        sd = ck["net_g"]
        # one target speaker, initialised from base speaker 0 (like upstream fine-tuning)
        sd["embed_speaker.weight"] = sd["embed_speaker.weight"][:1]
        sd["key_value_speaker_embedding.weight"] = sd["key_value_speaker_embedding.weight"][:1]
        sd["vq.codebooks"] = sd["vq.codebooks"][:1]
        print(net_g.load_state_dict(sd, strict=False))
        print(net_d.load_state_dict(ck["net_d"], strict=False))
        balancer.load_state_dict(ck["grad_balancer"])
        if scaler.is_enabled():
            scaler.load_state_dict(ck["grad_scaler"])
        del ck, sd

        def wav_iter(files):
            import torchaudio

            for f in files:
                w, sr = torchaudio.load(str(f), backend="soundfile")
                w = w.mean(0, keepdim=True).to(device)
                if sr != h.in_sample_rate:
                    w = b.get_resampler(sr, h.in_sample_rate, device)(w)
                yield w[:, None, :]

        print("building kNN-VQ codebook of the target ...")
        net_g.initialize_vq([wav_iter(train_files)])
    net_g.train()
    net_d.train()

    def lr_lambda(it):
        return it / h.warmup_steps if it < h.warmup_steps else h.learning_rate_decay ** (it - h.warmup_steps)

    sched_g = torch.optim.lr_scheduler.LambdaLR(optim_g, lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(optim_d, lr_lambda)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(start + 1):
            sched_g.step()
            sched_d.step()

    config = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in h.items()}
    config.update(steps=args.steps, batch=args.batch, start_step=start, data=str(args.data), train_files=len(train_files), val_files=len(val_files),
                  dataset_minutes=round(minutes, 2), target_f0_hz=round(target_f0, 2), amp=args.amp,
                  base="beatrice-trainer 2.0.0-rc.0 " + bc.BEATRICE_COMMIT[:10], sample_rate=args.sample_rate,
                  device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    metrics.log(start, event="start", config=config)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------------------------------------------------------- validation
    val_cache = []
    import torchaudio

    for f in val_files[:24]:
        w, sr = torchaudio.load(str(f), backend="soundfile")
        w = w.mean(0)
        w24 = torchaudio.functional.resample(w, sr, 24000)[: 24000 * 8]
        n = (w24.numel() // 240) * 240
        if n < 24000:
            continue
        w24 = w24[:n]
        w24 = w24 / max(w24.abs().max().item(), 1e-3) * 0.5
        w16 = torchaudio.functional.resample(w24, 24000, 16000)[: n // 240 * 160]
        val_cache.append((w16, w24))

    def validate(step):
        if not val_cache:
            return
        net_g.eval()
        mels, louds = [], []
        # no_grad (not inference_mode): upstream caches tensors (loudness filter) reused in training
        with torch.no_grad():
            for w16, w24 in val_cache:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    y = net_g(w16.to(device)[None, None], torch.tensor([0], device=device),
                              torch.tensor([0.0], device=device), torch.tensor([0.0], device=device))[0, 0]
                y = y.float()
                ref = w24.to(device)
                n = min(y.numel(), ref.numel())
                # same floor noise as the training loss so silent parts do not dominate log-mels
                g = torch.Generator(device="cpu").manual_seed(n)
                floor = (torch.randn(n, generator=g) * h.floor_noise_level).to(device)
                y, ref = y[:n] + floor, ref[:n] + floor
                d = 0.0
                for mel in net_g.melspectrograms:
                    d += F.l1_loss(net_g._normalize_melsp(mel(y[:n])), net_g._normalize_melsp(mel(ref[:n]))).item()
                mels.append(d / len(net_g.melspectrograms))
                ly = b.compute_loudness(y[None, :n], 24000, [2048])[0]
                lr_ = b.compute_loudness(ref[None, :n], 24000, [2048])[0]
                louds.append(F.mse_loss(ly, lr_).item())
        net_g.train()
        del y, ref, ly, lr_
        if device.type == "cuda":  # like upstream: full-length val clips fragment the allocator
            torch.cuda.empty_cache()
        metrics.log(step, val={"mel": float(np.mean(mels)), "loudness": float(np.mean(louds))})
        print(f"[val {step}] mel {np.mean(mels):.4f} loudness {np.mean(louds):.4f}")

    def save(step):
        state = {
            "iteration": step, "net_g": net_g.state_dict(), "phone_extractor": pe.state_dict(),
            "pitch_estimator": pi.state_dict(), "net_d": {k: v.half() for k, v in net_d.state_dict().items()},
            "optim_g": compressed_optim(b, optim_g), "optim_d": compressed_optim(b, optim_d),
            "grad_balancer": balancer.state_dict(), "grad_scaler": scaler.state_dict(), "h": dict(h),
            "voxmorph": {"target_f0_hz": target_f0, "dataset_minutes": minutes, "steps": step,
                         "name": args.name or args.data.name, "sample_rate": args.sample_rate},
        }
        path = out / "ckpt" / f"step_{step:08d}.pt.gz"
        with gzip.open(path, "wb", compresslevel=3) as f:
            torch.save(state, f)
        shutil.copy(path, latest)
        for old in sorted((out / "ckpt").glob("step_*.pt.gz"))[: -args.keep]:
            old.unlink()
        metrics.log(step, event="checkpoint", path=str(path.relative_to(out)).replace("\\", "/"))

    if start == 0:
        validate(0)

    # ---------------------------------------------------------------- training loop
    acc: dict[str, list[float]] = {}
    data_iter = iter(loader)
    n_oom = n_oom_run = 0
    t_last = time.time()
    step = start
    try:
        for step in range(start, h.n_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            clean, noisy16, slice_starts, spk, formant = (t.to(device, non_blocking=True) for t in batch)
            try:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    y, y_hat, y_hat_bw, l_loud, l_mel, l_ap, _ = net_g.forward_and_compute_loss(
                        noisy16[:, None, :], spk, formant, slice_start_indices=slice_starts,
                        slice_segment_length=h.segment_length, y_all=clean[:, None, :],
                        enable_loss_ap=h.grad_weight_ap != 0.0)
                    l_d, l_adv, l_fm, _ = net_d.forward_and_compute_loss(y, y_hat)
                if not (torch.isfinite(l_mel) and torch.isfinite(l_d)):
                    print(f"non-finite loss at step {step}, skipping batch")
                    optim_g.zero_grad(set_to_none=True)
                    optim_d.zero_grad(set_to_none=True)
                    continue
                scaler.scale(l_d).backward(retain_graph=True, inputs=list(net_d.parameters()))
                scaler.unscale_(optim_d)
                balancer.backward(
                    {"loss_loudness": l_loud, "loss_mel": l_mel, "loss_adv": l_adv, "loss_fm": l_fm}
                    | ({"loss_ap": l_ap} if h.grad_weight_ap else {}),
                    y_hat_bw, scaler, skip_update_ema=step > 10 and step % 5 != 0)
                scaler.unscale_(optim_g)
                scaler.step(optim_g)
                optim_g.zero_grad(set_to_none=True)
                scaler.step(optim_d)
                optim_d.zero_grad(set_to_none=True)
                scaler.update()
                sched_g.step()
                sched_d.step()
            except torch.OutOfMemoryError:
                # rare peaks (e.g. long pitch-shift augmentation buffers) on a small GPU: skip the batch
                del batch
                optim_g.zero_grad(set_to_none=True)
                optim_d.zero_grad(set_to_none=True)
                y = y_hat = y_hat_bw = l_loud = l_mel = l_ap = l_d = l_adv = l_fm = _ = None
                gc.collect()
                if scaler.is_enabled():  # forget a half-done unscale_() of this step
                    from collections import defaultdict

                    from torch.amp.grad_scaler import _refresh_per_optimizer_state

                    scaler._per_optimizer_states = defaultdict(_refresh_per_optimizer_state)
                torch.cuda.empty_cache()
                n_oom += 1
                n_oom_run += 1
                print(f"CUDA OOM at step {step + 1}, batch skipped ({n_oom} so far)", flush=True)
                if n_oom_run > 20:  # persistently out of memory: lower --batch / --wav-seconds / --vram-gb
                    raise
                if n_oom % 10 == 0:
                    metrics.log(step + 1, perf={"oom_skipped": n_oom})
                continue

            n_oom_run = 0
            for k, v in (("mel", l_mel), ("loudness", l_loud), ("ap", l_ap), ("adv", l_adv), ("fm", l_fm), ("disc", l_d)):
                acc.setdefault(k, []).append(float(v))
            if (step + 1) % args.log_every == 0 or step == start:
                loss = {k: float(np.mean(v)) for k, v in acc.items()}
                loss["total"] = loss["mel"] + loss["loudness"] + loss["adv"] + loss["fm"]
                dt = time.time() - t_last
                t_last = time.time()
                extra = {}
                if device.type == "cuda":
                    extra["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                metrics.log(step + 1, epoch=int((step + 1) * h.batch_size / max(1, len(train_files))),
                            lr=sched_g.get_last_lr()[0], loss=loss,
                            perf={"sec_per_step": round(dt / max(1, len(acc["mel"])), 4), **extra})
                print(f"step {step + 1}: " + " ".join(f"{k} {v:.4f}" for k, v in loss.items()), extra, flush=True)
                acc = {}
            if (step + 1) % args.val_every == 0 or step + 1 == h.n_steps:
                validate(step + 1)
            if (step + 1) % args.ckpt_every == 0 or step + 1 == h.n_steps:
                save(step + 1)
        step = h.n_steps
    except Exception as e:  # log for the GUI, then re-raise
        metrics.log(step, event="error", message=f"{type(e).__name__}: {e}")
        raise

    if args.export:
        import export_vxm

        dst = out / "export" / "voice.vxm"
        export_vxm.export(latest, dst, sample_rate=args.sample_rate, precisions=["fp32"],
                          name=args.name or args.data.name)
        metrics.log(step, event="export", path="export/voice.vxm", abs_path=str(dst.resolve()))
    metrics.log(step, event="done")
    print("done")


if __name__ == "__main__":
    main()
