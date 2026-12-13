#!/usr/bin/env python3
"""Evaluate a ``.vxm`` model the way VoxMorph runs it (block-by-block in onnxruntime, CPU).

For N held-out clips of *other* speakers (default: LibriSpeech test-clean, one clip per speaker):

* converts each clip (pitch shift = 12*log2(target_f0 / source_f0), rounded, unless
  ``--pitch-shift`` is given),
* speaker similarity (Resemblyzer d-vector cosine) of the conversion to the target speaker
  centroid (built from target recordings) and to the source speaker,
* intelligibility: Whisper CER of the conversion vs the reference transcript (and of the
  unconverted source as a baseline),
* writes converted wavs to ``--samples``.

Example::

    python evaluate.py --vxm export/my_voice.vxm --target-dir data/my_voice/wav \
        --librispeech data/public/LibriSpeech/test-clean --n 5 --samples eval_samples --out eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf


def load(path, sr):
    import librosa

    w, s = sf.read(str(path), dtype="float32", always_2d=True)
    w = w.mean(1)
    if s != sr:
        w = librosa.resample(w, orig_sr=s, target_sr=sr)
    return w.astype(np.float32)


def mean_f0(w, sr):
    import pyworld

    f0, _ = pyworld.dio(w.astype(np.float64), sr)
    f0 = f0[f0 > 0]
    return float(np.exp(np.log(f0).mean())) if len(f0) else float("nan")


def cer(ref: str, hyp: str) -> float:
    import jiwer

    norm = lambda s: " ".join("".join(c.lower() if c.isalnum() or c.isspace() else " " for c in s).split())
    return float(jiwer.cer(norm(ref), norm(hyp)))


class VxmRunner:
    def __init__(self, path: Path, threads: int = 0):
        import onnxruntime as ort

        z = zipfile.ZipFile(path)
        self.meta = json.loads(z.read("meta.json"))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(z.read("model.onnx"), so, providers=["CPUExecutionProvider"])

    def convert(self, w: np.ndarray, pitch_shift: float = 0.0) -> np.ndarray:
        m = self.meta
        blk = m["block"]
        lat = m["latency_samples"]
        x = np.concatenate([w, np.zeros(lat + blk, np.float32)])
        x = x[: (len(x) // blk) * blk]
        st = {s["input"]: np.zeros(s["shape"], np.float32) for s in m["states"]}
        outs = ["audio_out"] + [s["output"] for s in m["states"]]
        ys = []
        for i in range(0, len(x), blk):
            feeds = {"audio": x[None, i:i + blk], **st}
            if m.get("pitch_input"):
                feeds["pitch_shift"] = np.array([pitch_shift], np.float32)
            r = self.sess.run(outs, feeds)
            ys.append(r[0][0])
            for s, v in zip(m["states"], r[1:]):
                st[s["input"]] = v
        y = np.concatenate(ys)[lat: lat + len(w)]  # compensate the algorithmic latency
        return y


def parquet_to_dirs(parquet: Path, out: Path) -> Path:
    """Unpack a HF ``openslr/librispeech_asr`` parquet shard into LibriSpeech-style folders."""
    import io

    import pyarrow.parquet as pq

    if out.is_dir() and any(out.iterdir()):
        return out
    t = pq.read_table(str(parquet), columns=["audio", "text", "speaker_id", "chapter_id", "id"]).to_pylist()
    for r in t:
        d = out / str(r["speaker_id"]) / str(r["chapter_id"])
        d.mkdir(parents=True, exist_ok=True)
        w, s = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        sf.write(d / f"{r['id']}.flac", w, s)
        with open(d / f"{r['speaker_id']}-{r['chapter_id']}.trans.txt", "a") as f:
            f.write(f"{r['id']} {r['text']}\n")
    return out


def librispeech_clips(root: Path, n: int, seed: int = 0, min_s=4.0, max_s=10.0):
    if root.suffix == ".parquet":
        root = parquet_to_dirs(root, root.with_suffix(""))
    rnd = random.Random(seed)
    speakers = sorted(p for p in root.iterdir() if p.is_dir())
    rnd.shuffle(speakers)
    clips = []
    for spk in speakers:
        trans = {}
        for tf in spk.rglob("*.trans.txt"):
            for ln in tf.read_text().splitlines():
                k, t = ln.split(" ", 1)
                trans[k] = t
        cands = []
        for f in sorted(spk.rglob("*.flac")):
            d = sf.info(str(f)).duration
            if min_s <= d <= max_s and f.stem in trans:
                cands.append((f, trans[f.stem]))
        if cands:
            clips.append((spk.name, *rnd.choice(cands)))
        if len(clips) >= n:
            break
    return clips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vxm", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, required=True, help="target speaker recordings (for the d-vector centroid)")
    ap.add_argument("--librispeech", type=Path, required=True, help="LibriSpeech split dir, or a HF openslr/librispeech_asr .parquet shard (source speakers)")
    ap.add_argument("--target-val", type=Path, default=None,
                    help="val.txt of the target dataset: excluded from the centroid, used as similarity ceiling")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--pitch-shift", type=float, default=None, help="fixed semitones (default: auto from F0)")
    ap.add_argument("--whisper", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--samples", type=Path, default=None, help="dir for converted wavs")
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from resemblyzer import VoiceEncoder, preprocess_wav

    run = VxmRunner(args.vxm)
    sr = run.meta["sample_rate"]
    enc = VoiceEncoder("cpu")
    tfiles = sorted(args.target_dir.glob("*.wav"))
    held = set()
    if args.target_val and args.target_val.is_file():
        held = {ln.strip() for ln in args.target_val.read_text(encoding="utf-8").splitlines() if ln.strip()}
    pool = [f for f in tfiles if f.name not in held]
    tfiles = random.Random(1).sample(pool, min(40, len(pool)))
    temb = np.mean([enc.embed_utterance(preprocess_wav(load(f, 16000), 16000)) for f in tfiles], 0)
    temb /= np.linalg.norm(temb)
    # reference ceiling: real held-out target recordings vs the centroid
    hv = [f for f in sorted(args.target_dir.glob("*.wav")) if f.name in held][:10]
    sim_heldout = float(np.mean([enc.embed_utterance(preprocess_wav(load(f, 16000), 16000)) @ temb for f in hv])) if hv else None
    target_f0 = run.meta.get("target_f0_hz") or mean_f0(np.concatenate([load(f, 16000) for f in tfiles[:10]]), 16000)

    import whisper

    wm = whisper.load_model(args.whisper, device="cpu")

    def asr(w16):
        return wm.transcribe(w16.astype(np.float32), language=args.language, fp16=False)["text"]

    rows = []
    if args.samples:
        args.samples.mkdir(parents=True, exist_ok=True)
    for i, (spk, f, text) in enumerate(librispeech_clips(args.librispeech, args.n)):
        src = load(f, sr)
        src16 = load(f, 16000)
        f0s = mean_f0(src16, 16000)
        ps = args.pitch_shift if args.pitch_shift is not None else float(round(12 * math.log2(target_f0 / f0s)))
        y = run.convert(src, ps)
        import librosa

        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        e_src = enc.embed_utterance(preprocess_wav(src16, 16000))
        e_y = enc.embed_utterance(preprocess_wav(y16, 16000))
        row = {
            "speaker": spk, "file": f.name, "seconds": round(len(src) / sr, 2), "source_f0": round(f0s, 1),
            "pitch_shift": ps,
            "sim_conv_target": float(e_y @ temb), "sim_conv_source": float(e_y @ e_src),
            "sim_source_target": float(e_src @ temb),
            "cer_source": cer(text, asr(src16)), "cer_conv": cer(text, asr(y16)),
        }
        rows.append(row)
        print(json.dumps(row))
        if args.samples and i < args.n_samples:
            sf.write(args.samples / f"{i + 1:02d}_{spk}_source.wav", src, sr)
            sf.write(args.samples / f"{i + 1:02d}_{spk}_converted.wav", y, sr)
    summ = {k: float(np.mean([r[k] for r in rows])) for k in
            ("sim_conv_target", "sim_conv_source", "sim_source_target", "cer_source", "cer_conv")}
    res = {"vxm": str(args.vxm), "meta": {k: run.meta[k] for k in ("sample_rate", "block", "latency_samples", "precision")},
           "target_f0_hz": target_f0, "sim_target_heldout_vs_centroid": sim_heldout, "mean": summ, "clips": rows}
    print(f"ceiling: held-out real target clips vs centroid = {sim_heldout}")
    print(json.dumps(summ, indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
