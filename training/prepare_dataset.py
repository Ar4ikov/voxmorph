#!/usr/bin/env python3
"""Prepare a clean single-speaker speech dataset for voice-conversion training.

Input : a folder of audio files (any format ffmpeg can decode), optionally a transcript JSON.
Output: <out>/wav/*.wav       48 kHz mono 16-bit PCM, peak-normalised, ends trimmed,
                              long clips split at pauses
        <out>/manifest.jsonl  one JSON object per output wav
        <out>/train.txt, <out>/val.txt   wav file names; the split is by SOURCE file, so all
                              chunks of one source land in the same split
        <out>/excluded.jsonl  every skipped source with the reason
        <out>/summary.json    counts and minutes

Pipeline per source file
  1. decode with ffmpeg to float32, mono, target rate (soxr resampler)
  2. optional exact-duplicate removal (md5 of the decoded PCM)
  3. optional music / background-music filter (cheap spectral heuristics, see music_features)
  4. peak-normalise, then trim leading/trailing silence with ffmpeg ``silenceremove``
     (only the ends; inner pauses are kept), keeping ``--keep-silence`` seconds
  5. split clips longer than ``--max-seconds`` at pauses (falls back to the quietest point)
  6. drop chunks shorter than ``--min-seconds`` or nearly silent (useful for separated stems)
  7. peak-normalise every chunk to ``--peak-db`` and write 16-bit WAV

Transcripts (optional): JSON mapping file stem -> text, or stem -> {"text": ...}.
The text is attached only to unsplit clips; split chunks get ``text: ""`` and ``parent_text``.

Requirements: ffmpeg on PATH; Python packages numpy, scipy, soundfile
(``pip install numpy scipy soundfile``). librosa is NOT required.

Examples
  python prepare_dataset.py --input ./my_voice_notes --output ./data/my_speaker
  python prepare_dataset.py --input ./stems --output ./data/singing --glob "**/vocals.wav" \
      --name-from-parent --min-active 0.25
  python prepare_dataset.py --input ./clips --output ./data/x --music-filter --report-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import soundfile as sf

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".webm", ".mp4"}


@dataclass
class Config:
    sr: int = 48000
    peak_db: float = -1.0
    keep_silence: float = 0.1
    silence_db: float = -50.0          # silenceremove threshold after peak normalisation to peak_db
    max_seconds: float = 12.0
    min_seconds: float = 0.7
    min_pause: float = 0.25            # pauses at least this long are preferred split points
    pause_db: float = -35.0            # frame level (rel. to clip peak frame) counted as pause
    min_active: float = 0.0            # min share of frames above active_db (0 = off)
    active_db: float = -35.0           # rel. to the SOURCE peak frame (so stem bleed is dropped)
    music_filter: bool = False
    music_max_dyn_db: float = 15.0     # flagged as music if dyn_db below this AND ...
    music_min_sustain: float = 0.15    # ... sustained-tone share above this


# ----------------------------------------------------------------------------- audio io

def decode(path: Path, sr: int) -> np.ndarray:
    """Decode any file to float32 mono at ``sr`` using ffmpeg (soxr resampler if available)."""
    def cmd(af):
        return ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn",
                "-af", af, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        raw = subprocess.run(cmd(f"aresample={sr}:resampler=soxr"), capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:   # ffmpeg built without libsoxr
        raw = subprocess.run(cmd(f"aresample={sr}"), capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def ffmpeg_filter(y: np.ndarray, sr: int, af: str) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1",
           "-i", "-", "-af", af, "-f", "f32le", "-"]
    out = subprocess.run(cmd, input=y.astype(np.float32).tobytes(), capture_output=True,
                         check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def peak_normalise(y: np.ndarray, peak_db: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 1e-6:
        return y
    return y * (10 ** (peak_db / 20) / peak)


def trim_ends(y: np.ndarray, cfg: Config) -> np.ndarray:
    """ffmpeg silenceremove on the start, then (reversed) on the end only."""
    one = (f"silenceremove=start_periods=1:start_duration=0.02:"
           f"start_threshold={cfg.silence_db}dB:start_silence={cfg.keep_silence}")
    return ffmpeg_filter(y, cfg.sr, f"{one},areverse,{one},areverse")


def frame_db(y: np.ndarray, sr: int, hop_s: float = 0.01) -> np.ndarray:
    hop = max(1, int(sr * hop_s))
    n = len(y) // hop
    if n == 0:
        return np.full(1, -120.0)
    fr = y[: n * hop].reshape(n, hop)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)


# ----------------------------------------------------------------------------- splitting

def split_points(y: np.ndarray, cfg: Config) -> list[tuple[int, int]]:
    """Return [(start, end)] sample ranges, each <= max_seconds, cut inside pauses."""
    sr, hop = cfg.sr, int(cfg.sr * 0.01)
    total = len(y)
    if total <= cfg.max_seconds * sr:
        return [(0, total)]
    db = frame_db(y, sr)
    db = ndi.uniform_filter1d(db, 3)
    quiet = db < db.max() + cfg.pause_db
    # silent runs (in frames)
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    keep = int(cfg.keep_silence / 0.01)
    max_f, min_f = int(cfg.max_seconds / 0.01), int(2.0 / 0.01)
    segs, s, n = [], 0, len(db)
    while n - s > max_f:
        lo, hi = s + min_f, s + max_f
        cands = [r for r in runs if r[1] - r[0] >= cfg.min_pause / 0.01 and lo < (r[0] + r[1]) // 2 <= hi]
        if not cands:   # shorter pauses
            cands = [r for r in runs if r[1] - r[0] >= 5 and lo < (r[0] + r[1]) // 2 <= hi]
        if cands:
            a, b = max(cands, key=lambda r: (r[0] + r[1]) // 2)   # latest pause in the window
            end, nxt = min(a + keep, (a + b) // 2), max(b - keep, (a + b) // 2)
        else:           # no pause at all: cut at the quietest frame
            lo2 = s + int(4.0 / 0.01)
            end = nxt = lo2 + int(np.argmin(db[lo2:hi]))
        segs.append((s, end))
        s = nxt
    segs.append((s, n))
    return [(a * hop, min(total, b * hop)) for a, b in segs]


# ----------------------------------------------------------------------------- music heuristic

def music_features(y: np.ndarray, sr: int) -> dict:
    """Cheap features separating speech from music / speech over background music.

    dyn_db        p95 - p10 of frame energy: clean speech has deep pauses, music fills them
    pause_frac    share of frames > 25 dB below p95
    sustain       share of 150-4000 Hz energy surviving a 0.7 s horizontal median filter
                  (held notes / chords / drones; speech pitch keeps moving)
    sustain_pause the same, restricted to the quieter half of the frames (informative only)
    beat          onset-envelope autocorrelation peak at 60-200 BPM
    """
    from scipy.signal import resample_poly, stft
    target = 16000
    if sr != target:
        g = np.gcd(sr, target)
        y = resample_poly(y, target // g, sr // g).astype(np.float32)
    if len(y) < target // 2:
        y = np.pad(y, (0, target // 2 - len(y)))
    hop = 320                                                      # 20 ms frames
    f, _, Z = stft(y, fs=target, nperseg=1024, noverlap=1024 - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    db = 10 * np.log10(P.sum(0) + 1e-10)
    p95, p10 = np.percentile(db, 95), np.percentile(db, 10)
    quiet = db < np.percentile(db, 50)
    band = (f >= 150) & (f <= 4000)
    Pb = P[band]
    H = np.minimum(ndi.median_filter(Pb, size=(1, 35), mode="nearest"), Pb)   # 0.7 s
    sustain = float(H.sum() / (Pb.sum() + 1e-12))
    sustain_pause = float(H[:, quiet].sum() / (Pb[:, quiet].sum() + 1e-12)) if quiet.any() else 0.0
    L = 10 * np.log10(P + 1e-10)
    oenv = np.maximum(0, np.diff(L, axis=1)).mean(0)
    oenv = oenv - oenv.mean()
    ac = np.correlate(oenv, oenv, mode="full")[len(oenv) - 1:]
    beat = float(ac[15:51].max() / (ac[0] + 1e-12)) if len(ac) > 51 else 0.0
    return {"dyn_db": round(float(p95 - p10), 1), "pause_frac": round(float((db < p95 - 25).mean()), 3),
            "sustain": round(sustain, 3), "sustain_pause": round(sustain_pause, 3),
            "beat": round(beat, 3)}


def is_music(feat: dict, cfg: Config) -> str | None:
    """Conservative rule: music fills the pauses (small dynamic range) AND holds tones.
    Noisy-but-spoken recordings have a small range too, but little sustained tonal energy.
    Calibrate on your own data (--report-only prints the features to excluded.jsonl only
    for flagged clips; use music_features() directly for a full table)."""
    if feat["dyn_db"] < cfg.music_max_dyn_db and feat["sustain"] > cfg.music_min_sustain:
        return "music: no pauses + sustained tones"
    return None


# ----------------------------------------------------------------------------- per file

def process(job: tuple) -> dict:
    """job = (path, key, out_wav_dir, cfg_dict, report_only). Returns a result dict."""
    path, key, out_dir, cfgd, report_only = job
    cfg = Config(**cfgd)
    res = {"src": str(path), "key": key, "chunks": [], "excluded": None}
    try:
        y = decode(Path(path), cfg.sr)
    except subprocess.CalledProcessError as e:
        res["excluded"] = "decode_error: " + e.stderr.decode(errors="replace")[:200]
        return res
    res["src_seconds"] = round(len(y) / cfg.sr, 3)
    res["md5"] = hashlib.md5((y * 32767).astype(np.int16).tobytes()).hexdigest()
    if cfg.music_filter:
        res["music"] = music_features(y, cfg.sr)
        why = is_music(res["music"], cfg)
        if why:
            res["excluded"] = why
            return res
    if report_only:
        return res
    y = peak_normalise(y, cfg.peak_db)
    y = trim_ends(y, cfg)
    if len(y) < cfg.min_seconds * cfg.sr:
        res["excluded"] = "too_short_after_trim"
        return res
    ref_db = frame_db(y, cfg.sr).max()
    segs = split_points(y, cfg)
    for k, (a, b) in enumerate(segs):
        c = y[a:b]
        if len(c) < cfg.min_seconds * cfg.sr:
            continue
        if cfg.min_active > 0:
            active = float((frame_db(c, cfg.sr) > ref_db + cfg.active_db).mean())
            if active < cfg.min_active:
                continue
        c = peak_normalise(c, cfg.peak_db)
        name = f"{key}.wav" if len(segs) == 1 else f"{key}_{k:02d}.wav"
        sf.write(Path(out_dir) / name, c, cfg.sr, subtype="PCM_16")
        res["chunks"].append({"file": name, "seconds": round(len(c) / cfg.sr, 3),
                              "chunk": k, "n_chunks": len(segs)})
    if not res["chunks"]:
        res["excluded"] = "no_usable_chunks"
    return res


# ----------------------------------------------------------------------------- driver

def safe_key(path: Path, root: Path, from_parent: bool) -> str:
    rel = path.relative_to(root)
    base = rel.parent.name if from_parent and rel.parent.name else rel.with_suffix("").as_posix()
    key = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in base)
    return key.strip("_") or "clip"


def load_transcripts(path: str | None) -> dict:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (v.get("text", "") if isinstance(v, dict) else str(v)) for k, v in data.items()}


def run(sources: list[tuple[Path, str, str]], out: Path, cfg: Config, *, val_fraction=0.05,
        seed=1234, dedup=True, workers=8, report_only=False, texts: dict | None = None) -> dict:
    """sources: [(path, key, transcript_key)]. Library entry point (used by wrappers too)."""
    texts = texts or {}
    wav_dir = out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), k, str(wav_dir), asdict(cfg), report_only) for p, k, _ in sources]
    tkey = {k: t for _, k, t in sources}
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(process, jobs, chunksize=2))

    excluded, kept, seen = [], [], {}
    for r in results:
        if dedup and r.get("md5") and r["excluded"] is None:
            if r["md5"] in seen:
                r["excluded"] = f"duplicate_of:{seen[r['md5']]}"
                for c in r["chunks"]:
                    (wav_dir / c["file"]).unlink(missing_ok=True)
                r["chunks"] = []
            else:
                seen[r["md5"]] = r["key"]
        if r["excluded"]:
            excluded.append({"src": r["src"], "key": r["key"], "reason": r["excluded"],
                             **({"music": r["music"]} if "music" in r else {})})
        else:
            kept.append(r)

    rng = random.Random(seed)
    keys = sorted(r["key"] for r in kept if r["chunks"])
    n_val = max(1, round(len(keys) * val_fraction)) if val_fraction > 0 and len(keys) > 1 else 0
    val_keys = set(rng.sample(keys, n_val))
    rows, train, val = [], [], []
    for r in kept:
        text = texts.get(tkey.get(r["key"], ""), "")
        for c in r["chunks"]:
            row = {"file": c["file"], "src": r["src"], "source": r["key"], "seconds": c["seconds"]}
            if c["n_chunks"] == 1:
                row["text"] = text
            else:
                row.update(text="", parent_text=text, chunk=c["chunk"])
            row["split"] = "val" if r["key"] in val_keys else "train"
            rows.append(row)
            (val if r["key"] in val_keys else train).append(c["file"])
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "excluded.jsonl", "w", encoding="utf-8") as fh:
        for row in excluded:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "train.txt").write_text("".join(f + "\n" for f in sorted(train)), encoding="utf-8")
    (out / "val.txt").write_text("".join(f + "\n" for f in sorted(val)), encoding="utf-8")
    reasons: dict[str, int] = {}
    for e in excluded:
        k = e["reason"].split(":")[0]
        reasons[k] = reasons.get(k, 0) + 1
    summary = {
        "sources_in": len(sources), "sources_kept": len(keys), "wav_files": len(rows),
        "minutes": round(sum(r["seconds"] for r in rows) / 60, 2),
        "val_sources": len(val_keys), "val_files": len(val),
        "val_minutes": round(sum(r["seconds"] for r in rows if r["split"] == "val") / 60, 2),
        "excluded_by_reason": reasons, "val_txt_lists": "wav file names",
        "config": asdict(cfg),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with audio files (searched recursively)")
    ap.add_argument("--output", required=True, help="output dataset folder")
    ap.add_argument("--glob", default="**/*", help="glob under --input (default: all audio files)")
    ap.add_argument("--name-from-parent", action="store_true",
                    help="name outputs after the parent folder (e.g. <song>/vocals.wav)")
    ap.add_argument("--transcripts", help="JSON: file stem -> text (or -> {text: ...})")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--peak-db", type=float, default=-1.0)
    ap.add_argument("--keep-silence", type=float, default=0.1, help="seconds kept at each end")
    ap.add_argument("--silence-db", type=float, default=-50.0, help="silenceremove threshold (dBFS)")
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--min-seconds", type=float, default=0.7)
    ap.add_argument("--min-active", type=float, default=0.0,
                    help="drop chunks with fewer active frames than this share (0.2-0.3 for stems)")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-dedup", action="store_true", help="keep exact PCM duplicates")
    ap.add_argument("--music-filter", action="store_true", help="drop clips that look like music")
    ap.add_argument("--music-max-dyn-db", type=float, default=15.0,
                    help="music if p95-p10 frame level range is below this (dB) ...")
    ap.add_argument("--music-min-sustain", type=float, default=0.15,
                    help="... and the held-tone energy share is above this")
    ap.add_argument("--report-only", action="store_true",
                    help="only decode/analyse and write excluded.jsonl + summary, no wavs")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    root = Path(a.input)
    files = sorted(p for p in root.glob(a.glob) if p.is_file() and p.suffix.lower() in AUDIO_EXT)
    if not files:
        sys.exit(f"no audio files under {root}")
    sources, used = [], set()
    for p in files:
        k = base = safe_key(p, root, a.name_from_parent)
        i = 1
        while k in used:
            i += 1
            k = f"{base}_{i}"
        used.add(k)
        sources.append((p, k, p.stem))
    cfg = Config(sr=a.sr, peak_db=a.peak_db, keep_silence=a.keep_silence, silence_db=a.silence_db,
                 max_seconds=a.max_seconds, min_seconds=a.min_seconds, min_active=a.min_active,
                 music_filter=a.music_filter, music_max_dyn_db=a.music_max_dyn_db,
                 music_min_sustain=a.music_min_sustain)
    summary = run(sources, Path(a.output), cfg, val_fraction=a.val_fraction, seed=a.seed,
                  dedup=not a.no_dedup, workers=a.workers, report_only=a.report_only,
                  texts=load_transcripts(a.transcripts))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
