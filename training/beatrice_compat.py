"""Locate / fetch the upstream Beatrice trainer and import its model classes.

VoxMorph's neural backend reuses the network definitions and pretrained weights of
**Beatrice Trainer 2.0.0-rc.0** (https://huggingface.co/fierce-cats/beatrice-trainer,
MIT License, (c) 2024 Project Beatrice). We do not vendor its 4.5k-line training script;
instead it is cloned once (pinned to a commit) and imported as a plain module. Everything
upstream keeps under ``if __name__ == "__main__":`` (the training loop) is not executed.

The checkout location is, in order: ``--beatrice-dir`` argument, ``$BEATRICE_DIR``,
``<this dir>/third_party/beatrice-trainer``.
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

BEATRICE_REPO = "https://huggingface.co/fierce-cats/beatrice-trainer"
BEATRICE_COMMIT = "f34836de014b86956096878aecb8d3b17feaaa0b"  # 2.0.0-rc.0 (2025-08-31)

PRETRAINED_PHONE = "assets/pretrained/122_checkpoint_03000000.pt"
PRETRAINED_PITCH = "assets/pretrained/104_3_checkpoint_00300000.pt"
PRETRAINED_BASE = "assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz"

_module = None


def patch_torchaudio() -> None:
    """Make new torchaudio releases look like the ones Beatrice was written for.

    torchaudio 2.9+ removed ``list_audio_backends`` and routes ``load`` / ``save`` through the
    optional ``torchcodec`` package. Beatrice asserts the soundfile backend at import time and
    calls ``torchaudio.load(file, backend="soundfile")``. Where those are missing or would need
    torchcodec, provide soundfile-based versions with the classic signatures. Idempotent;
    a no-op on old torchaudio versions where everything still works.
    """
    import torchaudio

    if getattr(torchaudio, "_voxmorph_patched", False):
        return
    import numpy as np
    import soundfile as sf
    import torch

    def has_torchcodec() -> bool:
        try:
            import torchcodec  # noqa: F401

            return True
        except Exception:
            return False

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    ver = tuple(int(x) for x in torchaudio.__version__.split("+")[0].split(".")[:2] if x.isdigit())
    if ver >= (2, 9) and not has_torchcodec():

        def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None,
                 buffer_size=4096, backend=None):
            if hasattr(uri, "read"):
                data, sr = sf.read(uri, dtype="float32", always_2d=True)
                data = data[frame_offset:] if num_frames < 0 else data[frame_offset:frame_offset + num_frames]
            else:
                stop = None if num_frames < 0 else frame_offset + num_frames
                data, sr = sf.read(os.fspath(uri), start=frame_offset, stop=stop, dtype="float32", always_2d=True)
            t = torch.from_numpy(np.ascontiguousarray(data.T if channels_first else data))
            return t, sr

        def save(uri, src, sample_rate, channels_first=True, format=None, encoding=None,
                 bits_per_sample=None, buffer_size=4096, backend=None, compression=None):
            x = src.detach().cpu().numpy()
            if x.ndim == 1:
                x = x[None]
            sf.write(os.fspath(uri) if not hasattr(uri, "write") else uri,
                     x.T if channels_first else x, int(sample_rate),
                     subtype="PCM_16" if bits_per_sample == 16 else None, format=format)

        torchaudio.load = load
        torchaudio.save = save
    torchaudio._voxmorph_patched = True


def default_dir() -> Path:
    env = os.environ.get("BEATRICE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "third_party" / "beatrice-trainer"


def ensure_checkout(path: Path | None = None) -> Path:
    """Clone (git + git-lfs) the pinned Beatrice trainer if it is not there yet."""
    path = Path(path) if path else default_dir()
    if (path / "beatrice_trainer" / "__main__.py").is_file() and (path / PRETRAINED_BASE).is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if not (path / ".git").is_dir():
        print(f"cloning {BEATRICE_REPO} -> {path} (~450 MB incl. pretrained weights and noise/IR assets)")
        subprocess.check_call(["git", "clone", BEATRICE_REPO, str(path)], env=env)
    subprocess.check_call(["git", "-C", str(path), "checkout", "-q", BEATRICE_COMMIT], env=env)
    subprocess.check_call(["git", "-C", str(path), "lfs", "pull"], env=env)
    return path


def load_module(path: Path | None = None):
    """Import ``beatrice_trainer/__main__.py`` as module ``beatrice_core`` (cached)."""
    global _module
    if _module is not None:
        return _module
    path = ensure_checkout(path)
    patch_torchaudio()
    # spawned DataLoader workers (Windows / macOS) re-import ``beatrice_core`` from
    # beatrice_core.py next to this file; tell them where the checkout is
    os.environ["BEATRICE_DIR"] = str(Path(path).resolve())
    spec = importlib.util.spec_from_file_location("beatrice_core", path / "beatrice_trainer" / "__main__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["beatrice_core"] = mod
    spec.loader.exec_module(mod)
    mod.BEATRICE_DIR = path
    _module = mod
    return mod


def load_checkpoint(file: Path):
    """Load a Beatrice-style checkpoint (``.pt`` or gzip-compressed ``.pt.gz``)."""
    import torch

    file = Path(file)
    if file.suffix == ".gz":
        with gzip.open(file, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=True)
    return torch.load(file, map_location="cpu", weights_only=True)


def build_models(ckpt: dict, n_speakers: int | None = None, beatrice_dir: Path | None = None):
    """Rebuild (phone_extractor, pitch_estimator, net_g) from a checkpoint dict, in eval mode.

    The checkpoint must contain ``net_g``; ``phone_extractor``/``pitch_estimator`` are taken
    from it when present, else from the pretrained files of the Beatrice checkout.
    """
    b = load_module(beatrice_dir)
    root = b.BEATRICE_DIR
    pe = b.PhoneExtractor().eval().requires_grad_(False)
    if "phone_extractor" in ckpt:
        pe.load_state_dict(ckpt["phone_extractor"])
    else:
        pe.load_state_dict(load_checkpoint(root / PRETRAINED_PHONE)["phone_extractor"], strict=False)
    pi = b.PitchEstimator().eval().requires_grad_(False)
    if "pitch_estimator" in ckpt:
        pi.load_state_dict(ckpt["pitch_estimator"])
    else:
        pi.load_state_dict(load_checkpoint(root / PRETRAINED_PITCH)["pitch_estimator"])
    sd = ckpt["net_g"]
    if n_speakers is None:
        n_speakers = sd["embed_speaker.weight"].shape[0]
    h = ckpt.get("h", {})
    net_g = b.ConverterNetwork(
        pe, pi, n_speakers, h.get("pitch_bins", 448), h.get("hidden_channels", 256),
        h.get("vq_topk", 4), h.get("training_time_vq", "none"),
        h.get("phone_noise_ratio", 0.5), h.get("floor_noise_level", 1e-3),
    )
    missing, unexpected = net_g.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("melspectrograms")]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={bad[:8]} unexpected={unexpected[:8]}")
    net_g.eval().requires_grad_(False)
    return pe, pi, net_g
