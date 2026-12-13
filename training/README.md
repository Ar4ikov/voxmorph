# VoxMorph neural voice conversion - training & export

Scripts that turn a few minutes (better: 30-90 min) of recordings of one person into a
`.vxm` model (see [`docs/vxm-format.md`](../docs/vxm-format.md)) that VoxMorph runs in real time
through ONNX Runtime: **any input speaker -> the target voice**, streaming, 28.5 ms algorithmic
latency (+ one 20 ms block of buffering), CPU real-time.

| file | purpose |
|------|---------|
| `train.py` | fine-tune the pretrained Beatrice 2 base on your voice; writes `metrics.jsonl` ([format](../docs/metrics-jsonl.md)) |
| `export_vxm.py` | checkpoint -> `.vxm` (one per precision), verifies the streaming ONNX against torch and against the offline model, measures latency and real-time factor |
| `streaming.py` | block-streaming re-implementation of Beatrice inference with explicit state tensors (what gets exported) |
| `beatrice_compat.py` | fetches the pinned upstream Beatrice trainer (MIT) and imports its model classes |
| `evaluate.py` | converts held-out clips of other speakers with the `.vxm` (ORT, block by block) and reports speaker similarity (Resemblyzer) and intelligibility (Whisper CER) |
| `make_dummy_vxm.py` | tiny gain + one-block-delay model (no NN) for testing the Rust runtime; `examples/passthrough.vxm` |
| `requirements.txt` | Python dependencies |

## 1. Decision: Beatrice 2 (fine-tuned) + our own streaming ONNX export

Checked on 2026-12-12 against the actual repositories (not from memory):

| candidate | what was found | verdict |
|-----------|----------------|---------|
| **LLVC** (KoeAI) | `github.com/KoeAI/LLVC` returns **404** (GitHub API); only the weights repo `huggingface.co/KoeAI/llvc_models` (tag `license:mit`) remains: `G_500000.pth` checkpoints trained to convert LibriSpeech -> one fixed LibriSpeech speaker (`f_8312`), plus RVC/QuickVC teacher weights. | No training code any more; the pretrained student is for a different target, so we would need a teacher VC, parallel-data generation and a student trained (LLVC: 500k steps) from that. Too much risk / compute for ~4 GB VRAM. |
| **Beatrice 2** (fierce-cats / Project Beatrice) | `huggingface.co/fierce-cats/beatrice-trainer`, **MIT** code and weights (model card `license: mit`), release 2.0.0-rc.0 (2025-08-31). Pretrained PhoneExtractor, PitchEstimator and a 200-speaker LibriTTS-R base generator for fine-tuning; default fine-tune 10k steps. README targets: ~50 ms *measured* end-to-end latency in their VST, RTF < 0.2 single-thread on an i7-1165G7, < 30 MB. All convolutions are causal with explicit `delay` (look-ahead) parameters, attention is causal. | **Chosen.** Built for exactly this use (small data, real time, CPU). Only offline PyTorch inference is public (the real-time engine is a closed C++ VST), so we wrote `streaming.py`: a sample-accurate block-streaming rewrite with explicit state I/O that exports to plain ONNX. |
| RVC v2 + ONNX | HuBERT/ContentVec (~95 M params) feature extractor + non-causal generator; real-time clients run overlapping windows of hundreds of ms. | Not low-latency / not truly streaming. Not pursued. |
| StreamVC, Seed-VC, others | not evaluated in this session (no code was checked). | - |

Why Beatrice fits the criteria:

* **Latency**: analysis looks ahead 2.5 ms (phone features) and the generator 20 ms (prenet
  `delay=2` frames), plus 5 ms post-filter centring and ~1 ms resampling -> **685 samples =
  28.5 ms** network latency at 24 kHz, measured by `export_vxm.py` (cross-correlation against the time-aligned offline model).
* **Little data**: fine-tuning the pretrained generator works from minutes of audio; content and
  pitch encoders stay frozen.
* **Size**: ~38 MB fp32 `.vxm`, ~24 MB fp16/bf16 (section 6).
* **License**: MIT for code and base weights (the base was trained on ReazonSpeech, VocalSet,
  DNS-Challenge subsets and LibriTTS-R; see the upstream assets README). Our scripts are MIT OR
  Apache-2.0 like the rest of VoxMorph. The upstream trainer is *fetched* at a pinned commit
  (`beatrice_compat.py`), not vendored.
* **Fits 4 GB**: upstream default (batch 8 x 4 s) needs ~9 GB; batch 3 x 2 s needs 3.3 GB.

### How the streaming export works (`streaming.py`)

One ONNX call = one block of `frames_per_block` x 10 ms. Inside the graph:

1. `sample_rate` -> 16 kHz analysis (windowed-sinc block matrix; identity at 16 kHz).
2. PhoneExtractor (strided conv front-end on a 240-sample window per 10 ms frame, 20 ConvNeXt
   blocks with causal self-attention over 4 interleaved phases; K/V cache of `attn_window`
   positions per phase, validity-masked during start-up).
3. PitchEstimator features (DFT / autocorrelation as matmuls and convs), ConvNeXt, the upstream
   `sample_pitch`, then `pitch_shift` (semitones x 8 bins) exactly like upstream.
4. Generator: prenet with cross-attention to the (constant) target speaker K/V, IR, aperiodicity
   and post-filter networks.
5. Source-filter synthesis at 24 kHz: oscillator phase as state, up to `max_pulses` pitch pulses
   per frame rendered with fractional delay (fixed-shape, no NonZero/Scatter), noise from a fixed
   table + counter (no RNG op), Hann overlap-add, 512-tap per-frame post-filter, overlap tails
   as state.
6. 24 kHz -> `sample_rate`.

All state is packed in 5 flat tensors (`state_in_audio`, `state_in_phone`, `state_in_phone_kv`,
`state_in_pitch`, `state_in_voc`); shapes are in `meta.json`. Verified: ORT vs torch max abs diff
~1e-6; torch-streaming vs upstream offline (same 16 kHz input, deterministic noise, no attention
dropout) with an attention window covering the whole clip (`--attn-window 1000`): SNR 41 dB,
log-mel difference 0.012 dB, measured latency = analytic latency (685 samples). With the default
window of 100 the remaining difference is the limited attention context (section 6).

Deviations from offline upstream inference (by design): attention context limited to
`attn_window` (default 100 positions per phase = 4 s of history, the length of the training
crops; offline sees the whole file),
deterministic noise table, pulses crossing a frame boundary use the next frame's IR, and the
start-up (first 2 frames) uses causal instead of reflect padding. Upstream `CrossAttention` also
applies dropout at inference; we don't.

## 2. Sample rates

The network itself is pretrained at **16 kHz analysis / 24 kHz synthesis** (hop 10 ms); these are
fixed by the pretrained weights. `--sample-rate` (export, also recorded by `train.py`) only
changes the I/O rate via in-graph resampling:

| `--sample-rate` | backing | notes |
|-----------------|---------|-------|
| 24000 (default) | pretrained, native output | no output resampling, lowest cost |
| 16000 | pretrained | output band-limited to 8 kHz |
| 44100, 48000 | pretrained | upsampled 24k output: no content above 12 kHz (+~1 ms resampler delay) |

Training a native 44.1/48 kHz generator would need a new vocoder geometry (hop 441/480,
1024-tap IRs) trained from scratch on hundreds of hours - not supported by these scripts.
VoxMorph resamples from/to its 48 kHz engine anyway, so 24000 is the recommended default.

## 3. Precisions

`export_vxm.py --precision fp32|fp16|bf16|int8|int4|all` writes one `.vxm` per precision
(`voice.vxm` for a single fp32 export, else `voice.<precision>.vxm`), `meta.precision` set,
graph I/O always fp32. Numbers for the final model are in section 6.

* fp32 - reference.
* fp16 - fp16 weights *and* compute for the phone-extractor and generator ConvNeXt stacks; graph
  I/O, the pitch estimator, the DSP (oscillator phase, noise counter, DFT/resampling matrices -
  fp16 cannot even index the 131072-entry noise table) and LayerNorm/Softmax stay fp32. Uses
  onnxconverter-common's tensor conversion, but with our own *region* converter
  (`_fp16_region_convert`): `convert_float_to_float16` with a node block list wraps every blocked
  node in casts, round-tripping most of this graph through fp16 (7 dB log-mel error). ORT CPU has
  few fp16 kernels, so on CPU fp16 is slower than fp32; its value is the smaller file.
* bf16 - phone-extractor/generator weights stored as bf16, cast to fp32 in-graph (ORT has no
  general bf16 CPU kernels, so compute stays fp32): smaller file, fp32 speed.
* int8 - ORT dynamic quantisation (`MatMulInteger`) of the generator MatMuls (pointwise convs,
  attention projections). `--quant-scope generator+phone` also quantises the phone extractor
  (measured 3.6 dB log-mel error on the base model: not recommended). Depthwise convs, the pitch
  estimator (quantised pitch bins are fragile) and DSP always stay fp32.
* int4 - weight-only `MatMulNBits` (block 32) on the same MatMuls.
* fp8 / fp4 - **not offered**: ONNX Runtime has no general fp8/fp4 kernels and RTX 20/30 GPUs
  have no fp8/fp4 hardware.

## 4. Usage

```sh
python -m venv venv && . venv/bin/activate          # Windows: venv\Scripts\activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# first run clones the pinned Beatrice trainer (~450 MB) into training/third_party/
python train.py --data /path/to/voice --out runs/myvoice --steps 20000 --batch 3 --wav-seconds 2
python export_vxm.py --ckpt runs/myvoice/checkpoint_latest.pt.gz --out export/myvoice.vxm --precision all \
    --test-audio /path/to/voice/wav/some_clip.wav
python evaluate.py --vxm export/myvoice.vxm --target-dir /path/to/voice/wav --target-val /path/to/voice/val.txt \
    --librispeech ls_test_clean.parquet   # or an extracted LibriSpeech/test-clean folder
```

`--data` is a folder with `wav/` (or audio files directly) and optional `val.txt` / `train.txt`
(file names, one per line). Mono speech of one person, 2-30 s clips, little music/noise.
`train.py` flags used by the VoxMorph Training Lab: `--data --out --steps --batch` (+ optional
`--resume`, `--export`, `--sample-rate`, `--wav-seconds`, `--vram-gb`, `--amp`, `--num-workers`).
Metrics: `loss.{mel,loudness,ap,adv,fm,disc,total}`, `val.{mel,loudness}` (self-reconstruction
log-mel L1 on held-out target clips), `perf.{sec_per_step,gpu_mem_gb}`; events `start` (with
`config.steps`), `checkpoint`, `export`, `done`, `error`.

### Recommended configs

| machine | command line | notes |
|---------|--------------|-------|
| 24 GB GPU | `--batch 8 --wav-seconds 4 --steps 10000` | upstream defaults, ~9 GB |
| ~4 GB free (server run below) | `--batch 3 --wav-seconds 2 --steps 20000 --warmup 1500 --vram-gb 3.9` | 3.3 GB peak, ~0.2 s/step on a 3090; a rare batch that runs out of memory is skipped (logged), not fatal |
| **laptop, 6 GB GPU (Windows)** | `--batch 2 --wav-seconds 2 --steps 15000 --warmup 1000 --amp fp16 --num-workers 2 --vram-gb 3.0` | ~2.5 GB peak (batch 2 x 3 s measured 2.69 GB). Windows/WDDM, the desktop and the browser keep 1.5-2.5 GB of a 6 GB card, and batch 3 x 2 s peaks at 3.3 GB - too close. `--num-workers 2` keeps DataLoader overhead low on Windows. Needs `git` and `git-lfs` on PATH (first run clones the pinned trainer) or `--beatrice-dir` pointing at a checkout. Not run in this session. |
| CPU only | works, but ~50x slower | not recommended |

## 5. What the Rust runtime must know

* Inputs `audio [1, block]`, `pitch_shift [1]` (semitones, `pitch_input: true`), 5 states
  `[1, N]` zero-initialised, outputs `audio_out [1, block]` + states. `block` = `sample_rate *
  frames_per_block / 100` (24 kHz, 2 frames -> 480 samples = 20 ms).
* `latency_samples` is the analytic network delay (incl. in-graph resampling), checked against
  the cross-correlation measurement at export; VoxMorph adds its one block of buffering on top.
* `state_in_phone_kv` is big (default window: 2.05 M floats = 8.2 MB) and goes in and out every
  call: keep two preallocated buffers per state and swap them between calls (ORT IoBinding /
  `run_with_iobinding`), do not allocate or copy per call. Concat/Slice on this cache are ~20 % of
  the CPU time. The other states are small (< 300 KB).
* `target_f0_hz` (extra meta key) = mean F0 of the target voice; a good default pitch shift is
  `round(12 * log2(target_f0_hz / user_f0))` (e.g. female -> male voice: about -12).
* First ~1.3 s after a reset the generator warms up (zero history); reset states only on
  device/model changes.

## 6. Results (single target speaker, 76 min train / 4 min val)

Run: server RTX 3090 limited to ~3.7-3.9 GB (other services own the rest), 20 000 steps,
batch 3 x 2 s up to step 14 000 then batch 2 x 2 s (physical VRAM limit, see below), fp16 autocast,
~0.15-0.25 s/step, ~1.2 h of GPU time in total. Exported with `--vq-mix 0.5 --attn-window 100`
(24 kHz, block 480 = 20 ms).

**Validation** (`val.mel`, log-mel L1 of self-reconstruction on 31 held-out target clips):
1.80 (base, step 0) -> 1.40 (1k) -> 1.25-1.34 (5k-20k, noisy; 1.265 at 20k). Most of the gain
comes in the first ~5k steps.

**Latency**: 685 samples @ 24 kHz = **28.5 ms** algorithmic (analytic, confirmed by
cross-correlation against the offline model at export), plus VoxMorph's one block (20 ms).

**Speed** (ORT 1.32, one 20 ms block per call, median):

| precision | `.vxm` size | laptop Ryzen 9 5900HS, 1 thread | laptop, default threads | server 5900X (loaded), 1 thread | log-mel diff vs fp32 | max abs err vs fp32 |
|-----------|-------------|---------------------------------|-------------------------|-------------------------------------|----------------------|---------------------|
| fp32 | 38.3 MB | 10.8 ms (RTF 0.54) | 11.4 ms (0.57) | 8.2 ms (0.41) | 0 | 0 |
| fp16 | 24.4 MB | 12.3 ms (0.61) | 12.6 ms (0.63) | 9.2 ms (0.46) | 0.02 dB | 0.049 |
| bf16 | 22.7 MB | - | - | 8.4 ms (0.42) | 0.07 dB | 0.24 |
| int8 | 31.1 MB | 11.1 ms (0.56) | 11.2 ms (0.56) | 8.1 ms (0.40) | 0.43 dB | 0.051 |
| int4 | 30.8 MB | - | - | 8.6 ms (0.43) | 0.97 dB | 0.15 |

DirectML (onnxruntime-directml 1.24, default adapter of the laptop): fp32 9.2 ms (RTF 0.46),
fp16 9.6 ms. The server numbers were taken at load average 13-28 from other users, so the laptop
numbers are the representative ones. "max abs err" compares waveforms and is very sensitive to
phase; the log-mel difference reflects audible differences better. Verdict: **fp32** is the
default; **fp16** or **bf16** if file size matters (indistinguishable); int8/int4 only save ~20 %
(depthwise convs and the big DSP constants stay fp32) with no speed-up and more error: not
worth it for this architecture.

Speed knobs measured on the step-7k checkpoint (server): `--frames-per-block 4` (40 ms block, +20 ms
latency) -> RTF ~0.25; `--opset 20` (single-node GELU) -> 0.38 vs 0.48 on the loaded server but
no gain on the laptop CPU and slower on DirectML (RTF 0.79). Defaults stay opset 17, 2 frames.

**Streaming fidelity** (final checkpoint, vq_mix 0, val clips): ORT vs torch max abs diff 2e-6;
vs offline full-context model: log-mel 1.13 dB, corr 0.96. The difference is the 4 s attention
window (at window 1000 it drops to 0.012 dB, but RTF rises to ~2).

**Quality** (`evaluate.py`, 5 LibriSpeech test-clean speakers 1089 / 672 / 2830 / 4992 / 6930,
4-9 s clips, automatic pitch shift `round(12 log2(132.9 Hz / source F0))`, Resemblyzer cosine
similarity to the centroid of 40 target training clips, Whisper `small` CER):

| | similarity to target | similarity to source | CER |
|-|----------------------|----------------------|-----|
| source clips (unconverted) | 0.657 | 1 | 0.0 % |
| real held-out target clips (ceiling) | 0.866 | - | - |
| converted, final fp32 model (vq_mix 0.5) | **0.828** | 0.632 | **4.8 %** |
| converted, final int8 | 0.829 | 0.633 | 5.3 % |
| converted, step 7k, vq_mix 0 / 0.5 / 1.0 | 0.795 / 0.815 / 0.824 | 0.633 / 0.609 / 0.593 | 2.5 / 4.7 / 6.2 % |

So conversion moves the voice most of the way from the source (0.66) to the real target ceiling
(0.87), and speech stays intelligible (per-clip CER 0-10 %). `vq_mix` trades similarity against
intelligibility; 0.5 was chosen. 5 clips is a small sample and Resemblyzer is a rough measure:
listen to the samples before drawing conclusions.

**What went wrong / caveats**

* The GPU was physically full: other services hold 19.15 GiB of the 23.56 GiB, and our process
  (3.9 GiB cap + CUDA context) hit the ceiling after ~8k steps. Fixes in `train.py`: a batch
  that runs out of memory is skipped (abort only after 20 in a row), and the CUDA cache is
  emptied after validation (as upstream does). The run was resumed 3 times from checkpoints, and
  finished at batch 2 from step 14 000. `metrics.jsonl` therefore contains 5 `start` and
  3 `error` events (the GUI should treat a later `start` with `start_step` > 0 as a resume). The
  final `export` event was appended by a separate script after `done`; `train.py --export`
  writes it before `done`.
* fp8/fp4 are not exported (see section 3).
* The laptop config (section 4) was not run in this session.
