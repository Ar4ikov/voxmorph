# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.1] - 2026-12-13

### Fixed
- AI voice on GPU: the recurrent state of the model now stays on the device between blocks
  (ping-pong I/O binding) instead of travelling host -> GPU -> host every 20 ms. DirectML
  inference is about 2x faster (about 5 ms per 20 ms block for a 38 MB Beatrice-based model on an RTX 3060 Laptop) and no
  longer floods the GPU bus. Output is bit-identical to before.
- Dropouts in AI mode: the model is warmed up when it is loaded, its real speed on this machine
  is measured and the real-time margin is sized from it; the audio device's callback size is
  taken into account up front. No more clicks while the stream settles.
- The AI worker thread runs at high priority.
- Random crashes in the UI renderer ("Failed to create staging buffer") when the GPU was busy
  with inference: the UI now renders on the low-power GPU (integrated one on hybrid laptops),
  DirectML explicitly uses the high-performance GPU. `WGPU_POWER_PREF=high` restores the old
  behaviour.
- `crash.log` keeps all crashes with time, thread and backtrace instead of only the last one.

## [0.2.0] - 2026-12-13

### Added
- **AI voice mode**: neural voice conversion with `.vxm` models (zip of `model.onnx` +
  `meta.json`, see `docs/vxm-format.md`) running in ONNX Runtime on a worker thread; any model
  sample rate (16 / 24 / 44.1 / 48 kHz), fp32 / fp16 / bf16 / int8 / int4 weights, CPU or GPU
  (DirectML on Windows), model hot-swap, live inference load, precision variants.
- **Training Lab** window: live loss / validation / learning-rate charts from `metrics.jsonl`,
  analytics (speed, ETA, best values, trends), local training launcher, one-click model loading.
- Open training pipeline in `training/` (dataset preparation, Beatrice-2 based streaming model
  fine-tuning, `.vxm` export in several precisions, evaluation).
- "Track chords (auto)" vocoder carrier: loading a track detects key and chords and just works.
- Reset buttons per tab and "Reset everything to defaults"; presets apply completely.
- Setup help for virtual cables, test tone, Discord tips.

### Fixed
- Knobs could get stuck at their default value when dragged slowly; knobs now turn by dragging
  in any direction, mouse wheel (without scrolling the page) and arrow keys, Shift for fine
  control, click the number to type a value, double-click to reset.
- Smoother clock-drift compensation for virtual cables (no more volume "waves").

## [0.1.0] - 2026-12-12

### Added
- Real-time voice changer with independent pitch and formant shift (TD-PSOLA).
- Auto-tune with 8 scales, adjustable strength and retune speed; monotone robot voice.
- Channel vocoder with the built-in synth, any loaded audio track, or noise as carrier.
- Vocaloid-style mode: retune your voice to a MIDI file, a typed melody, a melody extracted
  from any audio track, or live keyboard notes.
- 33 built-in presets plus user presets (JSON import / export).
- Effects chain: noise gate, EQ, drive, bit-crusher, ring modulator, band limiter,
  compressor, chorus, echo, reverb.
- Offline file processing and the `voxmorph-cli` command line tool (`devices`, `presets`, `render`).
- Audio file decoding via Symphonia (wav, mp3, flac, ogg, m4a, aac, aiff and more).
- Output to any audio device, including virtual audio cables (VB-CABLE, BlackHole, PulseAudio null sinks).
- CI for Windows, Linux and macOS; tagged releases build binaries automatically.
