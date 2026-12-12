# Contributing to VoxMorph

Thanks for helping! Bug reports, presets, DSP improvements and docs are all welcome.

## Setup

```bash
git clone https://github.com/Ar4ikov/voxmorph
cd voxmorph
cargo run --release          # GUI
cargo run --release --bin voxmorph-cli -- presets
```

Linux needs development headers first:
`sudo apt install libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev libx11-dev libxcursor-dev libxi-dev libxrandr-dev libgl1-mesa-dev libvulkan-dev`

## Before opening a pull request

```bash
cargo fmt
cargo clippy --all-targets -- -D warnings
cargo test --release
```

CI runs the same checks on Windows, Linux and macOS.

## Guidelines

- The audio callback must never allocate, lock or block. Keep new DSP code allocation-free in `process`.
- All DSP runs at the engine rate (48 kHz); resample at the device boundary only.
- Add a test in `tests/` for DSP changes (see `tests/psola.rs` for frequency/spectrum checks).
- New built-in presets go in `src/presets.rs`; `every_preset_is_finite_audible_and_never_clips` must stay green.
- Keep pull requests focused, and describe what you changed and how you listened to or measured it.

By contributing you agree that your work is dual-licensed under MIT OR Apache-2.0.
