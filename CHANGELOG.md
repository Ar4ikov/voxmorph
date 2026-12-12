# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
