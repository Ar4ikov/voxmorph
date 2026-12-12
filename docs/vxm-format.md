# `.vxm` - VoxMorph voice model format (v1)

A `.vxm` file is a plain **zip archive** (store or deflate) with exactly these entries:

| entry        | content |
|--------------|---------|
| `meta.json`  | metadata, see below |
| `model.onnx` | streaming voice-conversion network (ONNX opset >= 17, fp32 or fp16 weights, fp32 I/O) |
| `LICENSE`    | optional, license text of the weights |

Rename `.vxm` -> `.zip` to inspect it. Everything is open: the network is plain ONNX and the
training / export scripts live in [`training/`](../training).

## Streaming contract of `model.onnx`

The model is called once per **block** of `block` samples at `sample_rate` Hz, mono, in order,
without overlap. It must be causal: output block *k* may depend only on input blocks `<= k`.

Inputs:

| name | shape | dtype | meaning |
|------|-------|-------|---------|
| `audio` | `[1, block]` | f32 | input samples in [-1, 1] |
| `pitch_shift` | `[1]` | f32 | semitones (only if `meta.pitch_input == true`) |
| *state inputs* | as listed in `meta.states` | f32 | recurrent / cache tensors; zeros on the first call |

Outputs:

| name | shape | dtype | meaning |
|------|-------|-------|---------|
| `audio_out` | `[1, block]` | f32 | converted samples |
| *state outputs* | same as the inputs | f32 | fed back as the matching state input next call |

## `meta.json`

```json
{
  "format": "voxmorph-vc",
  "version": 1,
  "name": "My voice",
  "description": "free text",
  "author": "you",
  "license": "CC-BY-4.0",
  "architecture": "llvc-like",
  "sample_rate": 48000,
  "precision": "fp32",
  "block": 256,
  "latency_samples": 416,
  "pitch_input": false,
  "states": [
    { "input": "state_in_0", "output": "state_out_0", "shape": [1, 64, 12] }
  ],
  "created": "2026-12-13T00:00:00Z",
  "training": { "steps": 12000, "dataset_minutes": 31.5 }
}
```

* `latency_samples` - algorithmic delay of the network itself at `sample_rate` (lookahead +
  internal delay). VoxMorph adds one block of buffering on top and reports the total.
* `sample_rate` - any rate; VoxMorph resamples from/to its 48 kHz engine. Supported by the
  training scripts: 16000, 24000, 44100, 48000 (higher = more air, more compute).
* `precision` - weight precision inside `model.onnx`: `fp32`, `fp16`, `bf16`, `int8`
  (QDQ / dynamic quantisation) or `int4` (weight-only `MatMulNBits`, only for MatMul-heavy
  models). Graph inputs/outputs are always fp32 (casts live inside the graph). One `.vxm`
  holds one precision; exporters can emit several files (`voice.fp16.vxm`, `voice.int8.vxm`).
  fp8 / fp4 are not offered: ONNX Runtime has no general kernels for them and RTX 20/30-series
  GPUs have no fp8/fp4 hardware.
* `states` - may be empty for stateless models (then the model must be causal within a block).
