#!/usr/bin/env python3
"""Build a tiny test `.vxm` that follows the streaming contract in docs/vxm-format.md.

The network is "gain + one block of delay carried through a state tensor":

    audio_out[k] = gain * audio[k - 1]      (block k-1 comes from state_in_0)
    state_out_0  = audio[k]

so it exercises everything the Rust runtime has to get right (block framing, state feedback,
optional pitch_shift input, latency reporting) without any neural network. With
``--pitch-input`` the model also takes ``pitch_shift`` and applies a crude "pitch -> gain"
mapping (``gain * 2**(semitones/12)``, clamped) so the knob has an audible effect.

Only needs ``numpy`` and ``onnx`` (``onnxruntime`` optional, used for the self-test)::

    python make_dummy_vxm.py --out examples/passthrough.vxm
"""
from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_model(block: int, gain: float, pitch_input: bool) -> onnx.ModelProto:
    inputs = [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, block])]
    if pitch_input:
        inputs.append(helper.make_tensor_value_info("pitch_shift", TensorProto.FLOAT, [1]))
    inputs.append(helper.make_tensor_value_info("state_in_0", TensorProto.FLOAT, [1, block]))
    outputs = [
        helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, block]),
        helper.make_tensor_value_info("state_out_0", TensorProto.FLOAT, [1, block]),
    ]
    inits = [numpy_helper.from_array(np.array([gain], np.float32), "gain")]
    nodes = []
    if pitch_input:
        # g = clip(gain * 2^(pitch/12), 0, 4)
        inits += [
            numpy_helper.from_array(np.array([2.0], np.float32), "two"),
            numpy_helper.from_array(np.array([1.0 / 12.0], np.float32), "inv12"),
            numpy_helper.from_array(np.array(0.0, np.float32), "gmin"),
            numpy_helper.from_array(np.array(4.0, np.float32), "gmax"),
        ]
        nodes += [
            helper.make_node("Mul", ["pitch_shift", "inv12"], ["oct"]),
            helper.make_node("Pow", ["two", "oct"], ["ratio"]),
            helper.make_node("Mul", ["gain", "ratio"], ["g_raw"]),
            helper.make_node("Clip", ["g_raw", "gmin", "gmax"], ["g"]),
        ]
        gname = "g"
    else:
        gname = "gain"
    nodes += [
        helper.make_node("Mul", ["state_in_0", gname], ["audio_out"]),
        helper.make_node("Identity", ["audio"], ["state_out_0"]),
    ]
    graph = helper.make_graph(nodes, "voxmorph_dummy", inputs, outputs, inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="voxmorph-make_dummy_vxm"
    )
    model.ir_version = 8  # loadable by onnxruntime >= 1.10
    onnx.checker.check_model(model)
    return model


def self_test(model_bytes: bytes, block: int, gain: float, pitch_input: bool) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed - skipping self-test")
        return
    sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (4, 1, block)).astype(np.float32)
    state = np.zeros((1, block), np.float32)
    outs = []
    for k in range(4):
        feeds = {"audio": x[k], "state_in_0": state}
        if pitch_input:
            feeds["pitch_shift"] = np.zeros(1, np.float32)
        y, state = sess.run(["audio_out", "state_out_0"], feeds)
        outs.append(y)
    y = np.concatenate(outs, 1)[0]
    ref = np.concatenate([np.zeros(block, np.float32), gain * x[:3].reshape(-1)])
    err = float(np.abs(y - ref).max())
    print(f"self-test: max abs diff vs reference = {err:.3g}")
    assert err < 1e-6


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples/passthrough.vxm")
    ap.add_argument("--sample-rate", type=int, default=48000)
    ap.add_argument("--block", type=int, default=480)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--pitch-input", action="store_true", help="add the optional pitch_shift input")
    ap.add_argument("--name", default="Passthrough (test)")
    args = ap.parse_args()

    model = build_model(args.block, args.gain, args.pitch_input)
    model_bytes = model.SerializeToString()
    self_test(model_bytes, args.block, args.gain, args.pitch_input)

    meta = {
        "format": "voxmorph-vc",
        "version": 1,
        "name": args.name,
        "description": "Test model: output = gain * input delayed by one block (via a state tensor). "
        "No neural network; for testing the VoxMorph AI runtime.",
        "author": "VoxMorph",
        "license": "MIT OR Apache-2.0",
        "architecture": "dummy-delay",
        "sample_rate": args.sample_rate,
        "precision": "fp32",
        "block": args.block,
        "latency_samples": args.block,
        "pitch_input": bool(args.pitch_input),
        "states": [{"input": "state_in_0", "output": "state_out_0", "shape": [1, args.block]}],
        "created": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "training": {"steps": 0, "dataset_minutes": 0.0},
    }
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps(meta, indent=2))
        z.writestr("model.onnx", model_bytes)
        z.writestr("LICENSE", "This test model contains no trained weights. MIT OR Apache-2.0.\n")
    print(f"wrote {args.out} ({len(model_bytes)} bytes of ONNX)")


if __name__ == "__main__":
    main()
