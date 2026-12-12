"""Regenerate the tiny `.vxm` test models used by tests/ai.rs.

    pip install onnx
    python tests/data/make_vxm.py

* passthrough.vxm - 48 kHz, block 256, one state tensor:
      audio_out = audio * 1.0,  state_out_0 = state_in_0 + 1
* gain.vxm - 16 kHz, block 160, stateless, with pitch input:
      audio_out = audio * (0.5 + 0.1 * pitch_shift)
* rate24.vxm - 24 kHz, block 240, identity with an fp16 weight (precision "fp16")
* rate44.vxm - 44.1 kHz, block 441, identity with one state (non-integer resampling ratio)
"""

import json
import os
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))


def save(name, graph, meta):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="voxmorph-tests")
    model.ir_version = 8
    onnx.checker.check_model(model)
    with zipfile.ZipFile(os.path.join(HERE, name), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps(meta, indent=2))
        z.writestr("model.onnx", model.SerializeToString())
        z.writestr("LICENSE", "CC0-1.0 (test model)\n")


def meta(**kw):
    m = {
        "format": "voxmorph-vc",
        "version": 1,
        "author": "VoxMorph tests",
        "license": "CC0-1.0",
        "architecture": "test",
        "precision": "fp32",
        "latency_samples": 0,
        "pitch_input": False,
        "states": [],
        "created": "2026-12-12T00:00:00Z",
    }
    m.update(kw)
    return m


def passthrough():
    block, state = 256, [1, 4]
    g = helper.make_graph(
        [
            helper.make_node("Mul", ["audio", "one"], ["audio_out"]),
            helper.make_node("Add", ["state_in_0", "one"], ["state_out_0"]),
        ],
        "passthrough",
        [
            helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, block]),
            helper.make_tensor_value_info("state_in_0", TensorProto.FLOAT, state),
        ],
        [
            helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, block]),
            helper.make_tensor_value_info("state_out_0", TensorProto.FLOAT, state),
        ],
        [numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one")],
    )
    save(
        "passthrough.vxm",
        g,
        meta(
            name="Passthrough (test)",
            description="Identity network with one counter state. Used by the test suite.",
            sample_rate=48000,
            block=block,
            states=[{"input": "state_in_0", "output": "state_out_0", "shape": state}],
        ),
    )


def gain():
    block = 160
    g = helper.make_graph(
        [
            helper.make_node("Mul", ["pitch_shift", "tenth"], ["p"]),
            helper.make_node("Add", ["p", "half"], ["g"]),
            helper.make_node("Mul", ["audio", "g"], ["audio_out"]),
        ],
        "gain",
        [
            helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, block]),
            helper.make_tensor_value_info("pitch_shift", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, block])],
        [
            numpy_helper.from_array(np.array([0.1], dtype=np.float32), "tenth"),
            numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        ],
    )
    save(
        "gain.vxm",
        g,
        meta(
            name="Gain (test)",
            description="audio * (0.5 + 0.1 * pitch_shift). Used by the test suite.",
            sample_rate=16000,
            block=block,
            pitch_input=True,
        ),
    )


def identity(name, rate, block, precision, with_state):
    one = np.array([1.0], dtype=np.float16 if precision == "fp16" else np.float32)
    nodes, inputs, outputs, states = [], [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, block])], [], []
    if precision == "fp16":
        nodes.append(helper.make_node("Cast", ["one"], ["one32"], to=TensorProto.FLOAT))
        w = "one32"
    else:
        w = "one"
    nodes.append(helper.make_node("Mul", ["audio", w], ["audio_out"]))
    outputs.append(helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, block]))
    if with_state:
        shape = [1, 2, 3]
        nodes.append(helper.make_node("Add", ["state_in_0", w], ["state_out_0"]))
        inputs.append(helper.make_tensor_value_info("state_in_0", TensorProto.FLOAT, shape))
        outputs.append(helper.make_tensor_value_info("state_out_0", TensorProto.FLOAT, shape))
        states.append({"input": "state_in_0", "output": "state_out_0", "shape": shape})
    g = helper.make_graph(nodes, name, inputs, outputs, [numpy_helper.from_array(one, "one")])
    save(
        name + ".vxm",
        g,
        meta(
            name=f"Identity {rate} Hz (test)",
            description="Identity network at a non-48 kHz rate. Used by the test suite.",
            sample_rate=rate,
            precision=precision,
            block=block,
            states=states,
        ),
    )


if __name__ == "__main__":
    passthrough()
    gain()
    identity("rate24", 24000, 240, "fp16", False)
    identity("rate44", 44100, 441, "fp32", True)
