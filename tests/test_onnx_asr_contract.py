"""stt-api builds onnx-asr models from files in the HF cache without the folder
onnx_asr.load_model() wants (model._build_asr), which leans on onnx-asr
internals. These run against the installed onnx-asr and onnxruntime, so an
onnx-asr upgrade that moves them fails here. Skipped without them (CI's unit
job stubs both; its onnx-asr job installs them)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from parakeet_service import model as m
from parakeet_service import providers
from parakeet_service.config import MODEL_CONFIGS

pytest.importorskip("onnx_asr.loader")
pytest.importorskip("onnx")
_real_ort = pytest.importorskip("onnxruntime.capi.onnxruntime_inference_collection")


@pytest.fixture(autouse=True)
def _real_inference_session(monkeypatch):
    # conftest's autouse fixture stubs InferenceSession for the aligner guard.
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", _real_ort.InferenceSession)


VARIANTS = [
    pytest.param(config["onnx_asr_type"], variant["files"], id=f"{name}:{quant}")
    for name, config in MODEL_CONFIGS.items()
    for quant, variant in config["quantizations"].items()
]


@pytest.mark.parametrize("onnx_asr_type, files", VARIANTS)
def test_every_catalog_variant_fills_every_role_its_model_reads(onnx_asr_type, files):
    model_type = m._onnx_asr_model_type(onnx_asr_type)
    by_role = m._files_by_role(model_type, {name: name for name in files})
    assert set(by_role) >= set(model_type._get_model_files(None))


def _graph(path, inputs, outputs):
    """A model with the given input and output names, each a float tensor of
    unknown shape: enough for onnx-asr to open a session on."""
    import onnx
    from onnx import TensorProto, helper

    nodes = [helper.make_node("Identity", [inputs[0]], [out]) for out in outputs]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(i, TensorProto.FLOAT, None) for i in inputs],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs],
    )
    onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)


def _fake_files(tmp_path, onnx_asr_type, names):
    files = {}
    for name in names:
        path = tmp_path / name
        if name.endswith(".onnx"):
            _graph(path, ["x"], ["y"])
        elif name == "vocab.txt":
            path.write_text("<blk> 0\n▁a 1\n")
        elif name == "vocab.json":
            path.write_text(json.dumps({"a": 0}))
        elif name == "added_tokens.json":
            special = ("<|endoftext|>", "<|startoftranscript|>", "<|transcribe|>", "<|notimestamps|>")
            path.write_text(json.dumps({token: i + 1 for i, token in enumerate(special)}))
        elif name.endswith(".json"):
            path.write_text("{}")
        else:
            continue  # external data: not handed to onnx-asr
        files[name] = path
    return files


@pytest.mark.parametrize("onnx_asr_type", sorted({c["onnx_asr_type"] for c in MODEL_CONFIGS.values()}))
def test_builds_each_model_type_from_files_outside_one_folder(tmp_path, onnx_asr_type):
    names = next(
        v["files"] for c in MODEL_CONFIGS.values() if c["onnx_asr_type"] == onnx_asr_type
        for v in c["quantizations"].values()
    )
    files = _fake_files(tmp_path, onnx_asr_type, names)
    asr = m._build_asr(onnx_asr_type, files, ["CPUExecutionProvider"], None)
    assert hasattr(asr, "recognize") and hasattr(asr, "with_timestamps")


def _encoder(path, guarded):
    """An encoder that averages the features into one channel, frame for frame.
    `guarded` adds what Olicorne's parakeet-v3 export starts with: NaN on every
    output when the lengths in the batch differ."""
    from onnx import TensorProto, helper, numpy_helper, save_model

    def constant(name, value):
        return numpy_helper.from_array(np.array(value), name)

    nodes = [
        helper.make_node("ReduceMean", ["audio_signal"], ["mean"], axes=[1], keepdims=1),
        helper.make_node("ReduceMin", ["length"], ["shortest"], keepdims=0),
        helper.make_node("ReduceMax", ["length"], ["longest"], keepdims=0),
        helper.make_node("Less", ["shortest", "longest"], ["mixed"]),
        helper.make_node("Where", ["mixed", "bad", "zero"], ["guard"]),
        helper.make_node("Add", ["mean", "guard"], ["outputs"]),
        helper.make_node("Identity", ["length"], ["encoded_lengths"]),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [
            helper.make_tensor_value_info("audio_signal", TensorProto.FLOAT, [None, None, None]),
            helper.make_tensor_value_info("length", TensorProto.INT64, [None]),
        ],
        [
            helper.make_tensor_value_info("outputs", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("encoded_lengths", TensorProto.INT64, None),
        ],
        [constant("bad", np.float32(np.nan if guarded else 0.0)), constant("zero", np.float32(0.0))],
    )
    save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)


@pytest.mark.parametrize("guarded", [True, False])
def test_a_loaded_encoder_says_whether_it_can_mix_lengths(tmp_path, monkeypatch, guarded):
    files = _fake_files(tmp_path, "nemo-conformer-tdt", MODEL_CONFIGS["parakeet-v3"]["quantizations"]["fp16"]["files"])
    _encoder(files["encoder-model.onnx"], guarded)
    monkeypatch.setattr(m, "BATCHED", True)
    for module in (m, providers):
        monkeypatch.setattr(module, "USE_GPU", "false")
    monkeypatch.setattr(m, "_model_files", lambda _variant: (files, None))
    model, _runtime = m._load("parakeet-v3:fp16", True)
    assert model.mixes_lengths is not guarded


def test_a_parakeet_result_has_the_short_word_onnx_asr_passes_over(tmp_path):
    # tdt.decode() in place of onnx-asr's loop (#121), through its own API: a
    # joint that jumps 3 frames past one where " in" is certain.
    from types import SimpleNamespace

    files = _fake_files(tmp_path, "nemo-conformer-tdt", MODEL_CONFIGS["parakeet-v3"]["quantizations"]["int8"]["files"])
    files["vocab.txt"].write_text("\u2581down 0\n\u2581in 1\n\u2581the 2\n<blk> 3\n")
    adapter = m._build_asr("nemo-conformer-tdt", files, ["CPUExecutionProvider"], None).with_timestamps()
    down, in_, the, blank = range(4)
    script = {(blank, 0): (down, 3), (down, 2): (in_, 2), (down, 3): (the, 2), (in_, 4): (the, 2)}

    def run(outputs, inputs):
        assert outputs == ["outputs", "output_states_1", "output_states_2"]
        [[previous]] = inputs["targets"]
        frames = inputs["encoder_outputs"][0, 0].astype(int)
        scores = np.zeros((1, len(frames), 1, 4 + 5), dtype=np.float32)
        for row, frame in enumerate(frames):
            token, step = script.get((previous, int(frame)), (blank, 1))
            scores[0, row, 0, token] = scores[0, row, 0, 4 + step] = 9
        return scores, inputs["input_states_1"], inputs["input_states_2"]

    adapter.asr._decoder_joint = SimpleNamespace(
        run=run,
        get_inputs=lambda: [SimpleNamespace(name=f"input_states_{i}", shape=[2, "batch", 8]) for i in (1, 2)],
    )
    # Frames numbered in their only feature, the last two of the first clip past
    # its length.
    encoded = np.arange(8, dtype=np.float32)[None, :, None]
    adapter.asr._encode = lambda features, lengths, **_: (np.repeat(encoded, 2, 0), np.array([6, 8]))
    adapter.asr._preprocessor = lambda audio, lengths: (audio, lengths)

    for result in adapter.recognize([np.zeros(16000, dtype=np.float32)] * 2):
        assert result.tokens == [" down", " in", " the"]
        assert result.timestamps == pytest.approx([0, 0.16, 0.32])
        assert len(result.logprobs) == 3 and max(result.logprobs) <= 0
