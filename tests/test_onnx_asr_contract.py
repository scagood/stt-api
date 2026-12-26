"""stt-api builds onnx-asr models from files in the HF cache without the folder
onnx_asr.load_model() wants (onnx_asr_driver._build_asr), which leans on onnx-asr
internals. These run against the installed onnx-asr and onnxruntime, so an
onnx-asr upgrade that moves them fails here. Skipped without them (CI's unit
job stubs both; its onnx-asr job installs them)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from parakeet_service import onnx_asr_driver
from parakeet_service.config import DRIVER_DEFAULT_FILES, MODEL_CONFIGS
from parakeet_service.driver import Clip, Result
from parakeet_service.model import DRIVERS
from parakeet_service.onnx_asr_driver import NemoTdt, Whisper

pytest.importorskip("onnx_asr.loader")
TimestampedResult = pytest.importorskip("onnx_asr.asr").TimestampedResult
pytest.importorskip("onnx")
_real_ort = pytest.importorskip("onnxruntime.capi.onnxruntime_inference_collection")


@pytest.fixture(autouse=True)
def _real_inference_session(monkeypatch):
    # conftest's autouse fixture stubs InferenceSession for the aligner guard.
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", _real_ort.InferenceSession)


VARIANTS = [
    pytest.param(config["driver"], variant["files"], id=f"{name}:{quant}")
    for name, config in MODEL_CONFIGS.items()
    for quant, variant in config["quantizations"].items()
]


@pytest.mark.parametrize("driver, files", VARIANTS)
def test_every_catalog_variant_fills_every_role_its_model_reads(driver, files):
    model_type = onnx_asr_driver._onnx_asr_model_type(DRIVERS[driver].onnx_asr_type)
    by_role = onnx_asr_driver._files_by_role(model_type, {name: name for name in files})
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


def _fake_files(tmp_path, names):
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


@pytest.mark.parametrize("driver", sorted(DRIVERS))
def test_builds_each_driver_from_files_outside_one_folder(tmp_path, driver):
    model = DRIVERS[driver](_fake_files(tmp_path, DRIVER_DEFAULT_FILES[driver]), ["CPUExecutionProvider"], None)
    # The sessions' names are what /health lists, and what PARAKEET_USE_GPU=true checks.
    decoder = "asr._decoder" if driver == "whisper" else "asr._decoder_joint"
    assert model.placement() == {name: ["CPUExecutionProvider"] for name in ("asr._encoder", decoder)}


def test_whisper_gives_text_without_times(tmp_path, monkeypatch):
    model = Whisper(_fake_files(tmp_path, DRIVER_DEFAULT_FILES["whisper"]), ["CPUExecutionProvider"], None)
    monkeypatch.setattr(model._adapter, "recognize", lambda clips: [f"{clip.size} samples" for clip in clips])
    clips = [Clip(np.zeros(n, np.float32)) for n in (2, 3)]
    assert model.transcribe(clips) == [Result("2 samples"), Result("3 samples")]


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


@pytest.mark.parametrize(
    "guarded, sizes, batches",
    [
        (True, [16000, 8000, 12000], [[16000], [8000], [12000]]),
        (True, [16000, 16000], [[16000, 16000]]),
        (False, [16000, 8000, 12000], [[16000, 8000, 12000]]),
    ],
    ids=["mixed", "equal", "mixed-with-a-mask"],
)
def test_clips_are_padded_together_only_when_the_encoder_can_tell(tmp_path, monkeypatch, guarded, sizes, batches):
    files = _fake_files(tmp_path, DRIVER_DEFAULT_FILES["nemo-conformer-tdt"])
    _encoder(files["encoder-model.onnx"], guarded)
    model = NemoTdt(files, ["CPUExecutionProvider"], None)
    heard = []

    def recognize(clips):
        heard.append([clip.size for clip in clips])
        return [TimestampedResult(str(clip.size), [0.08], [str(clip.size)], [-0.5]) for clip in clips]

    monkeypatch.setattr(model._timed, "recognize", recognize)
    results = model.transcribe([Clip(np.zeros(n, np.float32)) for n in sizes])
    assert results == [Result(str(n), [str(n)], [0.08], [-0.5]) for n in sizes]
    assert heard == batches
