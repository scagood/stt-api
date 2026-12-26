"""Running encoders on an AMD GPU, with MIGraphX faked: CI has neither."""
from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from parakeet_service import amd, fixed_length, providers, schemas
from parakeet_service import model as m

from .test_model_cache import _Session, _stub_loader


class _Program:
    """An encoder that masks its padding: 8 frames a step, each step the sum of
    its frames within the length."""

    def __init__(self, frames):
        self.frames = frames
        self.lengths = []

    def get_parameter_shapes(self):
        return {"audio_signal": types.SimpleNamespace(lens=lambda: [1, 2, self.frames])}

    def run(self, inputs):
        features, (length,) = inputs["audio_signal"], inputs["length"]
        assert features.shape == (1, 2, self.frames) and features.flags.c_contiguous
        self.lengths.append(int(length))
        steps = features.reshape(1, 2, self.frames // 8, 8).sum(axis=3)
        steps[:, :, (length + 7) // 8 :] = np.nan  # what lies past the clip is never read
        return [steps, np.array([(length + 7) // 8])]


@pytest.fixture
def migraphx(monkeypatch):
    fake = types.ModuleType("migraphx")
    fake.__spec__ = importlib.machinery.ModuleSpec("migraphx", None)
    fake.__version__ = "2.19"
    fake.argument = lambda array: array
    fake.load = lambda file: _Program(int(Path(file).read_text()))
    monkeypatch.setitem(sys.modules, "migraphx", fake)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    return fake


def _kfd(monkeypatch, tmp_path, *versions, device=True):
    package = types.SimpleNamespace(name="rocm_sdk_device_gfx1201")
    monkeypatch.setattr(amd.importlib.metadata, "distributions", lambda: [package, types.SimpleNamespace(name="numpy")])
    for number, version in enumerate(versions):
        node = tmp_path / "nodes" / str(number)
        node.mkdir(parents=True)
        (node / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\n")
    if device:
        (tmp_path / "kfd").touch()
    monkeypatch.setattr(amd, "_KFD_NODES", tmp_path / "nodes")
    monkeypatch.setattr(amd, "_KFD", tmp_path / "kfd")


def test_a_length_holds_that_much_audio_and_a_frame_more():
    assert fixed_length.frame_lengths([75.0, 5.0, 29.5, 30.0]) == [508, 3008, 7508]


def test_a_clip_is_padded_to_the_shortest_length_and_trimmed_back(migraphx):
    programs = {32: _Program(32), 16: _Program(16)}
    encoder = fixed_length.FixedLengthEncoder(programs)
    features = np.ones((1, 2, 17), np.float32)
    features[:, :, 15:] = 99  # past the clip's 15 frames: not speech
    encoded, lengths = encoder.run(["outputs", "encoded_lengths"], {"audio_signal": features, "length": [15]})
    assert (programs[16].lengths, programs[32].lengths) == ([15], [])
    assert lengths.tolist() == [2] and lengths.dtype == np.int64
    assert encoded.tolist() == [[[8.0, 7.0], [8.0, 7.0]]]


def test_a_batch_runs_one_clip_at_a_time(migraphx):
    programs = {16: _Program(16), 32: _Program(32)}
    encoder = fixed_length.FixedLengthEncoder(programs)
    features = np.ones((2, 2, 24), np.float32)
    encoded, lengths = encoder.run(["outputs", "encoded_lengths"], {"audio_signal": features, "length": [24, 8]})
    assert (programs[16].lengths, programs[32].lengths) == ([8], [24])
    assert lengths.tolist() == [3, 1]
    assert encoded[:, 0].tolist() == [[8.0, 8.0, 8.0], [8.0, 0.0, 0.0]]


def test_audio_past_the_longest_length_is_refused_not_cut(migraphx):
    encoder = fixed_length.FixedLengthEncoder({16: _Program(16)})
    with pytest.raises(ValueError, match="longer than the longest"):
        encoder.run(["outputs", "encoded_lengths"], {"audio_signal": np.ones((1, 2, 17), np.float32), "length": [17]})


def test_output_that_is_not_finite_is_an_error_not_text(migraphx):
    program = _Program(16)
    program.run = lambda inputs: [np.full((1, 2, 2), np.nan, np.float32), np.array([2])]
    encoder = fixed_length.FixedLengthEncoder({16: program})
    with pytest.raises(RuntimeError, match="aren't finite"):
        encoder.run(["outputs", "encoded_lengths"], {"audio_signal": np.ones((1, 2, 16), np.float32), "length": [16]})


def test_a_program_never_runs_twice_at_once(migraphx):
    program, running, most = _Program(16), [], []
    run = program.run

    def slowly(inputs):
        running.append(1)
        most.append(len(running))
        time.sleep(0.02)
        running.pop()
        return run(inputs)

    program.run = slowly
    encoder = fixed_length.FixedLengthEncoder({16: program})
    inputs = {"audio_signal": np.ones((1, 2, 16), np.float32), "length": [16]}
    threads = [threading.Thread(target=encoder.run, args=(["outputs", "encoded_lengths"], inputs)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == [1, 1, 1, 1]


def test_only_the_chosen_gpu_is_shown_to_rocm(migraphx, monkeypatch, tmp_path):
    _fake_compile(monkeypatch, tmp_path)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    seen = []
    load = migraphx.load
    migraphx.load = lambda file: seen.append(os.environ.get("HIP_VISIBLE_DEVICES")) or load(file)
    fixed_length.load("e.onnx", "repo@1/e.onnx", [1.0], "gfx1201", tmp_path / "compiled", device=1)
    assert seen == ["1"]


def test_the_encoder_is_compiled_for_one_clip_with_exact_maths(migraphx, monkeypatch):
    size = types.SimpleNamespace(type=types.SimpleNamespace(tensor_type=types.SimpleNamespace(
        shape=types.SimpleNamespace(dim=[None, types.SimpleNamespace(dim_value=128), None]))))
    graph = types.SimpleNamespace(
        output=[types.SimpleNamespace(name=name) for name in ("outputs", "encoded_lengths")],
        input=[types.SimpleNamespace(name="audio_signal", **vars(size))],
    )
    onnx = types.ModuleType("onnx")
    onnx.load = lambda file, load_external_data: types.SimpleNamespace(graph=graph)
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    calls = []
    program = types.SimpleNamespace(compile=lambda target, **options: calls.append((target, options)))
    migraphx.parse_onnx = lambda file, map_input_dims: calls.append(map_input_dims) or program
    migraphx.get_target = lambda name: name
    migraphx.save = lambda made, file: calls.append(file)
    fixed_length._compile("e.onnx", "out.mxr", 508, "gpu")
    assert calls == [
        {"audio_signal": [1, 128, 508], "length": [1]},
        ("gpu", {"offload_copy": True, "fast_math": False}),
        "out.mxr",
    ]


def _fake_compile(monkeypatch, tmp_path, returncode=0):
    """Stand in for the compiling process; returns the lengths it was asked for."""
    asked = []

    def run(command, **_kwargs):
        assert command[1:3] == ["-P", fixed_length.__file__]
        _onnx, made, frames, _target = command[3:]
        asked.append(int(frames))
        Path(made).write_text(frames)
        return subprocess.CompletedProcess(command, returncode, stderr="no GPU memory left")

    monkeypatch.setattr(fixed_length.subprocess, "run", run)
    # Real lengths aren't whole numbers of the fake's 8 frames.
    monkeypatch.setattr(fixed_length, "_SPARE_FRAMES", 4)
    return asked


def test_a_length_is_compiled_once_per_file_gpu_and_migraphx(migraphx, monkeypatch, tmp_path):
    asked = _fake_compile(monkeypatch, tmp_path)
    encoder = fixed_length.load("e.onnx", "repo@1/e.onnx", [1.0, 3.0], "gfx1201", tmp_path / "compiled")
    assert asked == [104, 304]
    assert all(program.lengths for program in encoder._programs.values())  # each was tried
    fixed_length.load("e.onnx", "repo@1/e.onnx", [1.0, 3.0], "gfx1201", tmp_path / "compiled")
    assert len(asked) == 2
    fixed_length.load("e.onnx", "repo@2/e.onnx", [1.0, 3.0], "gfx1201", tmp_path / "compiled")
    assert len(asked) == 4
    fixed_length.load("e.onnx", "repo@1/e.onnx", [1.0, 3.0], "gfx1100", tmp_path / "compiled")
    assert len(asked) == 6
    migraphx.__version__ = "2.20"
    fixed_length.load("e.onnx", "repo@1/e.onnx", [1.0, 3.0], "gfx1201", tmp_path / "compiled")
    assert len(asked) == 8


def test_a_failed_compile_says_why_and_leaves_nothing(migraphx, monkeypatch, tmp_path):
    _fake_compile(monkeypatch, tmp_path, returncode=1)
    with pytest.raises(RuntimeError, match="no GPU memory left"):
        fixed_length.load("e.onnx", "repo@1/e.onnx", [2.0], "gfx1201", tmp_path / "compiled")
    assert [path for path in (tmp_path / "compiled").rglob("*") if path.is_file()] == []


def test_the_kernel_names_the_gpus(monkeypatch, tmp_path):
    _kfd(monkeypatch, tmp_path, 0, 120001, 100306, 90010)
    (tmp_path / "nodes" / "4").mkdir()
    (tmp_path / "nodes" / "4" / "properties").write_text("")  # one this container wasn't given
    assert amd.gpus() == ["gfx1201", "gfx1036", "gfx90a"]


@pytest.mark.parametrize(
    ("versions", "device", "index", "problem"),
    [
        ((0,), True, 0, "lists no AMD GPU"),
        ((0, 120001), True, 1, "GPU 1 was asked for"),
        ((0, 120001), False, 0, "--device /dev/kfd"),
        ((0, 100306, 120001), True, 0, "GPU 0 is gfx1036, but this install is built for"),
    ],
)
def test_a_missing_gpu_stops_true_and_not_auto(migraphx, monkeypatch, tmp_path, versions, device, index, problem):
    _kfd(monkeypatch, tmp_path, *versions, device=device)
    monkeypatch.setattr(providers, "GPU_DEVICE_ID", index)
    monkeypatch.setattr(providers, "USE_GPU", "auto")
    assert providers.amd_gpu() is None
    assert providers.resolve_providers() == ["CPUExecutionProvider"]
    monkeypatch.setattr(providers, "USE_GPU", "true")
    with pytest.raises(RuntimeError, match=problem):
        providers.resolve_providers()


def test_the_gpu_is_used_when_all_of_it_is_there(migraphx, monkeypatch, tmp_path):
    _kfd(monkeypatch, tmp_path, 0, 120001)
    monkeypatch.setattr(providers, "USE_GPU", "true")
    assert providers.amd_gpu() == "gfx1201"
    assert providers.resolve_providers() == ["CPUExecutionProvider"]  # ONNX Runtime's part
    monkeypatch.setattr(providers, "USE_GPU", "false")
    assert providers.amd_gpu() is None


def _amd_host(monkeypatch, tmp_path, *, use_gpu="true", calls=None):
    """The model loader on an AMD install. fixed_length.load() is faked, and
    returns what it was called with in `calls`."""
    validate = m._validate_gpu_binding
    _stub_loader(monkeypatch, tmp_path, cache_size=0)
    monkeypatch.setattr(m, "_validate_gpu_binding", validate)
    for module in (m, providers):
        monkeypatch.setattr(module, "USE_GPU", use_gpu)
    monkeypatch.setattr(m, "_stand_in_model", lambda: b"stand-in")
    built = {}

    def build(_type, files, _providers, _options):
        built.update(files)
        asr = types.SimpleNamespace(_encoder=_Session("CPUExecutionProvider"), _decoder_joint=_Session("CPUExecutionProvider"))
        return types.SimpleNamespace(asr=asr)

    def load(onnx_file, identity, seconds, gpu, cache, device):
        calls.append((Path(onnx_file).read_text(), identity, seconds, gpu, str(cache), device))
        return fixed_length.FixedLengthEncoder({})

    monkeypatch.setattr(m, "_build_asr", build)
    monkeypatch.setattr(fixed_length, "load", load)
    sys.modules["huggingface_hub"].constants = types.SimpleNamespace(HF_HUB_CACHE="/hub")
    return built


def test_the_encoder_goes_on_the_gpu_from_the_amd_files(migraphx, monkeypatch, tmp_path):
    calls = []
    built = _amd_host(monkeypatch, tmp_path, calls=calls)
    _kfd(monkeypatch, tmp_path, 0, 120001)
    m.load_model("parakeet-v3:fp32", with_timestamps=False)
    repo, revision = "istupakov/parakeet-tdt-0.6b-v3-onnx", "14bad591109f9512ad41f964d38c55b3c5d4a67e"
    file = f"{repo}@{revision}/encoder-model.onnx"
    assert calls == [(f"{repo}@14bad59/encoder-model.onnx", file, [5.0, 15.0, 30.0, 60.0, 75.0], "gfx1201", "/hub/migraphx", 0)]
    # The rest comes from the same export, and ONNX Runtime never reads the encoder.
    assert built.pop("encoder-model.onnx") == b"stand-in"
    assert {name: path.read_text() for name, path in built.items()} == {
        name: f"{repo}@14bad59/{name}" for name in ("decoder_joint-model.onnx", "vocab.txt", "config.json")
    }
    status = m.runtime_status()["parakeet-v3:fp32"]
    assert (status["backend"], status["fallback_reason"]) == ("rocm", None)
    assert status["sessions"]["asr._encoder"] == ["MIGraphX"]
    schemas.Runtime.model_validate(status)


def test_a_precision_without_amd_files_runs_on_the_cpu_and_says_so(migraphx, monkeypatch, tmp_path):
    calls = []
    _amd_host(monkeypatch, tmp_path, calls=calls)
    _kfd(monkeypatch, tmp_path, 0, 120001)
    m.load_model("parakeet-v3:int8", with_timestamps=False)
    status = m.runtime_status()["parakeet-v3:int8"]
    assert calls == [] and status["backend"] == "cpu"
    assert "no `amd` files" in status["fallback_reason"]


def test_auto_without_a_gpu_uses_the_usual_files_and_says_why(migraphx, monkeypatch, tmp_path):
    calls = []
    built = _amd_host(monkeypatch, tmp_path, use_gpu="auto", calls=calls)
    _kfd(monkeypatch, tmp_path, 0)
    m.load_model("whisper-tiny:fp32", with_timestamps=False)
    assert calls == [] and "encoder_model.onnx" in built
    assert "lists no AMD GPU" in m.runtime_status()["whisper-tiny:fp32"]["fallback_reason"]


def test_the_card_is_picked_over_a_built_in_gpu(monkeypatch, tmp_path):
    _kfd(monkeypatch, tmp_path, 0, 100306, 120001)
    assert amd.default() == 1 and amd.problem(1) is None


@pytest.fixture
def check():
    """scripts/amd_check.py, the script that judges a new card."""
    file = Path(__file__).parent.parent / "scripts" / "amd_check.py"
    spec = importlib.util.spec_from_file_location("amd_check", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("heard", "wrong"),
    [
        ("One side, and up the other", ""),  # only the capital and comma differ
        ("one side and up other", "1 of 6 words differ"),
        ("one side and up the udder", "1 of 6 words differ"),
        ("one side and up the the other", "1 of 6 words differ"),
        ("<unk><unk><unk><unk><unk><unk><unk>", "7 of 6 words differ"),
        ("", "6 of 6 words differ"),
    ],
)
def test_the_card_check_counts_every_word_that_differs(check, heard, wrong):
    def said(text):
        return types.SimpleNamespace(text=text, exact=text, encoded=np.ones((2, 3)))

    clips = [np.zeros(check.RATE)]
    assert check.compare(clips, [said("one side and up the other")], [said(heard)], [5.0]) == wrong


def test_the_card_check_needs_words_to_compare(check):
    silent = types.SimpleNamespace(text="", exact="", encoded=np.ones((2, 3)))
    with pytest.raises(RuntimeError, match="nothing to compare"):
        check.compare([np.zeros(check.RATE)], [silent], [silent], [5.0])


def test_the_card_check_cuts_its_clips_in_pauses(check):
    # Half a second of sound, then as much silence, over and over.
    second = np.concatenate([np.ones(check.RATE // 2), np.zeros(check.RATE // 2)]).astype(np.float32)
    audio = np.tile(second, 100)
    clips = check.make_clips(audio, 20, [5.0, 15.0])
    longer = [clip for clip in clips if clip.size > 3 * check.RATE]
    assert len(longer) >= 10 and all(clip.size <= 15 * check.RATE for clip in clips)
    assert not any(clip[0] or clip[-1] for clip in longer)


def test_the_card_check_stops_when_the_gpu_cant_be_used(check, migraphx, monkeypatch, tmp_path):
    _kfd(monkeypatch, tmp_path, 0)
    monkeypatch.setattr(check.subprocess, "run", lambda *_args, **_kwargs: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(check, "read_audio", lambda source: pytest.fail("went on without a GPU"))
    check.checks(argparse.Namespace(device=None, target="gpu"))
    assert check.failures() == 1 and check.report[-1].startswith("\nStopped here")


def test_the_card_check_says_what_it_could_not_read(check, tmp_path):
    checked = argparse.Namespace(device=0, target="ref", audio=str(tmp_path / "missing.mp3"))
    check.checks(checked)
    assert check.failures() == 1 and "missing.mp3" in check.report[-1]
