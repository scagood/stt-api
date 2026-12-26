"""Does speech to text work on this AMD GPU? Run it in the AMD image:

    docker run --rm --device /dev/kfd --device /dev/dri \\
        --group-add "$(stat -c %g /dev/kfd)" -v parakeet-models:/app/models \\
        parakeet-tdt:amd python scripts/amd_check.py

Prints one report, PASS or FAIL per question in docs/design/amd-gpu.md, and
keeps it in the model cache as amd-check.md. The first run downloads about
4 GB of models and one LibriVox chapter, and compiles the encoder for each
length. `--audio FILE` checks a recording of your own instead.

It doesn't use the speech to text service, only amd.py and fixed_length.py,
which import nothing of it either. onnx-asr computes the features and decodes.

`--self-test` needs no GPU and downloads nothing: it puts a toy encoder through
MIGraphX's slow CPU target, to show the image is whole.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

# Each file beside its external data, where ONNX Runtime looks for it.
os.environ.setdefault("HF_HUB_DISABLE_SHARED_BLOBS", "1")
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from parakeet_service import amd, fixed_length

# Alice's Adventures in Wonderland, chapter 1: a public domain recording.
AUDIO_URL = "https://archive.org/download/alice_in_wonderland_librivox/wonderland_ch_01.mp3"
RATE = 16_000
# Parakeet v3, in an export that keeps its padding mask.
REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
REVISION = "14bad591109f9512ad41f964d38c55b3c5d4a67e"
ENCODERS = {"fp32": "encoder-model.onnx", "fp16": "encoder-model.fp16.onnx"}
LENGTHS = [5.0, 15.0, 30.0, 60.0, 75.0]
# VRAM may settle, but not climb by more than this once every length has run.
GROWTH_MB = 200

report: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)
    report.append(line)


@contextlib.contextmanager
def question(title: str, judged: bool = True):
    """One part of the report. A part that breaks fails alone, or if it isn't
    `judged`, only says so."""
    say(f"\n## {title}\n")
    try:
        yield
    except Exception as exc:
        traceback.print_exc()
        problem = f"{type(exc).__name__}: {exc}"
        if judged:
            verdict(False, problem)
        else:
            say(f"Not measured: {problem}")


def verdict(passed: bool, text: str) -> None:
    say(f"**{'PASS' if passed else 'FAIL'}**: {text}")


def words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def lost(before: str, after: str) -> list[str]:
    """The words of `before` that `after` has nothing in place of."""
    a, b = words(before), words(after)
    changes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [word for _op, i, j, k, n in changes for word in a[i + (n - k) : j]]


def vram_mb() -> float:
    """Memory in use on the busiest AMD card: ours, on a host with one real card."""
    used = Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
    return max((int(path.read_text()) for path in used), default=0) / 2**20


def fetch(name: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, name, revision=REVISION)


def cache() -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE)


def check_gpu(device: int) -> None:
    import migraphx

    say(f"- MIGraphX {migraphx.__version__}, kernel {os.uname().release}")
    say(f"- AMD GPUs the kernel lists: {amd.gpus()}, using number {device}")
    listed = subprocess.run(["rocminfo"], capture_output=True, text=True).stdout
    names = [line.split(":", 1)[1].strip() for line in listed.splitlines() if re.match(r"\s+(Marketing )?Name:", line)]
    say(f"- Devices ROCm lists: {names}")
    problem = amd.problem(device)
    verdict(problem is None, problem or "the GPU can be used")


def load_encoder(precision: str, lengths: list[float], device: int, target: str) -> fixed_length.FixedLengthEncoder:
    """The encoder on the GPU, saying how long each part took."""
    if precision == "fp32":
        fetch("encoder-model.onnx.data")
    file = fetch(ENCODERS[precision])
    gpu = target if target == "ref" else amd.gpus()[device]
    compile_apart = fixed_length._compile_apart

    def timed(onnx_file, made, frames, target):
        started = time.monotonic()
        compile_apart(onnx_file, made, frames, target)
        say(f"- compiled {frames // 100} s in {time.monotonic() - started:.1f} s")

    fixed_length._compile_apart = timed
    before, started = vram_mb(), time.monotonic()
    try:
        encoder = fixed_length.load(
            # Named as the service names it, so that it finds these.
            file, f"{REPO}@{REVISION}/{ENCODERS[precision]}", lengths, gpu, cache() / "migraphx",
            device=device, target=target,
        )
    finally:
        fixed_length._compile_apart = compile_apart
    say(f"- {precision} ready in {time.monotonic() - started:.1f} s, using {vram_mb() - before:.0f} MB of GPU memory")
    return encoder


def load_on_cpu():
    """The fp32 model on the CPU, given each clip as it is, not padded."""
    import onnx_asr
    import onnxruntime

    for name in ("encoder-model.onnx.data", "decoder_joint-model.onnx", "vocab.txt", "config.json"):
        fetch(name)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    folder = Path(fetch(ENCODERS["fp32"])).parent
    return onnx_asr.load_model(
        "nemo-conformer-tdt", folder, providers=["CPUExecutionProvider"], sess_options=options
    ).with_timestamps()


def with_encoder(model, encoder):
    """`model`, with `encoder` in place of its own."""
    changed = copy.copy(model)
    changed.asr = copy.copy(model.asr)
    changed.asr._encoder = encoder
    return changed


def make_clips(audio: np.ndarray, count: int, lengths: list[float]) -> list[np.ndarray]:
    """`count` clips from 0.5 s to the longest, spread over every compiled length,
    each from a random place."""
    random = np.random.default_rng(0)
    edges = [0.5, *lengths]
    clips = []
    for index in range(count):
        at = index % (len(edges) - 1)
        size = min(int(random.uniform(edges[at], edges[at + 1]) * RATE), audio.size)
        start = int(random.integers(0, audio.size - size + 1))
        clips.append(audio[start : start + size])
    return clips


def compare(clips, before, after) -> list[str]:
    """Say how `after` differs from `before`; return the words it lost."""
    same = exact = 0
    gone: list[str] = []
    for clip, a, b in zip(clips, before, after, strict=True):
        same += words(a.text) == words(b.text)
        exact += (list(a.tokens), list(a.timestamps)) == (list(b.tokens), list(b.timestamps))
        if words(a.text) != words(b.text):
            gone += lost(a.text, b.text)
            say(f"- {clip.size / RATE:.1f} s: CPU {a.text!r}\n  GPU {b.text!r}")
    total = sum(len(words(a.text)) for a in before)
    say(f"- {len(clips)} clips, {total} words: {same} with the same words, {exact} with the same tokens and times too")
    return gone


def median_ms(run, times: int = 5) -> float:
    run()
    taken = []
    for _ in range(times):
        started = time.monotonic()
        run()
        taken.append((time.monotonic() - started) * 1000)
    return float(np.median(taken))


def check_speed(gpu, cpu, audio: np.ndarray, lengths: list[float]) -> None:
    say("| Audio | Encoder, GPU | Encoder, CPU | All of it, GPU | All of it, CPU |")
    say("|---|---|---|---|---|")
    for seconds in lengths:
        clip = audio[: int(seconds * RATE)]
        features = np.zeros((1, 128, int(seconds * 100)), np.float32)
        inputs = {"audio_signal": features, "length": np.array([features.shape[2]])}
        row = [median_ms(lambda e=m.asr._encoder: e.run(["outputs", "encoded_lengths"], inputs)) for m in (gpu, cpu)]
        row += [median_ms(lambda m=m: m.recognize(clip)) for m in (gpu, cpu)]
        say(f"| {seconds:g} s | " + " | ".join(f"{ms:.0f} ms ({seconds * 1000 / ms:.0f}x)" for ms in row) + " |")
    say("\n(n x) is seconds of audio per second.")


def check_memory(gpu, clips, rounds: int) -> None:
    levels = []
    for index in range(rounds):
        gpu.recognize(clips[index % len(clips)])
        if (index + 1) % max(1, rounds // 6) == 0:
            levels.append(vram_mb())
    say(f"- GPU memory over {rounds} clips: " + ", ".join(f"{level:.0f}" for level in levels) + " MB")
    if not levels[0]:
        raise RuntimeError("the kernel doesn't say how much GPU memory is in use")
    growth = levels[-1] - levels[0]
    verdict(growth < GROWTH_MB, f"it grew by {growth:.0f} MB after the first {rounds // 6} clips")


def check_decoder(cpu, target: str) -> None:
    """One decoder step on the GPU against the CPU: is it worth moving?"""
    import migraphx

    file = fetch("decoder_joint-model.onnx")
    inputs = {
        "encoder_outputs": np.zeros((1, 1024, 1), np.float32),
        "targets": np.zeros((1, 1), np.int32),
        "target_length": np.ones(1, np.int32),
        "input_states_1": np.zeros((2, 1, 640), np.float32),
        "input_states_2": np.zeros((2, 1, 640), np.float32),
    }
    program = migraphx.parse_onnx(file, map_input_dims={name: list(value.shape) for name, value in inputs.items()})
    program.compile(migraphx.get_target(target), **fixed_length._COMPILE_OPTIONS)
    given = {name: migraphx.argument(value) for name, value in inputs.items()}
    on_gpu = median_ms(lambda: np.array(program.run(given)[0]), 200)
    on_cpu = median_ms(lambda: cpu.asr._decoder_joint.run(["outputs"], inputs), 200)
    say(f"- one step: {on_gpu:.2f} ms on the GPU, {on_cpu:.2f} ms on the CPU")


def read_audio(source: str) -> np.ndarray:
    """A file or address, as mono samples at 16 kHz."""
    if source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=60) as response:
            data = response.read()
    else:
        data = Path(source).read_bytes()
    command = ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    return np.frombuffer(subprocess.run(command, input=data, capture_output=True, check=True).stdout, np.float32)


def self_test() -> None:
    """A toy encoder that masks its padding, through the same code as a real one."""
    from onnx import TensorProto, helper, save

    def constant(name, *value):
        return helper.make_tensor(name, TensorProto.INT64, [1], value)

    value = helper.make_tensor_value_info
    graph = helper.make_graph(
        [
            helper.make_node("MaxPool", ["audio_signal"], ["outputs"], kernel_shape=[1], strides=[8]),
            helper.make_node("Sub", ["length", "one"], ["last"]),
            helper.make_node("Div", ["last", "eight"], ["steps"]),
            helper.make_node("Add", ["steps", "one"], ["encoded_lengths"]),
        ],
        "toy",
        [value("audio_signal", TensorProto.FLOAT, ["batch", 4, "frames"]), value("length", TensorProto.INT64, ["batch"])],
        [value("outputs", TensorProto.FLOAT, None), value("encoded_lengths", TensorProto.INT64, ["batch"])],
        [constant("one", 1), constant("eight", 8)],
    )
    with tempfile.TemporaryDirectory() as folder:
        file = str(Path(folder) / "toy.onnx")
        save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), file)
        encoder = fixed_length.load(file, "toy", [2.0], "none", folder, target="ref")
        features = np.random.default_rng(0).random((2, 4, 150), dtype=np.float32)
        encoded, lengths = encoder.run(["outputs", "encoded_lengths"], {"audio_signal": features, "length": [150, 9]})
    assert lengths.tolist() == [19, 2]
    assert np.array_equal(encoded[0], features[0, :, ::8])
    assert np.array_equal(encoded[1, :, :2], features[1, :, [0, 8]].T) and not encoded[1, :, 2:].any()
    import migraphx

    print(f"PASS: MIGraphX {migraphx.__version__} compiles, saves, loads and runs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="check the image, without a GPU")
    parser.add_argument("--audio", default=AUDIO_URL, help="a recording to check with")
    parser.add_argument("--device", type=int, default=0, help="which AMD GPU, by number")
    parser.add_argument("--clips", type=int, default=60, help="clips to compare with the CPU")
    parser.add_argument("--rounds", type=int, default=300, help="clips to run while watching memory")
    parser.add_argument("--lengths", type=lambda text: sorted(map(float, text.split(","))), default=LENGTHS,
                        help="the lengths to compile, in seconds")
    parser.add_argument("--target", default="gpu", help=argparse.SUPPRESS)  # "ref" tries this script without a GPU
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    say("# AMD GPU check")
    with question("Can the GPU be used?"):
        check_gpu(args.device)
    audio = read_audio(args.audio)
    clips = make_clips(audio, args.clips, args.lengths)
    cpu = load_on_cpu()
    expected = [cpu.recognize(clip) for clip in clips]
    encoder = None
    with question("Compile time (fp32)"):
        encoder = load_encoder("fp32", args.lengths, args.device, args.target)
        say("A second run of this script shows the time to load them from disk.")
    if encoder is not None:
        gpu = with_encoder(cpu, encoder)
        with question("Does it lose speech? (fp32 on the GPU, against the CPU)"):
            gone = compare(clips, expected, [gpu.recognize(clip) for clip in clips])
            verdict(not gone, f"words lost: {gone or 'none'}")
        with question("Does memory stay level?"):
            check_memory(gpu, clips, args.rounds)
        with question("Speed (fp32)", judged=False):
            check_speed(gpu, cpu, audio, args.lengths)
        with question("Would the decoder gain from the GPU?", judged=False):
            check_decoder(cpu, args.target)
        # Room for fp16 on the GPU.
        del gpu, encoder
    with question("Is fp16 accurate enough? (fp16 on the GPU, against fp32 on the CPU)"):
        half = with_encoder(cpu, load_encoder("fp16", args.lengths, args.device, args.target))
        gone = compare(clips, expected, [half.recognize(clip) for clip in clips])
        verdict(not gone, f"words lost: {gone or 'none'}")
        check_speed(half, cpu, audio, args.lengths)

    failed = sum(line.startswith("**FAIL**") for line in report)
    say(f"\n{'All passed' if not failed else f'{failed} failed'}.")
    kept = cache() / "amd-check.md"
    kept.write_text("\n".join(report) + "\n")
    print(f"\nKept in {kept}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
