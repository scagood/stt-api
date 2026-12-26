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
import types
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


def failures() -> int:
    return sum(line.startswith("**FAIL**") for line in report)


def words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def changes(before: str, after: str) -> list[tuple[list[str], list[str]]]:
    """Where the words differ: what was there, and what is there instead."""
    a, b = words(before), words(after)
    found = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [(a[i:j], b[k:n]) for op, i, j, k, n in found if op != "equal"]


def vram_mb() -> float:
    """Memory in use on the busiest AMD card: ours, on a host with one real card."""
    used = Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
    return max((int(path.read_text()) for path in used), default=0) / 2**20


def process_mb() -> float:
    status = Path("/proc/self/status").read_text()
    return int(re.search(r"VmRSS:\s+(\d+)", status)[1]) / 2**10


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


def cpu_options():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    return options


def load_on_cpu():
    """The fp32 model on the CPU, given each clip as it is, not padded."""
    import onnx_asr

    for name in ("encoder-model.onnx.data", "decoder_joint-model.onnx", "vocab.txt", "config.json"):
        fetch(name)
    folder = Path(fetch(ENCODERS["fp32"])).parent
    return onnx_asr.load_model(
        "nemo-conformer-tdt", folder, providers=["CPUExecutionProvider"], sess_options=cpu_options()
    ).with_timestamps()


def fp16_on_cpu():
    import onnxruntime

    return onnxruntime.InferenceSession(fetch(ENCODERS["fp16"]), cpu_options(), providers=["CPUExecutionProvider"])


def with_encoder(model, encoder):
    """`model`, with `encoder` in place of its own."""
    changed = copy.copy(model)
    changed.asr = copy.copy(model.asr)
    changed.asr._encoder = encoder
    return changed


def quietest(audio: np.ndarray, low: int, high: int) -> int:
    """The middle of the quietest 0.1 s between two samples."""
    width = RATE // 10
    total = np.cumsum(np.square(audio[low:high], dtype=np.float64))
    if total.size <= width:
        return low
    return low + int(np.argmin(total[width:] - total[:-width])) + width // 2


def make_clips(audio: np.ndarray, count: int, lengths: list[float]) -> list[np.ndarray]:
    """`count` clips from 0.5 s to the longest, spread over every compiled length,
    each from a random place. They start and end in a pause where there is one: on
    half a word the model guesses, and any two correct runs may guess differently."""
    random = np.random.default_rng(0)
    edges = [0.5, *lengths]
    reach = 2 * RATE
    clips = []
    for index in range(count):
        at = index % (len(edges) - 1)
        size = min(int(random.uniform(edges[at], edges[at + 1]) * RATE), audio.size)
        start = int(random.integers(0, audio.size - size + 1))
        start = quietest(audio, start, min(start + reach, audio.size - size))
        end = quietest(audio, start + max(size // 2, size - reach), start + size)
        clips.append(audio[start:end])
    return clips


class Heard:
    """What `model` makes of `clip`: its words, and the encoder output behind them."""

    def __init__(self, model, clip: np.ndarray):
        def run(*args):
            encoded, lengths = encoder.run(*args)
            self.encoded = encoded[0, :, : int(lengths[0])]  # past that is padding
            return [encoded, lengths]

        encoder = model.asr._encoder
        result = with_encoder(model, types.SimpleNamespace(run=run)).recognize(clip)
        self.text = result.text
        self.exact = (list(result.tokens), list(result.timestamps))


def furthest(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference between two encoder outputs, where both have some."""
    steps = min(a.shape[1], b.shape[1])
    return float(np.abs(a[:, :steps] - b[:, :steps]).max(initial=0))


def compare(clips, before: list[Heard], after: list[Heard], lengths: list[float]) -> str:
    """Say how `after` differs from `before`. Returns the words that differ in
    any way, missing, changed or added, or "" if none do."""
    different = []
    for clip, a, b in zip(clips, before, after, strict=True):
        if found := changes(a.text, b.text):
            different += found
            pieces = "; ".join(f"{' '.join(x) or 'nothing'!r} became {' '.join(y) or 'nothing'!r}" for x, y in found)
            say(f"- {clip.size / RATE:.1f} s clip: {pieces[:300]}")
    total = sum(len(words(a.text)) for a in before)
    if not total:
        raise RuntimeError("the CPU heard no words in any clip, so there is nothing to compare")
    same = sum(words(a.text) == words(b.text) for a, b in zip(before, after))
    exact = sum(a.exact == b.exact for a, b in zip(before, after))
    say(f"- {len(clips)} clips, {total} words: {same} with the same words, {exact} with the same tokens and times too")
    gaps = {}
    for clip, a, b in zip(clips, before, after):
        length = next(seconds for seconds in lengths if clip.size <= seconds * RATE)
        gaps[length] = max(gaps.get(length, 0.0), furthest(a.encoded, b.encoded))
    largest = max(float(np.abs(a.encoded).max()) for a in before)
    say(
        "- Largest difference in the encoder's output: "
        + ", ".join(f"{gap:.2g} at {length:g} s" for length, gap in sorted(gaps.items()))
        + f" (the output itself reaches {largest:.2g})"
    )
    if resized := sum(a.encoded.shape != b.encoded.shape for a, b in zip(before, after)):
        say(f"- {resized} clips came back a different length from the encoder")
    count = sum(max(len(x), len(y)) for x, y in different)
    return f"{count} of {total} words differ" if count else ""


def median_ms(run, times: int = 5) -> float:
    run()
    taken = []
    for _ in range(times):
        started = time.monotonic()
        run()
        taken.append((time.monotonic() - started) * 1000)
    return float(np.median(taken))


def check_speed(models: dict, audio: np.ndarray, lengths: list[float]) -> None:
    """How long each of `models`, {name: model}, takes for each length."""
    say("| Audio | " + " | ".join(f"{part}, {name}" for part in ("Encoder", "All of it") for name in models) + " |")
    say("|---" * (1 + 2 * len(models)) + "|")
    for seconds in lengths:
        clip = np.resize(audio, int(seconds * RATE))  # repeats a recording that is shorter
        features = np.zeros((1, 128, int(seconds * 100)), np.float32)
        inputs = {"audio_signal": features, "length": np.array([features.shape[2]])}
        row = [median_ms(lambda: m.asr._encoder.run(["outputs", "encoded_lengths"], inputs)) for m in models.values()]
        row += [median_ms(lambda: m.recognize(clip)) for m in models.values()]
        say(f"| {seconds:g} s | " + " | ".join(f"{ms:.0f} ms ({seconds * 1000 / ms:.0f}x)" for ms in row) + " |")
    say("\n(n x) is seconds of audio per second.")


def check_memory(gpu, clips, rounds: int) -> None:
    levels, own = [], process_mb()
    for index in range(rounds):
        gpu.recognize(clips[index % len(clips)])
        if (index + 1) % max(1, rounds // 6) == 0:
            levels.append(vram_mb())
    say(f"- GPU memory over {rounds} clips: " + ", ".join(f"{level:.0f}" for level in levels) + " MB")
    say(f"- This process's own memory went from {own:.0f} to {process_mb():.0f} MB")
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
    done = subprocess.run(command, input=data, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read {source}: {done.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(done.stdout, np.float32)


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


def checks(args: argparse.Namespace) -> None:
    device = amd.default() if args.device is None else args.device
    if args.target == "gpu":
        # Read when the ROCm runtime starts, so set before anything imports migraphx.
        os.environ.setdefault("HIP_VISIBLE_DEVICES", str(device))
        with question("Can the GPU be used?"):
            check_gpu(device)
        if failures():
            say("\nStopped here: the rest needs the GPU.")
            return

    cpu = None
    with question("Is there something to compare with? (fp32 on the CPU)"):
        audio = read_audio(args.audio)
        clips = make_clips(audio, args.clips, args.lengths)
        cpu = load_on_cpu()
        expected = [Heard(cpu, clip) for clip in clips]
        say(f"- {sum(len(words(heard.text)) for heard in expected)} words in {len(clips)} clips")
    if failures():
        return

    encoder = None
    with question("Compile time (fp32)"):
        encoder = load_encoder("fp32", args.lengths, device, args.target)
        say("A second run of this script shows the time to load them from disk.")
    if encoder is not None:
        gpu = with_encoder(cpu, encoder)
        with question("Are the words right? (fp32 on the GPU, against fp32 on the CPU)"):
            wrong = compare(clips, expected, [Heard(gpu, clip) for clip in clips], args.lengths)
            verdict(not wrong, wrong or "every word is the same")
        with question("Does memory stay level?"):
            check_memory(gpu, clips, args.rounds)
        with question("Speed (fp32)", judged=False):
            check_speed({"GPU": gpu, "CPU": cpu}, audio, args.lengths)
        with question("Would the decoder gain from the GPU?", judged=False):
            check_decoder(cpu, args.target)
        # Room for fp16 on the GPU.
        del gpu, encoder

    half = None
    with question("What does fp16 itself change? (fp16 against fp32, both on the CPU)", judged=False):
        half = with_encoder(cpu, fp16_on_cpu())
        expected_half = [Heard(half, clip) for clip in clips]
        say(compare(clips, expected, expected_half, args.lengths) or "Every word is the same.")
        say("This is the model file's doing, not the card's.")
    with question("Are the words right in fp16? (fp16 on the GPU, against fp16 on the CPU)"):
        if half is None:
            raise RuntimeError("fp16 didn't run on the CPU, so there is nothing to compare with")
        gpu = with_encoder(cpu, load_encoder("fp16", args.lengths, device, args.target))
        wrong = compare(clips, expected_half, [Heard(gpu, clip) for clip in clips], args.lengths)
        verdict(not wrong, f"{wrong}. fp32 can still be used if it passed" if wrong else "every word is the same")
        check_speed({"GPU": gpu}, audio, args.lengths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="check the image, without a GPU")
    parser.add_argument("--audio", default=AUDIO_URL, help="a recording to check with")
    parser.add_argument("--device", type=int, help="which AMD GPU, by number")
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
    checks(args)
    failed = failures()
    say(f"\n{'All passed' if not failed else f'{failed} failed'}.")
    kept = cache() / "amd-check.md"
    try:
        kept.write_text("\n".join(report) + "\n")
        print(f"\nKept in {kept}")
    except OSError as exc:
        print(f"\nNot kept: {exc}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
