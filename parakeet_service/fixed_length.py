"""Run a speech encoder on an AMD GPU with MIGraphX, AMD's inference engine.

MIGraphX compiles a program for one input shape, so a clip is padded to the
shortest of a few fixed lengths and the output trimmed back to the clip's own
(docs/design/amd-gpu.md). That is only safe for an encoder export that keeps its
padding mask: without one, padding loses words. The catalog's `amd` files are
the ones known to.

Stands alone: it imports nothing else of this service and knows nothing of
onnx-asr. An encoder here has the run() and get_providers() of the ONNX Runtime
session it stands in for.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, List, Mapping, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

PROVIDER = "MIGraphX"
_OUTPUTS = ["outputs", "encoded_lengths"]
_FRAMES_PER_SEC = 100
# Frames past the whole seconds, one encoder step: a clip of exactly the length
# has one frame more than 100 a second.
_SPARE_FRAMES = 8
# fast_math swaps some functions for approximations; we want fp32's own answers.
_COMPILE_OPTIONS = {"offload_copy": True, "fast_math": False}


def frame_lengths(seconds: Sequence[float]) -> List[int]:
    """The feature frames to compile for, to hold audio of each length in `seconds`."""
    return [length * _FRAMES_PER_SEC + _SPARE_FRAMES for length in sorted({math.ceil(s) for s in seconds})]


class FixedLengthEncoder:
    """An encoder made of one compiled program per length: {frames: program}."""

    def __init__(self, programs: Mapping[int, Any]):
        self._programs = dict(sorted(programs.items()))
        # MIGraphX doesn't say a program may run twice at once.
        self._lock = threading.Lock()

    def get_providers(self) -> List[str]:
        return [PROVIDER]

    def run(self, outputs: Sequence[str], inputs: Mapping[str, np.ndarray]) -> List[np.ndarray]:
        if list(outputs) != _OUTPUTS:
            raise ValueError(f"a fixed-length encoder gives {_OUTPUTS}, not {list(outputs)}")
        # One clip at a time, so no clip depends on the others in its batch.
        rows = [
            self._run_one(features[:, :length])
            for features, length in zip(inputs["audio_signal"], inputs["length"], strict=True)
        ]
        lengths = np.array([row.shape[1] for row in rows], dtype=np.int64)
        encoded = np.zeros((len(rows), rows[0].shape[0], lengths.max()), dtype=np.float32)
        for index, row in enumerate(rows):
            encoded[index, :, : row.shape[1]] = row
        return [encoded, lengths]

    def warm(self) -> None:
        """Run every length once: each is slower the first time, and one that
        can't run should fail the load, not a request."""
        for frames, program in self._programs.items():
            size = program.get_parameter_shapes()["audio_signal"].lens()[1]
            self._run_one(np.zeros((size, frames), dtype=np.float32))

    def _run_one(self, features: np.ndarray) -> np.ndarray:
        """`features` (size, frames) encoded, as (size, steps)."""
        used = features.shape[1]
        frames = next((frames for frames in self._programs if used <= frames), None)
        if frames is None:  # never cut speech to fit
            raise ValueError(f"{used} frames of audio is longer than the longest compiled length, {max(self._programs)}")
        padded = np.zeros((1, features.shape[0], frames), dtype=np.float32)
        padded[0, :, :used] = features
        with self._lock:
            # Copied under the lock: the next run may reuse the program's buffers.
            encoded, steps = (np.array(x) for x in self._execute(self._programs[frames], padded, used))
        encoded = encoded[0, :, : int(steps[0])]
        if not np.isfinite(encoded).all():  # a decoder would write it as words, or as silence
            raise RuntimeError(f"the GPU's output for {used} frames of audio, padded to {frames}, has values that aren't finite")
        return encoded

    @staticmethod
    def _execute(program: Any, features: np.ndarray, length: int) -> Any:
        import migraphx

        lengths = np.array([length], dtype=np.int64)
        return program.run({"audio_signal": migraphx.argument(features), "length": migraphx.argument(lengths)})


def load(
    onnx_file: str,
    identity: str,
    seconds: Sequence[float],
    gpu: str,
    cache: Union[str, Path],
    *,
    device: int = 0,
    target: str = "gpu",
) -> FixedLengthEncoder:
    """The encoder in `onnx_file` (a path, with any external data beside it),
    compiled for GPU number `device`, of type `gpu`, at each length in `seconds`.
    `identity` names the file and its revision: compiled programs are kept in
    `cache` under it. `target` "ref" is MIGraphX's slow CPU one, for tests."""
    # Read when the ROCm runtime starts, so set before the first import.
    os.environ.setdefault("HIP_VISIBLE_DEVICES", str(device))
    import migraphx

    folder = Path(cache) / migraphx.__version__ / gpu
    key = hashlib.sha256(repr((identity, _COMPILE_OPTIONS, target)).encode()).hexdigest()[:16]
    programs = {}
    for frames in frame_lengths(seconds):
        file = folder / f"{key}-{frames}.mxr"
        if not file.exists():
            _compile_apart(onnx_file, file, frames, target)
        started = time.monotonic()
        try:
            programs[frames] = migraphx.load(str(file))
        except Exception as exc:
            raise RuntimeError(f"MIGraphX could not load {file} (delete it to compile it again): {exc}") from exc
        logger.info("Loaded the %d-frame encoder from %s in %.1fs", frames, file, time.monotonic() - started)
    encoder = FixedLengthEncoder(programs)
    encoder.warm()
    return encoder


def _compile_apart(onnx_file: str, file: Path, frames: int, target: str) -> None:
    """Compile `onnx_file` at `frames` into `file`, in a process of its own:
    MIGraphX holds Python's global lock throughout, which would stop the server,
    and the memory goes back when the process ends."""
    file.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Compiling the encoder for %d frames; kept in %s", frames, file)
    started = time.monotonic()
    # Written beside and renamed, so a stopped compile leaves no half a program.
    with tempfile.TemporaryDirectory(dir=file.parent, prefix="compiling-") as folder:
        made = Path(folder) / file.name
        done = subprocess.run(
            # -P: don't let this folder's modules hide installed ones.
            [sys.executable, "-P", __file__, onnx_file, str(made), str(frames), target],
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"MIGraphX could not compile {onnx_file} for {frames} frames "
                f"(exit {done.returncode}): {done.stderr.strip()[-2000:]}"
            )
        os.replace(made, file)
    logger.info("Compiled the encoder for %d frames in %.1fs", frames, time.monotonic() - started)


def _compile(onnx_file: str, file: str, frames: int, target: str) -> None:
    import migraphx
    import onnx

    graph = onnx.load(onnx_file, load_external_data=False).graph
    if (given := [output.name for output in graph.output]) != _OUTPUTS:
        raise ValueError(f"{onnx_file} gives {given}, not {_OUTPUTS}")
    size = next(i for i in graph.input if i.name == "audio_signal").type.tensor_type.shape.dim[1].dim_value
    program = migraphx.parse_onnx(onnx_file, map_input_dims={"audio_signal": [1, size, frames], "length": [1]})
    program.compile(migraphx.get_target(target), **_COMPILE_OPTIONS)
    migraphx.save(program, file)


if __name__ == "__main__":
    _onnx_file, _file, _frames, _target = sys.argv[1:]
    _compile(_onnx_file, _file, int(_frames), _target)
