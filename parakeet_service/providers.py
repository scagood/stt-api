"""Where models run, and how an ONNX Runtime session is made."""
from __future__ import annotations

import threading
from typing import Any, List, Optional

from . import amd

# Import config before ONNX Runtime so thread-pool environment limits are active.
from .config import (
    GPU_ARENA_EXTEND_STRATEGY,
    GPU_CUDNN_ALGO_SEARCH,
    GPU_CUDNN_MAX_WORKSPACE,
    GPU_DEVICE_ID,
    GPU_MEMORY_LIMIT_MB,
    ORT_INTER_THREADS,
    ORT_INTRA_THREADS,
    USE_GPU,
    logger,
)

import onnxruntime as ort

_CUDA_LOCK = threading.Lock()
_CUDA_PRELOADED = False


def preload_cuda_libraries() -> bool:
    """Load CUDA/cuDNN libraries before creating any ORT session."""
    global _CUDA_PRELOADED
    if USE_GPU not in {"true", "auto"}:
        return False
    if _CUDA_PRELOADED:
        return True
    with _CUDA_LOCK:
        if _CUDA_PRELOADED:
            return True
        preload = getattr(ort, "preload_dlls", None)
        if preload is None:
            if USE_GPU == "true":
                raise RuntimeError(
                    "onnxruntime-gpu does not expose preload_dlls; install a "
                    "compatible ONNX Runtime GPU package"
                )
            return True
        try:
            # Empty directory explicitly prefers NVIDIA runtime wheels installed
            # by the [cuda,cudnn] extra over potentially incompatible system libs.
            preload(cuda=True, cudnn=True, msvc=False, directory="")
            _CUDA_PRELOADED = True
            logger.info("Preloaded CUDA/cuDNN libraries for ONNX Runtime")
            return True
        except Exception as exc:
            if USE_GPU == "true":
                raise RuntimeError("failed to preload CUDA/cuDNN libraries") from exc
            logger.warning("CUDA/cuDNN preload failed; using CPU fallback: %s", exc)
            return False


def build_sess_options(
    intra_threads: int = ORT_INTRA_THREADS, spinning: bool = True
) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = ORT_INTER_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.set_denormal_as_zero", "1")
    options.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if spinning else "0"
    )
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def amd_gpu() -> Optional[str]:
    """The type of the AMD GPU to run encoders on, or None to stay on the CPU.
    With PARAKEET_USE_GPU=true, raises when an AMD install can't use one."""
    if USE_GPU == "false" or not amd.installed():
        return None
    problem = amd.problem(GPU_DEVICE_ID)
    if problem is None:
        return amd.gpus()[GPU_DEVICE_ID]
    if USE_GPU == "true":
        raise RuntimeError(f"PARAKEET_USE_GPU=true but the AMD GPU can't be used: {problem}")
    return None


def resolve_providers() -> List[Any]:
    """The execution providers for an ONNX Runtime session. On an AMD install that
    is the CPU: only the encoders with `amd` files in the catalog use the GPU."""
    if amd.installed():
        amd_gpu()  # raises if the GPU is required and missing
        return ["CPUExecutionProvider"]
    cuda_runtime_ready = preload_cuda_libraries()
    available = set(ort.get_available_providers())
    has_cuda = cuda_runtime_ready and "CUDAExecutionProvider" in available

    if USE_GPU == "true" and not has_cuda:
        raise RuntimeError(
            "PARAKEET_USE_GPU=true but CUDAExecutionProvider is unavailable; "
            f"available providers: {sorted(available)}"
        )
    if USE_GPU == "false" or not has_cuda:
        return ["CPUExecutionProvider"]

    cuda_options = {
        "device_id": GPU_DEVICE_ID,
        "arena_extend_strategy": {
            "next_power_of_two": "kNextPowerOfTwo",
            "same_as_requested": "kSameAsRequested",
        }[GPU_ARENA_EXTEND_STRATEGY],
        "cudnn_conv_algo_search": GPU_CUDNN_ALGO_SEARCH.upper(),
        "cudnn_conv_use_max_workspace": "1" if GPU_CUDNN_MAX_WORKSPACE else "0",
        "do_copy_in_default_stream": "1",
    }
    if GPU_MEMORY_LIMIT_MB:
        cuda_options["gpu_mem_limit"] = GPU_MEMORY_LIMIT_MB * 1024 * 1024
    cuda = ("CUDAExecutionProvider", cuda_options)
    return [cuda] if USE_GPU == "true" else [cuda, "CPUExecutionProvider"]


def make_session(
    model: Any, options: Optional[ort.SessionOptions], providers: List[Any]
) -> ort.InferenceSession:
    """An ONNX Runtime session for `model` (a path, or a graph's bytes) on
    `providers`, as resolve_providers() gives them. Each session names its own,
    so one model's sessions can run in different places."""
    return ort.InferenceSession(model, sess_options=options, providers=providers)
