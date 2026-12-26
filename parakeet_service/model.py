"""Thread-safe ONNX Runtime model loading for Parakeet TDT."""
from __future__ import annotations

import ctypes
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Import config before ONNX Runtime so thread-pool environment limits are active.
from .config import (
    MODEL_CACHE_SIZE,
    MODEL_CONFIGS,
    ORT_INTER_THREADS,
    ORT_INTRA_THREADS,
    TARGET_SR,
    USE_GPU,
    WARMUP_SEC,
    logger,
)
from .driver import Driver
from .onnx_asr_driver import NemoTdt, Whisper
from .providers import build_sess_options, resolve_providers

import numpy as np
import onnxruntime as ort

# The driver that runs a model, by its catalog entry's `driver` (the keys of
# config.DRIVER_DEFAULT_FILES).
DRIVERS = {"nemo-conformer-tdt": NemoTdt, "whisper": Whisper}

# Each loaded model and when it was last asked for (time.monotonic()), least
# recently used first.
_MODELS: "OrderedDict[str, Tuple[Driver, float]]" = OrderedDict()
# _MODEL_LOCK guards the cache (_MODELS, _RUNTIMES, _LOADING) and is only held
# briefly: every inference (get_model) and /health take it. A load runs under
# its model's own lock in _LOADING instead: a first load downloads up to a few
# GB and builds the sessions, which should hold up only callers of that model
# (they get its result, not a second download), not hits on loaded ones.
_MODEL_LOCK = threading.RLock()
_LOADING: Dict[str, threading.Lock] = {}
_RUNTIMES: Dict[str, dict] = {}


class ModelLoadError(RuntimeError):
    """A model could not be fetched or loaded. Nothing is cached: the next call retries."""


def _check_gpu_binding(name: str, report: Dict[str, List[str]]) -> None:
    """Log the providers each of `name`'s sessions bound to; with
    PARAKEET_USE_GPU=true, raise unless every one of them is on the GPU (ONNX
    Runtime falls back to the CPU when CUDA won't start)."""
    if report:
        logger.info("Session providers for %s: %s", name, report)
    if USE_GPU != "true":
        return
    if not report:
        raise RuntimeError(
            f"PARAKEET_USE_GPU=true but ORT providers for {name} could not be inspected"
        )
    if not all(
        providers
        and providers[0] in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
        for providers in report.values()
    ):
        raise RuntimeError(
            f"PARAKEET_USE_GPU=true but {name} did not bind all sessions to GPU: {report}"
        )


def _runtime(providers: List[Any], report: Dict[str, List[str]], kind: str = "model") -> dict:
    """What a loaded model (or aligner, by `kind`) actually runs on, for
    /health: the provider each session bound to and, when CUDA was asked for
    but not used, why."""
    requested_cuda = any(
        (item[0] if isinstance(item, tuple) else item) == "CUDAExecutionProvider"
        for item in providers
    )
    firsts = {names[0] for names in report.values() if names}
    if "CUDAExecutionProvider" in firsts:
        backend = "cuda"
    elif firsts:
        backend = "cpu"
    else:
        backend = "unknown"
    fallback_reason = None
    if requested_cuda and backend == "cpu":
        fallback_reason = "ONNX Runtime selected CPU instead of CUDA"
    return {"kind": kind, "backend": backend, "sessions": report, "fallback_reason": fallback_reason}


def variant_key(model: str, quantization: str | None = None) -> str:
    """Resolve a model and optional quantization to its "model:quant" key.

    Without a quantization the answer is fp32, the reference precision, never
    something picked from the hardware: the same request gets the same numbers
    on every deployment. Raises ValueError naming the valid choices.
    """
    name = model.strip().lower()
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model {model!r}. Available models: {sorted(MODEL_CONFIGS)}")
    quant = (quantization or "fp32").strip().lower()
    available = MODEL_CONFIGS[name]["quantizations"]
    if quant not in available:
        raise ValueError(
            f"Model {name!r} has no {quant!r} quantization. Available: {list(available)}"
        )
    return f"{name}:{quant}"


def _external_tensors(graph) -> List[Any]:
    """Every initializer in `graph` and its subgraphs (If/Loop bodies) whose
    data lives in an external file."""
    import onnx

    found = [t for t in graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
    for node in graph.node:
        for attr in node.attribute:
            for sub in ([attr.g] if attr.HasField("g") else []) + list(attr.graphs):
                found += _external_tensors(sub)
    return found


def _model_files(variant: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """A variant's files, by the names its driver expects (models.yaml "files"),
    read straight from the HF cache, and the folder ORT reads external data
    from, if any (session.model_external_initializers_file_folder_path).

    Each value is the file's cache path, except for a model with external data
    (fp32 weights): onnxruntime refuses external data used in a subgraph when
    it is reached through a symlink, and every snapshot file in the HF cache is
    one. Such a model comes back as the bytes of its graph, with its weight
    locations pointing at the real blobs instead. Nothing is linked or copied.
    """
    from huggingface_hub import hf_hub_download

    files: Dict[str, Any] = {
        name: Path(hf_hub_download(variant["repo"], path, revision=variant["revision"]))
        for name, path in variant["files"].items()
    }
    # A model with external data has its data files listed beside it, under
    # the name the .onnx refers to (models.yaml).
    graphs = {}
    for name in files:
        if name.endswith(".onnx") and any(o != name and o.startswith(name) for o in files):
            import onnx

            proto = onnx.load(files[name], load_external_data=False)
            graphs[name] = (proto, _external_tensors(proto.graph))
    data_files = {
        kv.value
        for _, tensors in graphs.values()
        for t in tensors
        for kv in t.external_data
        if kv.key == "location"
    }
    if not data_files:
        return files, None
    blobs = {d: os.path.realpath(files[d]) for d in data_files}
    data_dir = os.path.commonpath([os.path.dirname(b) for b in blobs.values()])
    for name, (proto, tensors) in graphs.items():
        for t in tensors:
            for kv in t.external_data:
                if kv.key == "location":
                    kv.value = os.path.relpath(blobs[kv.value], data_dir)
        files[name] = proto.SerializeToString()
    return files, data_dir


def load_model(key: str) -> Driver:
    """Load (or return the cached) model for a variant_key() key."""
    with _MODEL_LOCK:
        cached = _cache_hit(key)
        if cached is not None:
            return cached
        loading = _LOADING.setdefault(key, threading.Lock())
    # Held through the check and the load, so a caller that waited here finds
    # the model the one before it loaded (or, after a failure, tries again).
    with loading:
        with _MODEL_LOCK:
            cached = _cache_hit(key)
            if cached is not None:
                return cached
        model, runtime = _load(key)
        with _MODEL_LOCK:
            _MODELS[key] = (model, time.monotonic())
            _RUNTIMES[key] = runtime
            # ponytail: LRU cap, drop least-recent so a many-model sweep fits RAM.
            evicted = []
            while MODEL_CACHE_SIZE and len(_MODELS) > MODEL_CACHE_SIZE:
                evicted.append(_MODELS.popitem(last=False))
        # Their sessions go when `evicted` does: here, not under _MODEL_LOCK.
        for evicted_key, _entry in evicted:
            logger.info("Evicted %s (cache size %d)", evicted_key, MODEL_CACHE_SIZE)
        logger.info("Loaded %s", key)
        return model


def _cache_hit(key: str) -> Optional[Driver]:
    """The cached model for `key`, now the most recently used, or None.
    Call under _MODEL_LOCK."""
    cached = _MODELS.pop(key, None)
    if cached is None:
        return None
    _MODELS[key] = (cached[0], time.monotonic())
    return cached[0]


def _load(key: str) -> Tuple[Driver, dict]:
    """Download and build the model for `key`: (model, its _runtime()). Slow
    on a first download, so never call it under _MODEL_LOCK. Raises
    ModelLoadError."""
    name, _, quant = key.partition(":")
    config = MODEL_CONFIGS[name]
    variant = config["quantizations"][quant]
    try:
        providers = resolve_providers()
        session_options = build_sess_options()
        logger.info(
            "Loading %s from %s providers=%s intra=%d inter=%d",
            key,
            variant["repo"],
            providers,
            ORT_INTRA_THREADS,
            ORT_INTER_THREADS,
        )
        files, data_dir = _model_files(variant)
        if data_dir is not None:
            session_options = session_options or ort.SessionOptions()
            session_options.add_session_config_entry(
                "session.model_external_initializers_file_folder_path", data_dir
            )
        model = DRIVERS[config["driver"]](files, providers, session_options)
        report = model.placement()
        _check_gpu_binding(key, report)
    except Exception as exc:
        error = ModelLoadError(f"Model {key!r} could not be loaded: {type(exc).__name__}: {exc}")
        logger.exception("%s", error)
        raise error from exc
    return model, _runtime(providers, report)


def get_model(key: str) -> Driver:
    return load_model(key)


def cached_model(key: str) -> Optional[Driver]:
    """get_model()'s model if it is already loaded, else None. Never loads,
    and only takes _MODEL_LOCK briefly, so it is safe on the event loop."""
    with _MODEL_LOCK:
        return _cache_hit(key)


def evict_idle(timeout: float) -> List[str]:
    """Unload the models no one has asked for in `timeout` seconds; return
    their keys. Call trim_heap() after, to give their memory back.

    Each inference asks for its model (get_model), so a model in use is never
    idle for long; one evicted mid-call lives until that call returns.
    """
    cutoff = time.monotonic() - timeout
    idle = []
    with _MODEL_LOCK:
        while _MODELS and next(iter(_MODELS.values()))[1] <= cutoff:
            idle.append(_MODELS.popitem(last=False))
    keys = [key for key, _entry in idle]
    # Tear their sessions down here, not under the lock every get_model() takes.
    del idle
    for key in keys:
        logger.info("Evicted %s (unused for %.0fs)", key, timeout)
    return keys


def trim_heap() -> None:
    """Hand memory freed by unloading back to the OS. glibc keeps most of what
    ONNX Runtime frees: unloading parakeet-v3:int8 on the CPU after three 30 s
    calls took RSS from 2.0 GiB only to 1.3 GiB, and this to 0.1 GiB. A no-op
    without glibc (macOS, musl)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def warmup_waveform(seconds: float | None = None) -> np.ndarray:
    """Build the synthetic 16 kHz waveform used for the startup warm-up pass.

    Deterministic on purpose: warm-up cost should not vary run to run. The
    tones sit in the speech band so the encoder, decoder and joint networks
    all get exercised, while the low amplitude keeps the decoder from emitting
    much text.
    """
    duration = WARMUP_SEC if seconds is None else seconds
    samples = max(1, int(duration * TARGET_SR))
    time_axis = np.arange(samples, dtype=np.float32) / TARGET_SR
    tones = sum(
        np.sin(2.0 * np.pi * frequency * time_axis) for frequency in (110.0, 220.0, 440.0)
    )
    return (0.05 * tones).astype(np.float32)


def loaded_models() -> List[str]:
    with _MODEL_LOCK:
        return sorted(_MODELS)


def runtime_status() -> Dict[str, dict]:
    """_runtime() for each loaded model, by variant key."""
    with _MODEL_LOCK:
        return {key: _RUNTIMES[key] for key in sorted(_MODELS) if key in _RUNTIMES}
