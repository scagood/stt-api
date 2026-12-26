"""Drivers (driver.py) that onnx-asr runs. The one module that knows of it."""
from __future__ import annotations

from functools import cached_property
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional

# Import config before ONNX Runtime so thread-pool environment limits are active.
from .config import TARGET_SR, logger
from .driver import Clip, Result, Stream, Traits

import numpy as np
import onnx_asr  # noqa: F401  # a missing package fails at startup, not at the first load


def _build_asr(onnx_asr_type: str, files: Dict[str, Any], providers, sess_options):
    """onnx_asr.load_model() for files that aren't in one folder: what its
    Manager.create_asr() does, with the files handed over by role instead of
    found by globbing a directory. Leans on onnx-asr internals (the resolver's
    model types, Manager's factories); tests/test_onnx_asr_contract.py checks
    them against the installed onnx-asr.
    """
    from onnx_asr.loader import Manager
    from onnx_asr.onnx import update_onnx_providers

    model_type = _onnx_asr_model_type(onnx_asr_type)
    manager = Manager(sess_options, providers)
    config = update_onnx_providers(
        manager.default_onnx_config, excluded_providers=model_type._get_excluded_providers()
    )
    by_role = _files_by_role(model_type, files)
    return manager._create_asr_adapter(model_type(by_role, manager._create_preprocessor, config))


def _onnx_asr_model_type(onnx_asr_type: str):
    """The onnx-asr model class for one of its model type names."""
    from onnx_asr.loader import create_asr_resolver

    # The resolver only picks the class here: a type name it knows never
    # reaches the directory or the hub, so any path will do.
    return create_asr_resolver(onnx_asr_type, ".", offline=True).model_type


def _files_by_role(model_type, files: Dict[str, Any]) -> Dict[str, Any]:
    """`files` (keyed by the names onnx-asr expects) keyed by the role the
    model class reads each from, matched as its resolver globs a directory."""
    patterns = model_type._get_model_files(None)
    if "config.json" in files:
        patterns["config"] = "config.json"
    by_role = {}
    for role, pattern in patterns.items():
        matches = [n for n in files if PurePosixPath(n).full_match(pattern)]
        if len(matches) != 1:
            raise ValueError(
                f"{model_type.__name__} needs exactly one file matching {pattern!r} for "
                f"{role!r}; models.yaml gives {matches or 'none'}"
            )
        by_role[role] = files[matches[0]]
    return by_role


class _OnnxAsr:
    """What both kinds share. `files` are by the names onnx-asr expects."""

    onnx_asr_type: str
    traits: Traits

    def __init__(self, files: Dict[str, Any], providers: List[Any], sess_options: Any):
        self._adapter = _build_asr(self.onnx_asr_type, files, providers, sess_options)

    def open_stream(self, language: Optional[str] = None) -> Stream:
        raise NotImplementedError("live text is not built yet")

    def placement(self) -> Dict[str, List[str]]:
        asr = self._adapter.asr
        sessions = {name: getattr(asr, name, None) for name in ("_encoder", "_decoder", "_decoder_joint")}
        return {f"asr.{name}": list(session.get_providers()) for name, session in sessions.items() if session}


class NemoTdt(_OnnxAsr):
    """NVIDIA's Parakeet TDT models."""

    onnx_asr_type = "nemo-conformer-tdt"
    # The encoder steps 80 ms: 8 of its 10 ms frames.
    traits = Traits(token_times=True, step_samples=TARGET_SR * 8 // 100)

    def __init__(self, files: Dict[str, Any], providers: List[Any], sess_options: Any):
        super().__init__(files, providers, sess_options)
        self._timed = self._adapter.with_timestamps()

    def transcribe(self, clips: List[Clip]) -> List[Result]:
        if len({clip.samples.size for clip in clips}) > 1 and not self._mixes_lengths:
            return [result for clip in clips for result in self.transcribe([clip])]
        return [
            Result(heard.text, heard.tokens, heard.timestamps, heard.logprobs)
            for heard in self._timed.recognize([clip.samples for clip in clips])
        ]

    @cached_property
    def _mixes_lengths(self) -> bool:
        """Whether the model can hear clips of different lengths in one batch,
        padded to the longest. An encoder exported without a padding mask
        can't: Olicorne's parakeet-v3 (models.yaml) answers such a batch with
        NaN for every clip, which decodes to a run of "<unk>". Asked of the
        encoder itself, so it holds for any catalog's export, and the first
        time it matters: only a server that batches ever needs to know."""
        asr = self._adapter.asr
        lengths = np.array([TARGET_SR, TARGET_SR // 2], dtype=np.int64)
        tone = 0.05 * np.sin(2.0 * np.pi * 220.0 * np.arange(TARGET_SR) / TARGET_SR)
        waveforms = np.stack([tone.astype(np.float32)] * 2)
        waveforms[1, lengths[1]:] = 0.0
        try:
            encoded, encoded_lengths = asr._encode(*asr._preprocessor(waveforms, lengths))
        except Exception as exc:
            logger.warning("Trying a batch of two lengths failed: %s: %s", type(exc).__name__, exc)
            mixes = False
        else:
            # Only the frames that are decoded: padding may hold anything.
            mixes = not any(np.isnan(row[:n]).any() for row, n in zip(encoded, encoded_lengths))
        if not mixes:
            logger.info("This model can't batch clips of different lengths: they run one at a time")
        return mixes


class Whisper(_OnnxAsr):
    """Whisper. Text only: onnx-asr can time its tokens, but the standard
    onnx-community/whisper-* repos carry no alignment heads, so it would return
    none (checked on 0.12.0, whisper-tiny). Its word times come from aligning
    the text against the audio. It pads every clip to its 30 s window, so
    clips of any lengths batch."""

    onnx_asr_type = "whisper"
    traits = Traits(token_times=False)

    def transcribe(self, clips: List[Clip]) -> List[Result]:
        return [Result(text) for text in self._adapter.recognize([clip.samples for clip in clips])]
