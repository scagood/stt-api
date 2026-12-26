"""Response shapes, for the OpenAPI docs only.

The routes build their responses as plain dicts and never validate them
against these; tests/test_schemas.py checks that what they return matches.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Schema(BaseModel):
    # A key the route adds but the schema lacks fails the tests, not a request.
    model_config = ConfigDict(extra="forbid")


class ErrorResponse(_Schema):
    detail: str = Field(description="What was wrong with the request.")


class ModelCard(_Schema):
    """A model a request may name in `model`."""

    id: str
    object: Literal["model"]
    created: int = Field(description="Unix time; fixed, not when it was loaded.")
    owned_by: str = Field(description="The model's author.")
    language: List[str] = Field(description="ISO 639-1 codes it transcribes.")
    quantizations: List[str] = Field(description="Precisions it comes in; `fp32` is the default.")
    word_times: bool = Field(description="Whether it times words by itself. If not, words need an `aligner`.")
    task: Literal["automatic-speech-recognition"]


class ModelList(_Schema):
    object: Literal["list"]
    data: List[ModelCard]


class AlignerCard(_Schema):
    """A forced aligner a request may name in `aligner`."""

    id: str
    object: Literal["aligner"]
    created: int = Field(description="Unix time; fixed, not when it was loaded.")
    language: List[str] = Field(description="ISO 639-1 codes it aligns.")
    quantizations: List[str]
    default_quantization: str
    task: Literal["forced-alignment"]


class AlignerList(_Schema):
    object: Literal["list"]
    data: List[AlignerCard]


class Runtime(_Schema):
    """What a loaded model or aligner runs on."""

    kind: Literal["model", "aligner"]
    backend: Literal["cuda", "cpu", "unknown"]
    sessions: Dict[str, List[str]] = Field(
        description="Each ONNX Runtime session's execution providers, in order."
    )
    fallback_reason: Optional[str] = Field(description="Why it is on the CPU when CUDA was asked for.")


class CpuInfo(_Schema):
    """CPU counts, and the thread pools sized from them."""

    physical: int
    logical: int
    detected_physical: int
    detected_logical: int
    cgroup_quota: Optional[int] = Field(description="CPUs the cgroup's CFS quota allows, if one is set.")
    ort_intra: int
    ort_inter: int
    audio_workers: int
    infer_workers: int
    align_threads: int


class Health(_Schema):
    status: Literal["healthy", "starting"]
    ready: bool
    models: List[str] = Field(description="Every model in the catalog.")
    aligners: List[str] = Field(description="Every aligner in the catalog.")
    loaded: List[str] = Field(description="Loaded models and aligners, as `name:quantization`.")
    runtime: Dict[str, Runtime] = Field(description="Each loaded model and aligner, by `name:quantization`.")
    cpu: CpuInfo
    failed: List[str] = Field(
        description="Aligners whose last load failed, as `aligner:quantization`; "
        "requests naming one keep the model's word times, and the load is retried every 5 minutes."
    )


class Ready(_Schema):
    status: Literal["ok"]


class Transcription(_Schema):
    """`response_format=json`."""

    text: str


class TranscriptionWord(_Schema):
    start: float
    end: float
    word: str


class TranscriptionSegment(_Schema):
    """`tokens`, `temperature`, `avg_logprob`, `compression_ratio` and
    `no_speech_prob` are always empty or zero, for OpenAI clients that expect them."""

    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: List[int]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float


class VerboseTranscription(_Schema):
    """`response_format=verbose_json`."""

    task: Literal["transcribe"]
    language: str = Field(description="The request's `language`, or `auto`.")
    duration: float = Field(description="Seconds of audio.")
    text: str
    segments: List[TranscriptionSegment]
    words: Optional[List[TranscriptionWord]] = Field(
        description="With `timestamp_granularities[]=word`, else null."
    )


class AlignmentWord(_Schema):
    """A word of the request's `text`; `start`, `end` and `score` are null for
    one with no letters the aligner knows."""

    word: str
    start: Optional[float] = Field(description="Seconds.")
    end: Optional[float] = Field(description="Seconds.")
    score: Optional[float] = Field(
        description=(
            "0 to 1: how closely the word's letters match what the aligner hears on "
            "its frames. A word that was said scores near 1; one forced onto audio "
            "that doesn't hold it, near 0."
        )
    )


class Alignment(_Schema):
    aligner: str = Field(description="The aligner that timed the words, as `aligner:quantization`.")
    language: str = Field(description="The language the text was aligned as.")
    duration: float = Field(description="Seconds of audio.")
    words: List[AlignmentWord] = Field(description="One per word of `text`, in order.")


class BatchItem(_Schema):
    filename: str
    text: str
    duration: float = Field(description="Seconds of audio.")


class BatchTranscription(_Schema):
    results: List[BatchItem] = Field(description="One per file, in the order sent.")
    batch_size: int
