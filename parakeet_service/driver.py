"""What the service asks of a speech model, whichever library runs it.

One driver class per kind of model (model.DRIVERS, by a catalog entry's
`driver`). Nothing outside a driver knows its runtime, and everything the
service needs to know about a kind of model is in its `traits`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class Traits:
    """How a kind of model behaves, known before any model is loaded."""

    # Results carry `tokens` and `timestamps`. Without them there are no word
    # times but an aligner's, no context to trim back out at a cut, and no way
    # to find speech the model skipped or words it made up.
    token_times: bool
    # Samples per step of the encoder, for plan_chunks to keep a long silence's
    # cut off; None for an encoder that always hears one fixed window.
    step_samples: Optional[int] = None
    # Built for streaming. Any other model's live text comes from decoding the
    # same audio again as it grows.
    streams: bool = False


@dataclass
class Clip:
    """Audio to hear in one go: 16 kHz mono float32. One batch can mix clips of
    different requests, so what a request says of its audio goes with each. A
    driver whose model has no use for the rest ignores it. Nothing sets it yet:
    telling Whisper the language would change what it hears."""

    samples: np.ndarray
    language: Optional[str] = None  # ISO 639-1
    prefix: str = ""  # text the model already gave for this audio, to carry on from


@dataclass
class Result:
    """What a model heard in one clip."""

    text: str
    tokens: Optional[List[str]] = None  # the text's pieces; None from a model that gives no times
    timestamps: Optional[List[float]] = None  # when each token starts, seconds into the clip
    logprobs: Optional[List[float]] = None  # how sure the model was of each token


@dataclass
class Partial:
    """A whole turn as heard so far, not only what is new in it."""

    settled: str  # won't change again: only ever grows at its end
    tentative: str  # what follows it, which may still change


class Stream(Protocol):
    """One turn of live speech, from its start to its end. Finding where a turn
    ends is the caller's job. Calls may come from any thread, one at a time."""

    def feed(self, samples: np.ndarray) -> Partial:
        """Hear more audio: any number of samples, following the last call's."""

    def finish(self) -> Partial:
        """The turn is over: all of its text, settled."""


class Driver(Protocol):
    """A loaded model. batchworker.InferencePool calls transcribe() from several
    threads at once, so a driver keeps nothing between calls but in a stream."""

    traits: Traits

    def transcribe(self, clips: List[Clip]) -> List[Result]:
        """What each clip says, in order. Takes clips of any lengths: a driver
        runs together only those its model can hear together."""

    def open_stream(self, language: Optional[str] = None) -> Stream:
        """Start hearing one turn live."""

    def placement(self) -> Dict[str, List[str]]:
        """The providers each of the model's sessions runs on, first choice
        first, by the session's name: for /health and PARAKEET_USE_GPU=true."""
