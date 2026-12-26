"""FastAPI routes for OpenAI-compatible transcription."""
from __future__ import annotations

import asyncio
import bisect
import difflib
import functools
import json
import math
import re
import string
import time
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response

from . import aligner, number_parse, retime, spoken
from .audio import load_audio
from .chunker import FRAME, frame_rms, plan_chunks, silero_speech, slice_chunks, speech_segments
from .config import (
    ALIGN_MAX_AUDIO_SECONDS,
    ALIGNER_CONFIGS,
    CHUNK_CONTEXT_SEC,
    CHECK_ENDINGS,
    CHUNK_MIN_SEC,
    COMPARE_UI,
    CPU_INFO,
    LANGUAGE_CODE,
    MAX_AUDIO_SECONDS,
    MAX_BATCH_BYTES,
    MAX_BATCH_FILES,
    MAX_REQUEST_CHUNKS,
    MAX_UPLOAD_BYTES,
    PRELOAD_MODELS,
    MODEL_CONFIGS,
    RETIME_WORDS,
    SPOKEN_NUMBERS,
    SPOKEN_NUMBERS_ALIGNER,
    TRANSCRIBE_UI,
    VAD_FILTER,
    TARGET_SR,
    UPLOAD_READ_CHUNK_BYTES,
    logger,
)
from .model import ModelLoadError, loaded_models, runtime_status, variant_key
from .schemas import (
    AlignerCard,
    Alignment,
    AlignerList,
    BatchTranscription,
    ErrorResponse,
    Health,
    ModelCard,
    ModelList,
    Ready,
    Transcription,
    VerboseTranscription,
)

# Name operationIds, and the docs' request body schemas, after the handler
# (`transcribe`, `Body_transcribe`) rather than handler, path and method.
router = APIRouter(generate_unique_id_function=lambda route: route.name)
_ALLOWED_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")  # in the docs' order
_GRANULARITIES = {"word", "segment"}  # OpenAI's; segments come with verbose_json anyway

# Parakeet TDT reports token START times only (80 ms encoder frames); its
# duration head emits at most 4 frames per token, so a token's audio never
# extends more than 0.32 s past its start.
_WORD_TAIL_SEC = 0.32


@dataclass(slots=True)
class _PreparedAudio:
    waveform: Any
    ranges: List[Tuple[int, int]]  # where each piece's words come from
    windows: List[Tuple[int, int]]  # what each piece decodes: its range and context
    speech: Optional[List[Tuple[int, int]]]  # what VAD heard as speech; None for a one-piece clip until _stalled runs it
    pieces: List[Any]  # the windows' audio
    duration: float


class _AudioTooLong(ValueError):
    pass


def _clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2581", " ").strip()
    text = re.sub(r"\s+", " ", text)
    # onnx_asr drops the space before any non-word character, meaning to join
    # punctuation, and so glues currency to the word before: "was\u00a31.10".
    text = re.sub(r"(?<=[^\W\d_])(?=[$\u00a3\u20ac])", " ", text)
    # A space before an apostrophe is kept: it opens a word ("the '80s",
    # "'cause"). A contraction has none: Parakeet's "'" carries no word marker
    # there, and Whisper's text never splits one.
    return text


def _fmt_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _segments_to_srt(segments: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    index = 1
    for segment in segments:
        text = segment["segment"].strip()
        if not text:
            continue
        lines.extend(
            [
                str(index),
                f"{_fmt_srt_time(segment['start'])} --> {_fmt_srt_time(segment['end'])}",
                text,
                "",
            ]
        )
        index += 1
    return "\n".join(lines)


def _segments_to_vtt(segments: Sequence[Dict[str, Any]]) -> str:
    output = ["WEBVTT", ""]
    for segment in segments:
        text = segment["segment"].strip()
        if not text:
            continue
        start = _fmt_srt_time(segment["start"]).replace(",", ".")
        end = _fmt_srt_time(segment["end"]).replace(",", ".")
        output.extend([f"{start} --> {end}", text, ""])
    return "\n".join(output)


def _extract(result: Any) -> Dict[str, Any]:
    tokens = [str(token) for token in (getattr(result, "tokens", []) or [])]
    # onnx_asr joins tokens into text by the same rule, except that it glues a
    # word opening with an apostrophe to the one before ("the'80s"): rebuilt
    # from the tokens, it keeps that space. Whisper has text only.
    text = _clean_text(_decoded(tokens) if tokens else getattr(result, "text", str(result)))
    raw_timestamps = list(getattr(result, "timestamps", []) or [])
    if tokens and len(raw_timestamps) != len(tokens):
        logger.warning(
            "token/timestamp length mismatch: %d tokens vs %d timestamps",
            len(tokens),
            len(raw_timestamps),
        )
    # Substitute the previous timestamp for missing/invalid entries instead of
    # dropping them, so tokens and timestamps always stay aligned 1:1.
    timestamps: List[float] = []
    previous = 0.0
    for index in range(len(tokens)):
        try:
            timestamp = float(raw_timestamps[index])
        except (IndexError, TypeError, ValueError):
            timestamp = previous
        if not math.isfinite(timestamp) or timestamp < 0.0:
            timestamp = previous
        timestamps.append(timestamp)
        previous = timestamp
    return {"text": text, "tokens": tokens, "timestamps": timestamps}


def _validate_model(model: str) -> str:
    normalized = model.strip().lower()
    if normalized not in MODEL_CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model {model!r}. Available models: {sorted(MODEL_CONFIGS)}",
        )
    return normalized


def _named(value: str, field: str, quantization: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """A `model` or `aligner` value, "name" or "name:quantization", as (name,
    quantization). A model's quantization may instead come from the
    `quantization` field, and must agree when both are sent."""
    name, colon, suffix = value.partition(":")
    if not colon:
        return value, quantization
    suffix = suffix.strip().lower()
    if not suffix:
        raise HTTPException(status_code=400, detail=f"{field} {value!r} has no quantization after ':'")
    if quantization is not None and quantization.strip().lower() != suffix:
        raise HTTPException(
            status_code=400, detail=f"{field} {value!r} says {suffix!r} but quantization says {quantization!r}"
        )
    return name, suffix


def _variant(model_name: str, quantization: Optional[str]) -> str:
    """The "model:quant" key a request runs on; fp32 unless it asks otherwise."""
    try:
        return variant_key(model_name, quantization)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


def _family(model_name: str) -> str:
    return MODEL_CONFIGS[model_name]["family"]


def _chunk_bounds(model_name: str) -> Tuple[float, float, float, float]:
    """(target, max, min, context) seconds for chunking this model (models.yaml).
    Context (PARAKEET_CHUNK_CONTEXT_SEC) is Parakeet's only: Whisper returns no
    word times to trim it back out by."""
    config = MODEL_CONFIGS[model_name]
    target, maximum = config["chunk_target_sec"], config["chunk_max_sec"]
    context = min(CHUNK_CONTEXT_SEC, maximum / 4) if config["family"] == "parakeet" else 0.0
    return target, maximum, min(CHUNK_MIN_SEC, target), context


def _encoder_step(model_name: str) -> int:
    """Samples per step of the model's encoder, for plan_chunks to keep a
    long silence's cut off: Parakeet's steps 80 ms (8 of its 10 ms frames),
    and input that ends there just after speech, a whole number of steps
    long, makes it add a word that was never said ("her and | Chapter
    five"), where 10 ms more of the silence doesn't (#123). Whisper hears a
    fixed 30 s window: 0, none."""
    return TARGET_SR * 8 // 100 if _family(model_name) == "parakeet" else 0


def _validate_format(response_format: str) -> str:
    normalized = (response_format or "json").strip().lower()
    if normalized not in _ALLOWED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format {response_format!r}",
        )
    return normalized


async def _read_upload_limited(upload: UploadFile) -> bytes:
    if not upload or not upload.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    declared_size = getattr(upload, "size", None)
    if declared_size is not None and declared_size > MAX_UPLOAD_BYTES:
        await upload.close()
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
        )

    payload = bytearray()
    try:
        while True:
            chunk = await upload.read(UPLOAD_READ_CHUNK_BYTES)
            if not chunk:
                break
            payload.extend(chunk)
            if len(payload) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
                )
    finally:
        await upload.close()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file")
    return bytes(payload)


def _prepare_audio(
    raw: bytes,
    target_sec: float,
    max_sec: float,
    min_sec: float,
    context_sec: float = 0.0,
    vad_filter: bool = False,
    encoder_step: int = 0,
) -> _PreparedAudio:
    # Decoding stops just past the limit, so `duration` is a lower bound
    # once it is over.
    waveform = load_audio(raw, MAX_AUDIO_SECONDS)
    duration = float(waveform.size) / TARGET_SR
    if duration <= 0:
        raise ValueError("decoded audio is empty")
    if duration > MAX_AUDIO_SECONDS:
        raise _AudioTooLong(
            f"audio duration exceeds limit {MAX_AUDIO_SECONDS:.1f}s"
        )
    plan = plan_chunks(
        waveform,
        target_sec=target_sec,
        max_sec=max_sec,
        min_sec=min_sec,
        context_sec=context_sec,
        vad_filter=vad_filter,
        encoder_step=encoder_step,
    )
    pieces = slice_chunks(waveform, plan.windows)
    if len(pieces) > MAX_REQUEST_CHUNKS:
        raise _AudioTooLong(
            f"audio produced {len(pieces)} chunks; limit is {MAX_REQUEST_CHUNKS}"
        )
    return _PreparedAudio(
        waveform=waveform,
        ranges=plan.ranges,
        windows=plan.windows,
        speech=plan.speech,
        pieces=pieces,
        duration=duration,
    )


async def _prepare_in_pool(
    request: Request,
    raw: bytes,
    target_sec: float,
    max_sec: float,
    min_sec: float,
    context_sec: float = 0.0,
    vad_filter: bool = False,
    encoder_step: int = 0,
) -> _PreparedAudio:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            request.app.state.audio_pool,
            _prepare_audio,
            raw,
            target_sec,
            max_sec,
            min_sec,
            context_sec,
            vad_filter,
            encoder_step,
        )
    except _AudioTooLong as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("audio decode/preprocessing failed")
        raise HTTPException(status_code=415, detail="Audio could not be decoded") from exc


def _apply_alignment(
    words: List[Dict[str, Any]],
    spans: Optional[Sequence[Optional[aligner.Span]]],
    chunk_start: float,
    chunk_end: float,
) -> None:
    """Re-time one chunk's words from aligner spans (seconds from chunk start).

    Words the aligner could not place keep their model times, squeezed between
    their aligned neighbours so the word list stays in order.
    """
    if not spans:
        return
    for word, span in zip(words, spans):
        if span is not None:
            word["start"] = min(chunk_end, chunk_start + span[0])
            word["end"] = min(chunk_end, max(word["start"], chunk_start + span[1]))
    for index, (word, span) in enumerate(zip(words, spans)):
        if span is not None:
            continue
        low = words[index - 1]["end"] if index else chunk_start
        high = next(
            (w["start"] for w, s in zip(words[index + 1 :], spans[index + 1 :]) if s is not None),
            chunk_end,
        )
        high = max(low, high)
        word["start"] = min(max(word["start"], low), high)
        word["end"] = min(max(word["end"], word["start"]), high)


# Parakeet's number is trusted unless the audio prefers a mishearing of it
# (spoken.rivals) by at least this much, in log-prob over the phrase's window.
# Measured on the TTS benchmarks (381 clips of alternative readings, 306-clip
# corpus) and on spoken lists of 1-99 (571 numbers): no mishearing beat a
# right number by more than 11.7, and at 10 some did ("three nil" to "two
# nil"); the smallest real fix led by 16.3. At 20, 9 + 3 misheard numbers are
# fixed and none broken; 15 fixes one more, 40 and above lose most of them.
_CORRECTION_MARGIN = 20.0
_ZERO = re.compile(rf"(\W*)({'|'.join(spoken.ZERO_WORDS)})(\W*)")


def _phrases(texts: Sequence[str], most: Optional[int] = None) -> List[spoken.Phrase]:
    """The numbers to say in one chunk's words (spoken.phrases): none in a
    chunk mostly in another alphabet (Cyrillic, Greek, ...), which is not
    English whatever the request's `language` said; the aligner leaves those
    untimed by the same rule. Checked second: a chunk with no digit has no
    phrase, and that is the cheaper test."""
    found = spoken.phrases(texts, most=most)
    return [] if found and aligner.other_alphabet(texts) else found


def _undecided(texts: Sequence[str], phrase: spoken.Phrase) -> bool:
    """Whether the audio has anything to decide for `phrase`: which of its
    readings was said, or whether a misheard number was."""
    return len(phrase.options) > 1 or bool(spoken.rivals(texts, phrase))


def _choose_readings(
    texts: List[str], found: Sequence[spoken.Phrase], chunk: aligner.ChunkAligner
) -> List[str]:
    """Pick, by ear, how each phrase was said, or which number was.

    The default readings are aligned first to find each phrase's neighbours;
    each phrase is then heard from the end of the word before it to the start
    of the word after it, so a wrong default only costs its own slot.
    """
    # ponytail: the wav2vec2 pass covers the whole chunk (~4 s of CPU per 60 s)
    # even to hear one number (~0.3 s for its window plus _CONTEXT). For
    # requests without word times, run it over each phrase's window from
    # Parakeet's own times instead, if the cost matters.
    chosen = [phrase.options[0] for phrase in found]
    said = list(texts)  # spoken.spoken_words(texts), without finding the phrases again
    for phrase in found:
        said[phrase.start : phrase.end] = phrase.readings[0]
    spans = chunk.spans(said) or [None] * len(texts)
    for index, phrase in enumerate(found):
        rivals = spoken.rivals(texts, phrase)
        if len(phrase.options) < 2 and not rivals:
            continue
        start = next((s[1] for s in reversed(spans[: phrase.start]) if s is not None), 0.0)
        end = next((s[0] for s in spans[phrase.end :] if s is not None), float("inf"))
        own = chunk.scores(phrase.options, start, end)
        choice = phrase.options[_heard_best(phrase.options, own)]
        if rivals and max(own) > float("-inf"):
            theirs = chunk.scores(rivals, start, end)
            if max(theirs) > max(own) + _CORRECTION_MARGIN:
                choice = rivals[theirs.index(max(theirs))]
        chosen[index] = _each_zero(choice, chunk, start, end)
    return chosen


# A reading that only adds a minor unit to another ("two pounds ten pence"
# over "two pounds ten") wins only by this much: after a louder sentence the
# star states can fit the word to quiet audio that never said it. Measured on
# 300 TTS takes of "N pounds MM", clean and 15 dB below the sentence before:
# it won by 6.7 once when not said, and by 10.5-58.5 in all 15 said.
_UNIT_MARGIN = 8.0


def _heard_best(options: Sequence[str], scores: Sequence[float]) -> int:
    """Index of the reading in `options` that scored best, but one that only
    adds a minor unit to another wins over it only by _UNIT_MARGIN."""
    best = scores.index(max(scores))
    said = [option.rstrip(string.punctuation) for option in options]
    head, _, last = said[best].rpartition(" ")
    if last in spoken.MINOR_UNITS and head in said:
        shorter = said.index(head)
        if scores[best] - scores[shorter] < _UNIT_MARGIN:
            return shorter
    return best


def _each_zero(said: str, chunk: aligner.ChunkAligner, start: float, end: float) -> str:
    """Speakers mix their zeros within one number ("nine zero oh one"): try
    each zero the other ways too, one at a time, punctuation kept. The zero
    already said comes first, so it stays when the audio can't tell."""
    tokens = said.split()
    for slot, token in enumerate(tokens):
        if match := _ZERO.fullmatch(token):
            opening, said_zero, closing = match.groups()
            zeros = [said_zero, *(zero for zero in spoken.ZERO_WORDS if zero != said_zero)]
            ways = [[*tokens[:slot], f"{opening}{zero}{closing}", *tokens[slot + 1 :]] for zero in zeros]
            tokens = ways[chunk.best([" ".join(way) for way in ways], start, end)]
    return " ".join(tokens)


def _speak_numbers(
    words: List[Dict[str, Any]], chunk: Callable[[], Optional[aligner.ChunkAligner]]
) -> Optional[List[Dict[str, Any]]]:
    """One chunk's words with numbers, money and units said out ("$5" -> "five
    dollars"), or None if it has none (PARAKEET_SPOKEN_NUMBERS).

    Each number is a phrase with the words that change how it is said
    (spoken.phrases). The audio, via `chunk()` (called only when a phrase has
    something to decide, as it loads the aligner), picks how it was said
    ("£2.10": "two pounds ten", "two pounds and ten pence", ...) and may, by a
    clear margin, correct a misheard number; without it the first reading is
    used. A phrase shares its time span out by length among its spoken words;
    when the aligner runs next it re-times each of them from the audio.
    """
    texts = [w["word"] for w in words]
    found = _phrases(texts, most=2)  # every reading only if the audio will choose
    if not found:
        return None
    chosen = [phrase.options[0] for phrase in found]
    if any(_undecided(texts, phrase) for phrase in found) and (ear := chunk()) is not None:
        chosen = _choose_readings(texts, _phrases(texts), ear)
    out: List[Dict[str, Any]] = []
    done = 0
    for phrase, text in zip(found, chosen):
        out += words[done : phrase.start]
        if spoken.starts_sentence(texts[phrase.start - 1] if phrase.start else None):
            text = spoken.capitalize(text)
        out += _spread(text.split(), words[phrase.start]["start"], words[phrase.end - 1]["end"])
        done = phrase.end
    return out + words[done:]


def _spread(parts: List[str], start: float, end: float) -> List[Dict[str, Any]]:
    """Words over the span [start, end], each a share by its length."""
    share = (end - start) / sum(len(part) for part in parts)
    out = []
    for position, part in enumerate(parts):
        stop = end if position == len(parts) - 1 else start + share * len(part)
        out.append({"start": start, "end": stop, "word": part})
        start = stop
    return out


def _word_spans(tokens: Sequence[str]) -> List[Tuple[str, int, int]]:
    """A result's BPE pieces as (word, first, last): the indices of the pieces
    each word starts and ends with.

    A piece starting with the word marker ("\u2581" or a plain space, depending
    on export) opens a new word. Parakeet emits the marker as a token of its
    own before digits and currency signs (" was", " ", "\u00a3", "1"...): it
    opens the next piece's word.
    """
    spans: List[Tuple[str, int, int]] = []
    pending_break = False
    for index, token in enumerate(tokens):
        piece = token.replace("\u2581", " ")
        starts_word = pending_break or piece.startswith(" ")
        piece = piece.strip()
        pending_break = starts_word and not piece
        if not piece:
            continue
        if spans and not starts_word:
            word, first, _last = spans[-1]
            spans[-1] = (word + piece, first, index)
        else:
            spans.append((piece, index, index))
    return spans


def _group_words(info: Dict[str, Any]) -> List[Tuple[str, float, float]]:
    """One chunk's BPE pieces (from _extract) as (word, first_ts, last_ts)."""
    timestamps = info["timestamps"]
    return [(word, timestamps[first], timestamps[last]) for word, first, last in _word_spans(info["tokens"])]


# How a result's tokens join into its text. As in onnx_asr, the leading space
# and any space before a non-word character go, but not before an apostrophe:
# a word marker there opens a word ("the '80s", "'cause"); contractions carry
# none ("don't").
_DECODE_SPACE = re.compile(r"\A\s|(\s)(?=\b|')|\s\B")


def _decoded(tokens: Sequence[str]) -> str:
    """The text of `tokens`: onnx_asr's, but for a space before an apostrophe."""
    text = "".join(token.replace("\u2581", " ") for token in tokens)
    return _DECODE_SPACE.sub(lambda match: " " if match.group(1) else "", text)


# Two neighbouring pieces both decode the audio around their cut, and each
# times a word there on its own 80 ms grid, from its own window's start: one
# starting at the cut can be before it in one piece and after it in the other,
# and so kept by both or by neither. The words both heard, this near the cut
# and at most _SEAM_MATCH_SEC apart, are each kept by one piece, decided once
# for both; the rest still go by each piece's own time.
_SEAM_SEC = 1.0
_SEAM_MATCH_SEC = 0.4
_UNSEAMED = (0, math.inf)  # an edge with no seam: every word by its time


def _seam_key(word: str) -> str:
    """A word as two decodes of it compare: "Three," is "three."."""
    return re.sub(r"\W", "", word).casefold()


def _aligned(
    lows: Sequence[Tuple[int, float, str]], highs: Sequence[Tuple[int, float, str]], within: float = _SEAM_MATCH_SEC
) -> Tuple[Tuple[int, int, float, float], ...]:
    """Two decodes' words, each (index, start, _seam_key), put in step: the
    most that are the same word in both, in order and at most `within` s
    apart (of those, the closest in time), as (index, index, start, start)."""
    # steps[a][b]: (matched, -seconds between them, the matches) for lows[a:] and highs[b:]
    steps = [[(0, 0.0, ())] * (len(highs) + 1) for _ in range(len(lows) + 1)]
    for a in reversed(range(len(lows))):
        for b in reversed(range(len(highs))):
            options = [steps[a + 1][b], steps[a][b + 1]]
            (i, at, key), (j, there, other) = lows[a], highs[b]
            if key and key == other and abs(at - there) <= within:
                matched, closeness, pairs = steps[a + 1][b + 1]
                options.append((matched + 1, closeness - abs(at - there), ((i, j, at, there), *pairs)))
            steps[a][b] = max(options)
    return steps[0][0][2]


def _seam(
    left: Sequence[Tuple[str, float]], right: Sequence[Tuple[str, float]], cut: float, reach: float
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Where two neighbouring pieces' words, each (word, start in the audio),
    meet at `cut`, for each piece the (first, stop) of its words that still go
    by their own time: the left piece keeps its words before `first` and none
    from `stop`; the right one none before its `first` and all from its `stop`.
    None if no word within `reach` of the cut is in both.

    The words within `reach` are put in step as the most that are the same
    word in both, in order and at most _SEAM_MATCH_SEC apart (of those, the
    closest in time), so a word said twice in a row is not matched with its
    neighbour. Each matched word goes to one piece: the left one while both
    start it before the cut, as one the left piece starts after it would be
    clamped to the cut, with no length; then the right one. The words between
    the last that goes left and the first that goes right are ones only one
    piece heard, or the two heard differently: each piece keeps those that
    start in its range, as without a seam."""
    lows = [(i, at, _seam_key(word)) for i, (word, at) in enumerate(left) if abs(at - cut) <= reach]
    highs = [(j, at, _seam_key(word)) for j, (word, at) in enumerate(right) if abs(at - cut) <= reach]
    pairs = _aligned(lows, highs)
    if not pairs:
        return None
    lefts = sum(1 for _i, _j, at, there in pairs if max(at, there) < cut)  # in order, so the first ones
    first = (pairs[lefts - 1][0] + 1, pairs[lefts - 1][1] + 1) if lefts else (0, 0)
    stop = pairs[lefts][:2] if lefts < len(pairs) else (math.inf, math.inf)
    return (first[0], stop[0]), (first[1], stop[1])


def _kept_at(
    left: Any, left_window: Tuple[int, int], left_range: Tuple[int, int],
    right: Any, right_window: Tuple[int, int], right_range: Tuple[int, int],
) -> Tuple[set, set]:
    """Which of two neighbouring pieces' word spans _trimmed keeps by their
    cut, `left`'s range's end: those of `left` it keeps before the cut, and
    those of `right` it keeps after it, as indices of _word_spans."""
    cut = left_range[1]
    heard = []
    for result, (origin, _end) in ((left, left_window), (right, right_window)):
        info = _extract(result)
        spans = _word_spans(info["tokens"])
        heard.append([(word, origin / TARGET_SR + info["timestamps"][first]) for word, first, _last in spans])
    reach = min(_SEAM_SEC, (cut - left_range[0]) / TARGET_SR / 2, (right_range[1] - cut) / TARGET_SR / 2)
    seam = None if left_window[1] == cut == right_window[0] else _seam(heard[0], heard[1], cut / TARGET_SR, reach)
    (end_timed, dropped_from), (start_timed, kept_from) = seam or (_UNSEAMED, _UNSEAMED)
    at = cut / TARGET_SR
    lefts = {i for i, (_word, there) in enumerate(heard[0]) if i < end_timed or (i < dropped_from and there < at)}
    rights = {j for j, (_word, there) in enumerate(heard[1]) if j >= kept_from or (j >= start_timed and there >= at)}
    return lefts, rights


def _trimmed(prepared: _PreparedAudio, results: Sequence[Any]) -> List[Any]:
    """Each piece's result cut back to its own range: the words that start in
    it, timed from its start, with its text rebuilt from their tokens as
    onnx_asr builds it. The context either side (plan_chunks) is decoded only
    so that the piece's edge words are not ones Parakeet makes up as its input
    ends (#68); the words in it are the neighbours'. Near a cut with context
    across it, each word both pieces heard is kept by one of them (_seam), so
    each word there is kept once. A piece decoded without context, and with
    no such cut, comes back as it was."""
    ranges, windows = prepared.ranges, prepared.windows
    if windows == ranges:
        return list(results)  # no context: a short clip, or PARAKEET_CHUNK_CONTEXT_SEC=0
    infos = [_extract(result) for result in results]
    spans = [_word_spans(info["tokens"]) for info in infos]
    heard = [
        [(word, window_start / TARGET_SR + info["timestamps"][first]) for word, first, _last in found]
        for (window_start, _window_end), info, found in zip(windows, infos, spans)
    ]
    # Each piece's (first, stop) of the word spans that go by their time, at
    # the seam before it (those before are dropped, those after kept) and the
    # one after it (those before are kept, those after dropped).
    starts = [_UNSEAMED] * len(results)
    stops = [_UNSEAMED] * len(results)
    for index, ((start, cut), (following, following_end)) in enumerate(zip(ranges, ranges[1:])):
        if following != cut or windows[index][1] == cut == windows[index + 1][0]:
            continue  # a long silence cut out between them, or no context across the cut
        # At most half of either range, so a short one's two seams never cross.
        reach = min(_SEAM_SEC, (cut - start) / TARGET_SR / 2, (following_end - cut) / TARGET_SR / 2)
        seam = _seam(heard[index], heard[index + 1], cut / TARGET_SR, reach)
        if seam is not None:
            stops[index], starts[index + 1] = seam
    out: List[Any] = []
    for piece, ((start, end), (window_start, window_end), result, info) in enumerate(
        zip(ranges, windows, results, infos)
    ):
        unseamed = starts[piece] == stops[piece] == _UNSEAMED
        if not info["tokens"] or ((start, end) == (window_start, window_end) and unseamed):
            out.append(result)  # Whisper (no tokens) never gets context: _chunk_bounds
            continue
        tokens, timestamps = info["tokens"], info["timestamps"]
        head = (start - window_start) / TARGET_SR
        tail = (end - window_start) / TARGET_SR if window_end > end else math.inf
        (start_timed, kept_from), (end_timed, dropped_from) = starts[piece], stops[piece]
        kept: List[int] = []
        previous = -1
        for position, (_word, first, last) in enumerate(spans[piece]):
            at = timestamps[first]
            after_start = position >= kept_from or (position >= start_timed and head <= at)
            before_end = position < end_timed or (position < dropped_from and at < tail)
            if after_start and before_end:
                kept.extend(range(previous + 1, last + 1))  # with the lone markers before it
            previous = last
        out.append(
            SimpleNamespace(
                text=_decoded([tokens[index] for index in kept]),
                tokens=[tokens[index] for index in kept],
                timestamps=[max(0.0, timestamps[index] - head) for index in kept],
            )
        )
    return out


def _stitch(
    prepared: _PreparedAudio,
    results: Sequence[Any],
    *,
    align: bool = False,
    speak: bool = False,
    language: Optional[str] = None,
    aligner_choice: Optional[Tuple[str, str]] = None,
    retime_words: bool = False,
    kept: Optional[Sequence[Any]] = None,
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Chunk results -> (text, segments, words); words None when a text-only
    (Whisper) chunk was to be aligned and could not be. `kept` is the results
    already cut to their ranges (_trimmed), if the caller has them.

    `align` re-times words with the request's aligner (`aligner_choice`, its
    name and quantization); `speak` says numbers out (PARAKEET_SPOKEN_NUMBERS),
    hearing which reading was said through that aligner if there is one (the
    request's, else PARAKEET_SPOKEN_NUMBERS_ALIGNER: _hears_with). Either
    may run the aligner's model: call it through _stitch_request, which keeps
    that off the event loop. `retime_words` moves the words of each chunk the
    aligner did not re-time out of the pauses they slipped into (retime.py).
    """
    if len(results) != len(prepared.ranges):
        raise RuntimeError(
            f"inference returned {len(results)} results for "
            f"{len(prepared.ranges)} chunks"
        )
    results = _trimmed(prepared, results) if kept is None else kept

    segments: List[Dict[str, Any]] = []
    words: List[Dict[str, Any]] = []
    untimed = False
    gaps = gap_ends = None
    if retime_words and prepared.waveform is not None:
        gaps = retime.pauses(prepared.waveform)
        gap_ends = [end for _start, end in gaps]
    for (start_sample, end_sample), window, piece, result in zip(
        prepared.ranges, prepared.windows, prepared.pieces, results
    ):
        # The aligner hears the range's own audio, as its words were trimmed to.
        chunk_wav = piece
        if window != (start_sample, end_sample):
            chunk_wav = piece[start_sample - window[0] : end_sample - window[0]]
        chunk_start = start_sample / TARGET_SR
        chunk_end = min(prepared.duration, end_sample / TARGET_SR)
        info = _extract(result)
        if not info["text"]:
            continue

        timestamps = info["timestamps"]
        segment_start = chunk_start
        if timestamps:
            segment_start = min(chunk_end, max(chunk_start, chunk_start + timestamps[0]))
        segment_end = max(segment_start, chunk_end)
        if timestamps:
            segment_end = min(
                segment_end, max(segment_start, chunk_start + timestamps[-1] + _WORD_TAIL_SEC)
            )
        segments.append(
            {
                "start": segment_start,
                "end": segment_end,
                "segment": info["text"],
            }
        )

        grouped = _group_words(info)
        chunk_words: List[Dict[str, Any]] = []
        for index, (word, first_ts, last_ts) in enumerate(grouped):
            word_start = min(chunk_end, max(chunk_start, chunk_start + first_ts))
            if index + 1 < len(grouped):
                next_start = chunk_start + grouped[index + 1][1]
            else:
                next_start = chunk_end
            # The model only reports token start times, so bound the end by the
            # last token's start plus the model's maximum token duration rather
            # than letting a word absorb the silence before the next word.
            word_end = min(next_start, chunk_start + last_ts + _WORD_TAIL_SEC)
            word_end = min(chunk_end, max(word_start, word_end))
            chunk_words.append({"start": word_start, "end": word_end, "word": word})

        heard: List[Optional[aligner.ChunkAligner]] = []

        def chunk(wav: Any = chunk_wav) -> Optional[aligner.ChunkAligner]:
            """The chunk's aligner, made on first use (it loads the model) and shared."""
            if not heard:
                heard.append(aligner.for_chunk(wav, language, *aligner_choice) if aligner_choice else None)
            return heard[0]

        said = None
        if speak:
            try:
                # Whisper has text only: say its numbers out from that text's words.
                said = _speak_numbers(
                    chunk_words or _spread(info["text"].split(), chunk_start, chunk_end), chunk
                )
            except Exception:  # it refines a finished transcript: never a 500 for it
                logger.exception("spoken numbers failed; keeping the model's text")
        if said is not None:
            # Text and words are rewritten together so they always agree; a
            # text-only chunk's words come from its text below.
            segments[-1]["segment"] = info["text"] = _clean_text(" ".join(w["word"] for w in said))
            if chunk_words:
                chunk_words = said

        # A text-only result (Whisper) has no tokens, so no word spans exist to
        # align. When alignment will run, split the transcript into words with
        # placeholder spans for the aligner to re-time from the audio; they are
        # kept only if it does, never returned as word times of their own.
        placeholders = align and not chunk_words and bool(info["text"])
        if placeholders:
            chunk_words = _spread(info["text"].split(), chunk_start, chunk_end)

        spans = None
        if align and chunk_words and (timer := chunk()) is not None:
            spans = timer.spans([w["word"] for w in chunk_words])
        if placeholders and not any(spans or ()):
            untimed = True  # no aligner, no language, or nothing placed
        elif spans:
            _apply_alignment(chunk_words, spans, chunk_start, chunk_end)
            _cover(segments[-1], chunk_words)
        elif gaps is not None and chunk_words and not placeholders:
            chunk_words = retime.retime(
                chunk_words, retime.within(gaps, gap_ends, chunk_start, chunk_end), chunk_start, chunk_end
            )
            _cover(segments[-1], chunk_words)
        words.extend(chunk_words)

    full_text = _clean_text(" ".join(item["segment"] for item in segments))
    # Whisper's word times come only from the aligner: none rather than some.
    return full_text, segments, None if untimed else words


def _cover(segment: Dict[str, Any], words: List[Dict[str, Any]]) -> None:
    """Segment bounds came from the model's estimates; keep them covering its
    re-timed words, so a cue never ends before its last word."""
    segment["start"] = min(segment["start"], words[0]["start"])
    segment["end"] = max(segment["end"], words[-1]["end"])


def _needs_aligner(
    results: Sequence[Any],
    *,
    align: bool = False,
    speak: bool = False,
    aligner_choice: Optional[Tuple[str, str]] = None,
) -> bool:
    """Whether _stitch, with these flags, runs the aligner's model: for word
    times, or to hear how a number was said (a phrase with something to
    decide). The same words and phrases as _stitch's, so they agree; two
    readings of a phrase are enough to know it has a choice."""
    if align:
        return True
    if not (speak and aligner_choice):
        return False  # for_chunk answers None without loading anything
    try:
        for result in results:
            info = _extract(result)
            # Whisper has text only: its words are read from that text, as in _stitch.
            texts = [word for word, _first, _last in _group_words(info)] or info["text"].split()
            if any(_undecided(texts, phrase) for phrase in _phrases(texts, most=2)):
                return True
    except Exception:  # can't tell: _stitch will log it and keep Parakeet's text
        return True
    return False


async def _stitch_request(
    request: Request, prepared: _PreparedAudio, results: Sequence[Any], **flags: Any
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """_stitch(prepared, results, **flags), off the event loop unless it is
    plain text work (no word times, no digit to say, nothing to re-time) on a
    clip's one piece.

    Long audio's pieces are thousands of tokens to trim and join: plain text
    from them, saying numbers (which reads their readings back through
    number_parse), and deciding whether the aligner's model is needed run on
    the audio pool. With the model (a second ONNX model over the audio) it runs
    on the one-worker align pool, off the audio pool so it never holds up other
    requests' decoding; only those requests queue behind other alignment."""
    says_numbers = flags.get("speak") and any(
        char.isdigit() for result in results for char in str(getattr(result, "text", result))
    )
    loop, state = asyncio.get_running_loop(), request.app.state
    if not (flags.get("align") or says_numbers or flags.get("retime_words")):
        stitch = functools.partial(_stitch, prepared, results, **flags)
        return stitch() if len(results) < 2 else await loop.run_in_executor(state.audio_pool, stitch)

    def needs_aligner() -> Tuple[List[Any], bool]:
        """The words _stitch keeps (_trimmed), for it too, and _needs_aligner over them."""
        kept = _trimmed(prepared, results)
        return kept, _needs_aligner(kept, speak=flags.get("speak", False), aligner_choice=flags.get("aligner_choice"))

    kept, needs = None, bool(flags.get("align"))
    if says_numbers and not needs:
        kept, needs = await loop.run_in_executor(state.audio_pool, needs_aligner)
    stitch = functools.partial(_stitch, prepared, results, kept=kept, **flags)
    return await loop.run_in_executor(state.align_pool if needs else state.audio_pool, stitch)


async def _infer(request: Request, pieces: List[Any], model_key: str):
    worker = request.app.state.worker
    if worker is None or not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Model is not ready")
    try:
        return await worker.submit_many(pieces, model_key)
    except ModelLoadError as exc:  # load_model logged it
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Parakeet sometimes stops partway through a window, or skips a stretch of
# it, and returns nothing for tens of seconds of speech, depending on exactly
# where the window starts or ends (#69); a clip short enough to be one piece
# does it too (#77). A piece with this much speech, by VAD, between two of
# its tokens that hold a word character inside its own range has skipped it.
_STALL_SEC = 3.0


def _speech_within(speech: Sequence[Tuple[int, int]], starts: Sequence[int], low: int, high: int) -> int:
    """Samples of VAD speech between `low` and `high` (`starts`: each span's start)."""
    total = 0
    for speech_start, speech_end in speech[max(0, bisect.bisect_right(starts, low) - 1) :]:
        if speech_start >= high:
            break
        total += max(0, min(speech_end, high) - max(speech_start, low))
    return total


def _untimed(prepared: _PreparedAudio, results: Sequence[Any]) -> Dict[int, List[Tuple[int, int]]]:
    """Each piece's stretches of at least _STALL_SEC in its own range with no
    token, in samples: from where the token before ends at the latest
    (_WORD_TAIL_SEC), or the range's start, to the next token, or the range's
    end. Only pieces with one. Only tokens with a word character count: a lone
    "." or "\u2581-" in a skipped stretch hears no speech, so must not split it,
    while each piece of a long word (a number read digit by digit) is speech
    heard."""
    stall, tail = int(_STALL_SEC * TARGET_SR), int(_WORD_TAIL_SEC * TARGET_SR)
    untimed: Dict[int, List[Tuple[int, int]]] = {}
    for index, ((start, end), window, result) in enumerate(zip(prepared.ranges, prepared.windows, results)):
        info = _extract(result)
        heard = sorted(
            window[0] + int(at * TARGET_SR)
            for token, at in zip(info["tokens"], info["timestamps"])
            if re.search(r"\w", token)
        )
        for low, high in zip([window[0]] + [at + tail for at in heard], heard + [window[1]]):
            low, high = max(low, start), min(high, end)
            if high - low >= stall:
                untimed.setdefault(index, []).append((low, high))
    return untimed


def _stalled(prepared: _PreparedAudio, results: Sequence[Any]) -> Dict[int, List[Tuple[int, int]]]:
    """The pieces that skipped at least _STALL_SEC of speech in their own
    range, before their first token, between two, or after their last: each
    with the stretches (_untimed) VAD calls that much speech. A clip short
    enough to be one piece has had no VAD: it runs here, once the piece has
    such a stretch, and keeps what VAD heard (_parts)."""
    untimed = _untimed(prepared, results)
    if not untimed:
        return {}
    if prepared.speech is None:
        prepared.speech = speech_segments(prepared.waveform)
    speech = prepared.speech
    starts, stall = [start for start, _end in speech], int(_STALL_SEC * TARGET_SR)
    skipped: Dict[int, List[Tuple[int, int]]] = {}
    for index, stretches in untimed.items():
        for low, high in stretches:
            if _speech_within(speech, starts, low, high) >= stall:
                skipped.setdefault(index, []).append((low, high))
    return skipped


# A piece decoded again keeps the redo only if it hears at least this many
# words in the speech the first decode skipped, across all its stretches.
# What VAD calls speech may be music, laughter or noise, with no words to find
# (PARAKEET_VAD=volume above all), and Parakeet may make up a word as its
# input ends (#68): one new word there is no sign of a skip.
_REDO_MIN_WORDS = 2


def _words_in(result: Any, origin: int, stretches: Sequence[Tuple[int, int]]) -> int:
    """How many of `result`'s words, decoded from sample `origin`, start in `stretches`."""
    info = _extract(result)
    starts = [origin + int(info["timestamps"][first] * TARGET_SR) for _word, first, _last in _word_spans(info["tokens"])]
    return sum(low <= at < high for at in starts for low, high in stretches)


async def _redo_ranges(
    request: Request, files: Sequence[_PreparedAudio], results: List[Any], model_key: str
) -> List[Any]:
    """`results`, every file's pieces in order, with each piece that decoded
    context (plan_chunks) and skipped speech (_stalled) decoded again as just
    its range, without context, and the redo kept if it hears words where
    the first decode heard none and loses none overall (_REDO_MIN_WORDS). A
    kept piece's window and piece in `files` change to match."""
    if all(prepared.windows == prepared.ranges for prepared in files):
        return results  # nothing decoded context: short audio, or PARAKEET_CHUNK_CONTEXT_SEC=0
    loop, pool = asyncio.get_running_loop(), request.app.state.audio_pool

    def find() -> List[Tuple[int, _PreparedAudio, int, List[Tuple[int, int]]]]:
        """(in results, file, in file, what it skipped) for each piece to redo."""
        found = []
        cursor = 0
        for prepared in files:
            count = len(prepared.pieces)
            if prepared.windows != prepared.ranges:
                stalled = _stalled(prepared, results[cursor : cursor + count])
                found += [
                    (cursor + index, prepared, index, skipped)
                    for index, skipped in stalled.items()
                    if prepared.windows[index] != prepared.ranges[index]
                ]
            cursor += count
        return found

    redo = await loop.run_in_executor(pool, find)
    if not redo:
        return results
    pieces = []
    for _at, prepared, index, _skipped in redo:
        (start, end), (window_start, _window_end) = prepared.ranges[index], prepared.windows[index]
        pieces.append(prepared.pieces[index][start - window_start : end - window_start])
    try:
        again = await _infer(request, pieces, model_key)
    except Exception:  # the first decode stands: never a failed request for a redo
        logger.exception("decoding %d chunks that skipped speech again failed; keeping what they heard", len(redo))
        return results

    def heard() -> List[bool]:
        """Whether each redo hears new words where its piece skipped, and as many in all."""
        tail = int(_WORD_TAIL_SEC * TARGET_SR)
        keep = []
        for (at, prepared, index, skipped), result in zip(redo, again):
            (start, end), window_start = prepared.ranges[index], prepared.windows[index][0]
            # A stretch ends at the first decode's next word, which the redo,
            # on another 80 ms frame grid, may time a frame earlier.
            new = _words_in(result, start, [(low, high - tail) for low, high in skipped])
            before = _words_in(results[at], window_start, [(start, end)])
            keep.append(new >= _REDO_MIN_WORDS and _words_in(result, start, [(start, end)]) >= before)
        return keep

    kept = 0
    for (at, prepared, index, _skipped), piece, result, keep in zip(
        redo, pieces, again, await loop.run_in_executor(pool, heard)
    ):
        if keep:
            results[at] = result
            prepared.pieces[index], prepared.windows[index] = piece, prepared.ranges[index]
            kept += 1
    logger.warning(
        "%d of %d chunks skipped speech; decoded again without context, %d heard words there and were kept",
        len(redo),
        len(results),
        kept,
    )
    return results


# What a piece still skipped is decoded again with this much audio either
# side, within the piece's window: a short window hears what a long one
# skipped (the opening #77 lost in most clips of 70 s or more was heard in
# every clip of 68 s or less tried), and the words either side, which the
# piece heard too, put the redo's words in step with its own (_merged).
_REDO_MARGIN_SEC = 2.0

# Two decodes of the same audio time a word up to a frame or two apart, each
# on its own 80 ms grid. A word a redo starts this close to the start of one
# the piece heard, or among its tokens, and which is not the same word, is
# that speech heard as another word, not a new one; this far past where a
# word the redo did not hear could still be sounding, too (_merged).
_SAME_SPEECH_SEC = 0.2
# A word the piece heard that the redo heard another way may start this much
# sooner in the redo: each decode can time it a frame or two off.
_SOONER_SEC = 0.3

# As its input ends, in about its last _REDO_LATE_SEC, a redo can time a word
# up to about half a second early (#79's review: the real model timed "sign"
# 0.48 s early there). A redo's words are matched with the piece's this far
# apart, and one timed there, or this far before there, just this far before
# a word the piece heard but the redo did not is that word.
_REDO_EARLY_SEC = 0.6
_REDO_LATE_SEC = 1.5

# A piece that heard nothing in all of its window, which would come back the
# same, is decoded again in parts of about this long, cut in pauses, with no
# margin (#116). Of 28 LibriVox clips of 22.6 s, a sentence, a 0.4 s pause and
# a chapter heading, 27 came back empty; in three parts none did, with 90% of
# the words each stretch heard alone. A part that held the end of that
# sentence and any of the heading came back empty too: in halves, and with
# 0.5 s or more past the pause, every time.
_REDO_PART_SEC = 8.0
# A part is decoded only if Silero hears this much speech in it, whatever
# PARAKEET_VAD says: the volume VAD calls noise speech, and Parakeet makes up
# words in short parts of it. Of 52 clips of ESC-50 sounds, 5 gained words
# ("I kill", 18 x "gun"); Silero heard at most 1.6 s of speech in any part of
# them, and 2.29 s or more in each of the 84 parts of the 28 clips above.
_REDO_PART_SPEECH_SEC = 2.0
# A piece that heard nothing and can't be cut in parts (a clip of about
# _REDO_PART_SEC or less, or one VAD hears no pause in) is decoded again with
# this much silence either side, since as it was it would come back the same
# (#121). Parakeet, int8 and fp32 alike, hears nothing in many short clips
# cut mid-speech: in the first 300 s of two LibriVox chapters, 59 of 198
# clips of 4 s and 24 of 196 of 8 s. Of 119 such clips (with Moby Dick's
# first chapter), 81 heard words padded, 69% of those a long decode heard
# there. 0.25 s left more of them empty, 1 s most. In every ESC-50 sound,
# alone and in pairs, padding made up no word; decoding halves too, when the
# padded clip still hears nothing, saved 18 more clips but did (a pig, a door).
# Words it times after the clip's end are made up in the silence put there,
# 3 of 73 clips saved on other chapters, so are dropped (_unpadded).
_REDO_PAD_SEC = 0.5

# How many of the pieces that still skipped speech the log names.
_LOGGED_PIECES = 10


def _redo_windows(window: Tuple[int, int], stretches: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """What to decode again for the stretches a piece decoding `window`
    skipped: each with _REDO_MARGIN_SEC either side, within the window, those
    that then overlap as one. Where one is the whole window, which would come
    back the same, the span of its stretches alone; where that is the whole
    window too, each stretch on its own, with its margins unless they make it
    the whole window: a piece that heard only a short stretch between them
    (#96). None for a lone stretch that is the whole window."""
    margin = int(_REDO_MARGIN_SEC * TARGET_SR)
    whole = tuple(window)

    def margined(stretch: Tuple[int, int]) -> Tuple[int, int]:
        return max(window[0], stretch[0] - margin), min(window[1], stretch[1] + margin)

    joined: List[Tuple[int, int, List[Tuple[int, int]]]] = []  # (start, stop, its stretches)
    for stretch in stretches:
        start, stop = margined(stretch)
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], stop, [*joined[-1][2], stretch])
        else:
            joined.append((start, stop, [stretch]))
    redos = []
    for start, stop, inside in joined:
        choices = [[(start, stop)], [(inside[0][0], inside[-1][1])]]
        if len(inside) > 1:  # each on its own: with two or more, none is the whole window
            choices.append([margined(stretch) if margined(stretch) != whole else stretch for stretch in inside])
        redos += next((spans for spans in choices if whole not in spans), [])
    return redos


def _parts(window: Tuple[int, int], speech: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """`window`, a piece heard nothing in, as stretches of about
    _REDO_PART_SEC: cut in the middle of the pause between two of VAD's
    `speech` spans nearest each even share of it. The window itself where VAD
    heard no pause in it."""
    count = math.ceil((window[1] - window[0]) / (_REDO_PART_SEC * TARGET_SR))
    pauses = [(end + start) // 2 for (_start, end), (start, _end) in zip(speech, speech[1:])]
    pauses = [at for at in pauses if window[0] < at < window[1]]
    if count < 2 or not pauses:
        return [tuple(window)]
    share = (window[1] - window[0]) / count
    cuts = sorted({min(pauses, key=lambda at: abs(at - (window[0] + share * part))) for part in range(1, count)})
    return list(zip([window[0], *cuts], [*cuts, window[1]]))


def _padded(audio: np.ndarray) -> np.ndarray:
    """`audio` with _REDO_PAD_SEC of silence either side."""
    silence = np.zeros(int(_REDO_PAD_SEC * TARGET_SR), dtype=audio.dtype)
    return np.concatenate([silence, audio, silence])


def _unpadded(result: Any, seconds: float) -> Any:
    """`result`, decoded from _padded audio `seconds` long, timed from where
    that audio starts. A token timed in the silence before it is a first word
    timed a frame or two early: at its start. A word that starts in the
    silence after it was made up there ("a little bit of a little bit of a"
    after a clip of Alice): dropped, from there on."""
    info = _extract(result)
    tokens, timestamps = list(info["tokens"]), [max(at - _REDO_PAD_SEC, 0.0) for at in info["timestamps"]]
    late = next((first for _word, first, _last in _word_spans(tokens) if timestamps[first] >= seconds), len(tokens))
    tokens, timestamps = tokens[:late], [min(at, seconds) for at in timestamps[:late]]
    return SimpleNamespace(text=_clean_text(_decoded(tokens)) if tokens else "", tokens=tokens, timestamps=timestamps)


def _appended(result: Any, origin: int, again: Any, start: int, barred: Collection[int] = ()) -> Tuple[Any, List[Tuple[int, int, int]]]:
    """`result`, decoded from sample `origin`, which heard no word, with all
    of `again`'s words, decoded from sample `start`, put in by time, but those
    starting at a sample in `barred`; and each word put in as _merged gives
    it. A part (_parts) ends in a pause, or where the audio does, as the
    piece did: its last word goes in, as the piece's own would have."""
    info, heard = _extract(result), _extract(again)
    shift = (start - origin) / TARGET_SR
    block: List[Tuple[str, float]] = []
    words: List[Tuple[int, int, int]] = []
    after = 0  # the first token after the word before
    for _word, first, last in _word_spans(heard["tokens"]):
        at = start + int(heard["timestamps"][first] * TARGET_SR)
        if at not in barred:
            begin = len(block)
            block += [(heard["tokens"][k], heard["timestamps"][k] + shift) for k in range(after, last + 1)]  # with its lone markers
            words.append((at, begin, len(block)))
        after = last + 1
    if not words:
        return result, []
    tokens, timestamps = info["tokens"], info["timestamps"]
    where = bisect.bisect_right(timestamps, block[0][1])
    out_tokens = [*tokens[:where], *(token for token, _at in block), *tokens[where:]]
    out_times = [*timestamps[:where], *(at for _token, at in block), *timestamps[where:]]
    added = [(at, begin + where, end + where) for at, begin, end in words]
    return SimpleNamespace(text=_decoded(out_tokens), tokens=out_tokens, timestamps=out_times), added


def _merged(
    result: Any,
    origin: int,
    again: Any,
    start: int,
    stop: int,
    stretches: Sequence[Tuple[int, int]],
    own: Tuple[int, int],
    taken: Sequence[Tuple[int, int, str]] = (),
    barred: Collection[int] = (),
) -> Tuple[Any, List[Tuple[int, int, int]]]:
    """`result`, decoded from sample `origin` (its range `own`), with the
    words `again`, decoded from sample `start` to `stop`, heard in
    `stretches` where it heard none put in among its own; and each word put
    in, as where it starts, in samples, and its first and end token in what
    comes back.

    The two decodes' words are put in step as at a cut (_aligned), and the
    redo's that the piece did not hear go in only between the words both
    heard either side of a stretch: the redo's margins are context, where it
    may make up a word as its input ends (#68). Past a cut they go in too,
    for _trimmed to match with the neighbour's. With no word both heard on a
    side, from the piece's last token before the stretch, or up to its next.
    The redo's last word never goes in: it may be the one made up. Each goes
    in by its time, unless it starts where the piece heard a word (held), or
    where a neighbour heard another word at the cut (`taken`: each one's
    first and last token, in samples, and _seam_key). None of those starting
    at a sample in `barred` goes in. The piece's own words all stay."""
    info, heard = _extract(result), _extract(again)
    tokens, timestamps, others = info["tokens"], info["timestamps"], _word_spans(heard["tokens"])
    spans = _word_spans(tokens)
    firsts = [origin + int(timestamps[first] * TARGET_SR) for _word, first, _last in spans]
    lasts = [origin + int(timestamps[_spoken(tokens, first, last)] * TARGET_SR) for _word, first, last in spans]
    theirs = [start + int(heard["timestamps"][first] * TARGET_SR) for _word, first, _last in others]
    keys = [_seam_key(word) for word, _first, _last in others]
    reach, near, tail = (int(sec * TARGET_SR) for sec in (_SEAM_MATCH_SEC, _SAME_SPEECH_SEC, _WORD_TAIL_SEC))
    lows = [
        (i, at / TARGET_SR, _seam_key(word))
        for i, ((word, _first, _last), at) in enumerate(zip(spans, firsts))
        if start - reach <= at < stop + reach
    ]
    highs = [(j, at / TARGET_SR, key) for j, (at, key) in enumerate(zip(theirs, keys))]
    pairs = _aligned(lows, highs, _REDO_EARLY_SEC)
    matched = [j for _i, j, _at, _there in pairs]
    anchors = [firsts[i] for i, _j, _at, _there in pairs]  # in order, as the pairs are

    def held(first: int, last: int, same: bool) -> int:
        """Where the speech of a word heard from `first` to `last` ends, for a
        redo's word starting from just before it: at its last token if the
        redo heard it too (`same`), else as far as that token can reach and a
        frame or two more, as a redo that heard it another way may split it."""
        return max(last, first + near) if same else last + tail + near

    both = {i for i, _j, _at, _there in pairs}
    reaches = list(accumulate((held(first, last, i in both) for i, (first, last) in enumerate(zip(firsts, lasts))), max))
    # The neighbour's words at the cut, put in step with the redo's the same
    # way: _seam pairs those that are the same.
    beside = _aligned([(k, first / TARGET_SR, key) for k, (first, _last, key) in enumerate(taken)], highs, _REDO_EARLY_SEC)
    paired, alike = {j for _k, j, _at, _there in beside}, {k for k, _j, _at, _there in beside}
    # One _seam cannot match, too far from the neighbour's copy, where the
    # neighbour keeps it: that word heard again.
    kept = {j for k, j, at, there in beside if abs(at - there) > _SEAM_MATCH_SEC and not own[0] <= taken[k][0] < own[1]}
    taken = [(first - near, held(first, last, k in alike)) for k, (first, last, _key) in enumerate(taken)]
    zone = [False] * len(others)
    for low, high in stretches:
        prior, later = bisect.bisect_left(anchors, low), bisect.bisect_left(anchors, high)  # pairs before it, and to its end
        if prior:
            first_word = pairs[prior - 1][1] + 1
        elif low == own[0] and start < own[0]:
            first_word = 0  # past a cut
        else:
            first_word = bisect.bisect_left(theirs, low - tail)
        if later < len(pairs):
            stop_word = pairs[later][1]
        elif high == own[1] and stop > own[1]:
            stop_word = len(others)  # past a cut
        else:
            stop_word = bisect.bisect_left(theirs, high)
        zone[first_word:stop_word] = [True] * max(0, stop_word - first_word)
    zone[-1:] = [False]  # the redo's last word, which it may have made up
    zone = [inside and at not in barred for inside, at in zip(zone, theirs)]
    # The redo's words that are speech the piece, or its neighbour, heard as
    # other words: where one of theirs holds it (held), or just before one
    # the redo did not hear, timed early as its input ends; and the second
    # half of any of those the redo split in two.
    ours = set(matched)
    unheard = [at for i, at in enumerate(firsts) if i not in both]
    early, before = int(_REDO_EARLY_SEC * TARGET_SR), int(_SOONER_SEC * TARGET_SR)
    late = stop - early - int(_REDO_LATE_SEC * TARGET_SR)
    same: List[Any] = [None] * len(others)  # the word heard as it, if any
    for j, at in enumerate(theirs):
        if j in ours:
            continue
        if j in kept:
            same[j] = ("kept", j)
            continue
        candidates = bisect.bisect_right(firsts, at + near)
        sooner = next((i for i in range(candidates, bisect.bisect_right(firsts, at + before)) if i not in both), None)
        if candidates and reaches[candidates - 1] >= at:
            same[j] = ("piece", candidates - 1)
        elif sooner is not None:
            same[j] = ("piece", sooner)  # a frame or so sooner than the piece timed a word it heard another way
        elif j not in paired and (k := next((k for k, (low, high) in enumerate(taken) if low <= at <= high), None)) is not None:
            same[j] = ("taken", k)
        elif at >= late and (k := bisect.bisect_right(unheard, at)) < len(unheard) and unheard[k] <= at + early:
            following = j + 1 < len(theirs) and zone[j + 1] and j + 1 not in ours and theirs[j + 1] < unheard[k]
            same[j] = None if following else ("unheard", k)  # the nearest before it that could go in
    # A word of the piece's own, or of the neighbour's past its range, that
    # neither redo word nor _seam accounts for, starting while the redo's
    # word just before it is still being heard: that one heard another way,
    # sooner (as "everyday" for "every day", or "understanding" across a cut).
    ends = [start + int(heard["timestamps"][_spoken(heard["tokens"], first, last)] * TARGET_SR) for _word, first, last in others]
    claimed = {other for other in same if other is not None}
    for other, at in [
        *((("piece", i), at) for i, at in enumerate(firsts) if i not in both and own[0] <= at < own[1]),
        *((("taken", k), low + near) for k, (low, _high) in enumerate(taken) if k not in alike),
    ]:
        if other in claimed or (other[0] == "taken" and own[0] <= at < own[1]):
            continue
        j = bisect.bisect_right(theirs, at) - 1
        if j >= 0 and j not in ours and j not in paired and same[j] is None and at <= ends[j] + tail + near:
            same[j] = other
    halves = [  # a second half: after a first, unless that one follows another heard as the same word
        j > 0 and same[j - 1] is not None and not (j > 1 and same[j - 2] == same[j - 1])
        and j not in ours and theirs[j] - theirs[j - 1] <= reach
        for j in range(len(others))
    ]
    put: Dict[int, List[int]] = {}  # before which of the piece's words: the redo's words that go there
    for j, at in enumerate(theirs):
        side = bisect.bisect_left(matched, j)
        if not zone[j] or j in ours or same[j] is not None or halves[j]:
            continue  # in the redo's margins, heard by both, or heard by the piece as other words
        lowest = pairs[side - 1][0] + 1 if side else 0
        highest = pairs[side][0] if side < len(pairs) else len(spans)
        put.setdefault(min(max(bisect.bisect_right(firsts, at), lowest), highest), []).append(j)
    if not put:
        return result, []
    shift, inserts = (start - origin) / TARGET_SR, {}
    for word, js in put.items():  # the token each word put in goes before
        inserts[spans[word - 1][2] + 1 if word else 0] = js
    out_tokens: List[str] = []
    out_times: List[float] = []
    added: List[Tuple[int, int, int]] = []
    for index in range(len(tokens) + 1):
        if index in inserts:
            # Timed between the piece's tokens either side, so times stay in order.
            before, after = (timestamps[index - 1] if index else 0.0), (timestamps[index] if index < len(tokens) else math.inf)
            for j in inserts[index]:
                begin = len(out_tokens)
                for k in range(others[j - 1][2] + 1 if j else 0, others[j][2] + 1):  # with its lone markers
                    out_tokens.append(heard["tokens"][k])
                    out_times.append(min(max(heard["timestamps"][k] + shift, before), after))
                added.append((theirs[j], begin, len(out_tokens)))
        if index < len(tokens):
            out_tokens.append(tokens[index])
            out_times.append(timestamps[index])
    return SimpleNamespace(text=_decoded(out_tokens), tokens=out_tokens, timestamps=out_times), added


def _spoken(tokens: Sequence[str], first: int, last: int) -> int:
    """The last of a word's tokens, `first` to `last`, with a word character:
    where its speech ends. A "." after it can be timed well after that."""
    return next((index for index in range(last, first, -1) if re.search(r"\w", tokens[index])), first)


def _heard_near(result: Any, origin: int, cut: int) -> List[Tuple[int, int, str]]:
    """The first and last token, in samples, and _seam_key of each of
    `result`'s words, decoded from sample `origin`, that start within
    _SEAM_SEC of `cut`, either side: a neighbour's words at the cut, which
    _seam matches with the piece's only where they are the same."""
    info, reach = _extract(result), int(_SEAM_SEC * TARGET_SR)
    timestamps, near = info["timestamps"], []
    for word, first, last in _word_spans(info["tokens"]):
        at = origin + int(timestamps[first] * TARGET_SR)
        if abs(at - cut) <= reach:
            near.append((at, origin + int(timestamps[_spoken(info["tokens"], first, last)] * TARGET_SR), _seam_key(word)))
    return near


def _lost_at(
    spliced: Sequence[Any],
    base: Any,
    merged: Any,
    put: Sequence[Tuple[int, int, int]],
    window: Tuple[int, int],
    own: Tuple[int, int],
    neighbours: Sequence[Tuple[int, Tuple[int, int], Tuple[int, int], int]],
) -> set:
    """Where each word put in (`put`: where it starts, in samples, and its
    first and end token in `merged`) that costs a word at a cut starts: with
    them, _seam pairs a word the piece put in with a neighbour's and so keeps
    fewer of the neighbour's words, or of the piece's own, than with `base`
    there. Those it may pair (the same word, near enough in time) with one
    on the other side of the cut; or else any it may pair; or else every one
    put in near that cut."""
    spans = _word_spans(_extract(merged)["tokens"])
    added: Dict[int, int] = {}  # the words put in, by position: where each starts
    starts = [first for _word, first, _last in spans]
    for sample, begin, end in put:
        position = bisect.bisect_left(starts, begin)
        if position < len(starts) and starts[position] < end:
            added[position] = sample
    own_words = [position for position in range(len(spans)) if position not in added]  # base's, in order
    lost: set = set()
    for other, their_window, their_range, cut in neighbours:
        if cut == own[0]:
            before = _kept_at(spliced[other], their_window, their_range, base, window, own)
            after = _kept_at(spliced[other], their_window, their_range, merged, window, own)
            theirs_kept, mine_kept = (before[0], after[0]), (before[1], after[1])
        else:
            before = _kept_at(base, window, own, spliced[other], their_window, their_range)
            after = _kept_at(merged, window, own, spliced[other], their_window, their_range)
            theirs_kept, mine_kept = (before[1], after[1]), (before[0], after[0])
        if theirs_kept[0] <= theirs_kept[1] and {own_words[i] for i in mine_kept[0]} <= mine_kept[1]:
            continue
        reach = int(_SEAM_SEC * TARGET_SR)
        info = _extract(spliced[other])
        near = [
            (_seam_key(word), their_window[0] + int(info["timestamps"][first] * TARGET_SR))
            for word, first, _last in _word_spans(info["tokens"])
        ]
        here = {position: sample for position, sample in added.items() if abs(sample - cut) <= reach}
        pairs = [
            (sample, there)
            for position, sample in here.items()
            for key, there in near
            if key == _seam_key(spans[position][0]) and abs(there - sample) <= _SEAM_MATCH_SEC * TARGET_SR
        ]
        across = {sample for sample, there in pairs if (sample < cut) != (there < cut)}  # those _seam moves past the cut
        lost |= across or {sample for sample, _there in pairs} or set(here.values())
    return lost


async def _redo_stretches(
    request: Request, files: Sequence[_PreparedAudio], results: List[Any], model_key: str
) -> List[Any]:
    """`results`, every file's pieces in order, with what each piece still
    skipped (_stalled) decoded again on its own (_redo_windows), and the
    words heard there put in among the piece's own (_merged) where there are
    at least _REDO_MIN_WORDS in its stretches. Finding the stretches (with
    VAD, for a clip of one piece) and putting words in run on the audio pool:
    for hours of audio, that is a scan of every token. If any of it fails,
    what was heard stands."""
    loop, pool = asyncio.get_running_loop(), request.app.state.audio_pool

    def find() -> List[Tuple[int, Tuple[int, int], Tuple[int, int], List[Tuple[int, int]], List[Tuple[int, int, Any, bool]], List[Tuple[int, int, int]], bool]]:
        """(in results, its window, its range, its stretches, each (start,
        stop, audio, whether _padded) to decode, (in results, window, range,
        cut) for each neighbour it meets, and whether it heard nothing, so is
        decoded in parts) for each piece that still skipped speech."""
        found = []
        cursor = 0
        for prepared in files:
            count, ranges, windows = len(prepared.pieces), prepared.ranges, prepared.windows
            for index, stretches in _stalled(prepared, results[cursor : cursor + count]).items():
                window, piece = windows[index], prepared.pieces[index]
                parts = [tuple(stretch) for stretch in stretches] == [tuple(window)]  # heard nothing (#116)
                if parts:
                    split = _parts(window, prepared.speech)
                    stretches = [
                        (a, b)
                        for a, b in split
                        if silero_speech(piece[a - window[0] : b - window[0]]) >= _REDO_PART_SPEECH_SEC * TARGET_SR
                    ]
                    pad = len(split) == 1  # can't be cut in parts: as it was, it would come back the same (#121)
                    audio = [piece[a - window[0] : b - window[0]] for a, b in stretches]
                    redos = [(a, b, _padded(part) if pad else part, pad) for (a, b), part in zip(stretches, audio)]
                else:
                    redos = [(a, b, piece[a - window[0] : b - window[0]], False) for a, b in _redo_windows(window, stretches)]
                neighbours = [
                    (cursor + other, windows[other], ranges[other], cut)
                    for other, cut, side in ((index - 1, ranges[index][0], 1), (index + 1, ranges[index][1], 0))
                    if 0 <= other < count and ranges[other][side] == cut  # not across a silence cut out
                ]
                if redos:
                    found.append((cursor + index, window, ranges[index], stretches, redos, neighbours, parts))
            cursor += count
        return found

    def splice(again: Sequence[Any]) -> Tuple[List[Any], List[int]]:
        """The results with each piece's redos put in, in order, so a piece
        sees what its neighbour before it had put in at their cut; and how
        many words each heard in its stretches."""
        spliced, heard, cursor = list(results), [], 0
        for at, window, own, stretches, redos, neighbours, parts in found:
            taken = [
                word for other, (origin, _end), _range, cut in neighbours for word in _heard_near(spliced[other], origin, cut)
            ]
            mine = [
                _unpadded(result, (stop - start) / TARGET_SR) if padded else result
                for (start, stop, _piece, padded), result in zip(redos, again[cursor : cursor + len(redos)])
            ]
            cursor += len(redos)
            barred: set = set()
            while True:  # until putting words in loses none at a cut, as _seam pairs them
                merged, new, put = results[at], 0, []
                for (start, stop, _piece, _pad), result in zip(redos, mine):
                    inside = [(low, high) for low, high in stretches if start <= low and high <= stop]
                    merged, added = (
                        _appended(merged, window[0], result, start, barred)
                        if parts
                        else _merged(merged, window[0], result, start, stop, inside, own, taken, barred)
                    )
                    for _sample, begin, end in added:  # the words put in before, moved on past these
                        put = [(word, *(i + (end - begin) * (first >= begin) for i in (first, last))) for word, first, last in put]
                    put += added
                    new += sum(low <= sample < high for sample, _begin, _end in added for low, high in inside)
                if new < _REDO_MIN_WORDS:
                    break
                lost = _lost_at(spliced, results[at], merged, put, window, own, neighbours)
                if not lost - barred:
                    break
                barred |= lost
            heard.append(new)
            if new >= _REDO_MIN_WORDS:
                spliced[at] = merged
        return spliced, heard

    try:
        found = await loop.run_in_executor(pool, find)
        if not found:
            return results
        audio = [piece for *_found, redos, _neighbours, _in_parts in found for _start, _stop, piece, _pad in redos]
        again = await _infer(request, audio, model_key)
        spliced, heard = await loop.run_in_executor(pool, splice, again)
    except Exception:  # what was heard stands: never a failed request for a redo
        logger.exception("decoding skipped speech again failed; keeping what was heard")
        return results
    named = [
        ", ".join(f"{low / TARGET_SR:.1f}-{high / TARGET_SR:.1f} s" for low, high in stretches) + f": {count} words"
        for (_at, _window, _own, stretches, _redos, _neighbours, _in_parts), count in zip(found, heard)
    ]
    if len(named) > _LOGGED_PIECES:
        named[_LOGGED_PIECES:] = [f"{len(named) - _LOGGED_PIECES} more"]
    logger.warning(
        "%d of %d chunks still skipped speech; decoded it again on its own in %d pieces of audio, "
        "%d heard words there and had them put in (%s)",
        len(found),
        len(spliced),
        len(audio),
        sum(count >= _REDO_MIN_WORDS for count in heard),
        "; ".join(named),
    )
    return spliced


async def _redo_stalled(
    request: Request, files: Sequence[_PreparedAudio], results: Sequence[Any], model_key: str
) -> List[Any]:
    """`results`, every file's pieces in order, with the speech each piece
    skipped decoded again: first the whole range of a piece that decoded
    context (_redo_ranges), then each stretch still skipped, in any piece, on
    its own (_redo_stretches), which only adds words. A redo that fails
    keeps what was heard."""
    results = list(results)
    if _family(model_key.partition(":")[0]) != "parakeet":
        return results  # Whisper returns no token times to find a skip by
    if all(len(prepared.pieces) <= 1 for prepared in files) and not any(
        _untimed(prepared, [result]) for prepared, result in zip([p for p in files if p.pieces], results)
    ):
        return results  # clips of one piece with no long stretch untimed: no need to wait on the audio pool
    results = await _redo_ranges(request, files, results, model_key)
    return await _redo_stretches(request, files, results, model_key)


# As its input ends, Parakeet can make up a word that was never said (#110):
# a clip ending half a second into the pause after "he muttered" comes back
# "he muttered, and". Where the input ends decides it: the same audio a little
# shorter, or with the pause heard a little longer, hears no "and", while a
# word that was said is heard either way. VAD can't tell the two apart: the
# model times a made-up word inside the speech before the pause as often as
# after it, and times a word that was said after that speech has ended.
# So each piece decoded up to its own range's end (the audio's end, or a long
# silence cut out; past it, _trimmed drops the words anyway) has its last
# words checked: the last _ENDING_SEC of its input or more (_ending) is
# decoded twice again, _ENDING_SHORTER_SEC shorter, and with its last
# _ENDING_LONGER_SEC played again backwards (a pause heard longer, a word
# cut off heard out), and words neither decode hears are dropped
# (_made_up_end).
_ENDING_SEC = 8.0
_ENDING_SHORTER_SEC = 0.2
_ENDING_LONGER_SEC = 0.3
# Only words starting this near the end of a piece's input are checked. Each
# of about 150 made-up words on LibriVox (English, French, German, Spanish;
# v2 and v3) started in the last 0.65 s, the decoder's last 8 frames; real
# words both decodes missed started earlier ("¿Sí?" 0.88 s before the end,
# "Abschnitt 1." 1.65 s; #112's review).
_MADE_UP_SEC = 0.75
# Only an input ending in a pause is checked: its last _PAUSE_END_SEC this far
# under its speech (the 95th percentile of its 20 ms frames). One that ends
# inside a word was heard to its end only as it is: both decodes lose the word
# ("the March Hare" cut in the "e" of "Hare"), as they did on LibriVox at up
# to 9 dB under. A made-up word mostly comes at a quieter end, 13-58 dB under.
_PAUSE_END_SEC = 0.1
_PAUSE_END_DB = 15.0
# Two decodes of a word near the end of their input time it up to about half a
# second apart (_REDO_EARLY_SEC): words this far apart can be the same one.
_MADE_UP_MATCH_SEC = 1.0
# A word a decode of the ending starts this near one the piece heard, but for
# the word before it, is speech there heard another way ("bit" as "bed.",
# "him" as "employee."), not a made-up word: it stays (#112's review).
_SPOKEN_BEFORE_SEC = 0.1
_SPOKEN_AFTER_SEC = 0.15
# The context a word at the start of an ending's audio is given.
_ENDING_LEAD_SEC = 1.0
# Words the decodes of the ending miss stay when, after the word before them,
# the ending holds a pause (_SAID_PAUSE_SEC this far under its speech) and then
# a syllable of their own (_SAID_SYLLABLE_SEC within _SAID_LOUD_DB of it): a
# short word said alone, as "patrão. 4." or "vriendje, Gij." were, 0.3-1 s
# after a 0.3 s pause or more (#112's review). A made-up word sits on the tail
# of the word before or on silence: none of about 150 on LibriVox had one.
_SAID_PAUSE_SEC = 0.25
_SAID_PAUSE_DB = 25.0
_SAID_SYLLABLE_SEC = 0.06
_SAID_LOUD_DB = 15.0


def _ending(prepared: _PreparedAudio, index: int, result: Any) -> Optional[Tuple[int, Any, List[Any]]]:
    """Where piece `index`'s ending starts (a sample in the file), its 20 ms
    frames' loudness over its speech's (their 95th percentile), and its two
    decodes' audio (_ENDING_SEC): None if it has no word to check, or does
    not end in a pause."""
    (_start, end), (window_start, window_end) = prepared.ranges[index], prepared.windows[index]
    if window_end != end:
        return None
    info = _extract(result)
    spans = _word_spans(info["tokens"])
    if len(spans) < 2:
        return None  # nothing heard before it to show a decode heard the same speech
    starts = [window_start + int(info["timestamps"][first] * TARGET_SR) for _word, first, _last in spans]
    if starts[-1] < window_end - int(_MADE_UP_SEC * TARGET_SR):
        return None
    # From _ENDING_SEC before the end, or sooner to hear the word before
    # the checked ones with some lead-in.
    checked = next(i for i, at in enumerate(starts) if at >= window_end - int(_MADE_UP_SEC * TARGET_SR))
    anchor = starts[max(0, checked - 1)]
    begin = max(
        window_start,
        window_end - int(2 * _ENDING_SEC * TARGET_SR),  # an anchor before that is no help: none is dropped
        min(window_end - int(_ENDING_SEC * TARGET_SR), anchor - int(_ENDING_LEAD_SEC * TARGET_SR)),
    )
    piece = prepared.pieces[index]
    audio = piece[begin - window_start :]
    loudness = frame_rms(audio)
    last = max(1, int(_PAUSE_END_SEC * TARGET_SR) // FRAME)
    if loudness.size < last or loudness[-last:].max() > np.percentile(loudness, 95) * 10 ** (-_PAUSE_END_DB / 20):
        return None  # it ends inside speech, not in a pause
    if audio.size < 2 * int(_ENDING_SHORTER_SEC * TARGET_SR):
        return None  # too short to hear again shorter: onnx-asr fails on a sample
    shorter = audio[: audio.size - int(_ENDING_SHORTER_SEC * TARGET_SR)]
    longer = np.concatenate([audio, audio[-int(_ENDING_LONGER_SEC * TARGET_SR) :][::-1]])
    return begin, loudness / max(float(np.percentile(loudness, 95)), 1e-12), [shorter, longer]


# A number, however it is written: "3", "III", "three", "3rd", "third".
_NUMBERISH = re.compile(
    r"\d+(?:st|nd|rd|th|s)?|[ivxlc]+|(?:"
    + "|".join(spoken._ONES + spoken._TENS[2:] + sorted(spoken._SCALE_WORDS) + list(spoken._ORDINALS.values()))
    + r")(?:th|s)?"
)


def _heard_in(words: Sequence[Tuple[str, int, int]], word: str, at: int) -> bool:
    """Whether `words` ((word, first sample, last sample) each) hold `word`,
    heard at sample `at`, as one of them was heard within _MADE_UP_MATCH_SEC
    of it (from its first token to its last with a letter or digit, so a
    word heard joined to the one before, "dot org." as "LibriVox.org.", is
    near): the same word; for one of four letters or more, a word like it
    ("Tail." as "TAL", "Lorry" as "Lori,"); it split in two ("rat-hole" as
    "rat hole"); or, for a number, any number ("III" as "three")."""
    target = _seam_key(word)
    if not target:
        return True  # a lone mark: nothing to tell by
    reach = int(_MADE_UP_MATCH_SEC * TARGET_SR)
    near = [_seam_key(other) for other, first, last in words if first - reach <= at <= last + reach]
    numberish = _NUMBERISH.fullmatch(target) is not None
    return target in "".join(near) or any(
        (len(target) >= 4 and len(other) >= 2 and difflib.SequenceMatcher(None, target, other).ratio() >= 0.6)
        or (numberish and _NUMBERISH.fullmatch(other) is not None)
        for other in near
    )


def _spoken_at(words: Sequence[Tuple[str, int, int]], at: int, before: str) -> bool:
    """Whether `words` ((word, first sample, last sample) each) hold a word
    other than `before` starting where one was heard at sample `at`:
    _SPOKEN_BEFORE_SEC before it to _SPOKEN_AFTER_SEC after."""
    low, high = at - int(_SPOKEN_BEFORE_SEC * TARGET_SR), at + int(_SPOKEN_AFTER_SEC * TARGET_SR)
    return any(low <= there <= high and _seam_key(word) != _seam_key(before) for word, there, _last in words)


def _heard_at(info: Dict[str, Any], begin: int, span: Tuple[str, int, int]) -> Tuple[str, int, int]:
    """A word of a decode from sample `begin` (`info`, its _extract) as
    (word, first sample, last sample): its first token's time, and its last
    with a letter or digit."""
    word, first, last = span
    lettered = [index for index in range(first, last + 1) if re.search(r"\w", info["tokens"][index])]
    times = [begin + int(info["timestamps"][index] * TARGET_SR) for index in (first, lettered[-1] if lettered else first)]
    return word, times[0], times[1]


def _said_alone(loudness: Any, frame: int) -> bool:
    """Whether the ending's frames from `frame` on (`loudness`, each over its
    speech's) hold a pause and then a syllable: _SAID_PAUSE_SEC under
    _SAID_PAUSE_DB, and later _SAID_SYLLABLE_SEC within _SAID_LOUD_DB."""
    pause, syllable = int(_SAID_PAUSE_SEC * TARGET_SR) // FRAME, max(1, int(_SAID_SYLLABLE_SEC * TARGET_SR) // FRAME)
    quiet, loud = 10 ** (-_SAID_PAUSE_DB / 20), 10 ** (-_SAID_LOUD_DB / 20)
    still = heard = 0
    for level in loudness[max(0, frame) :]:
        if still >= pause:
            heard = heard + 1 if level > loud else 0
            if heard >= syllable:
                return True
        else:
            still = still + 1 if level < quiet else 0
    return False


def _made_up_end(
    result: Any, window_start: int, window_end: int, begin: int, again: Sequence[Any], loudness: Any = None
) -> Optional[Any]:
    """`result` (decoded from sample `window_start` to `window_end`) without
    the words it made up as its input ended: those starting in its last
    _MADE_UP_SEC after the last word both decodes of its ending (`again`,
    from sample `begin`) heard too, when neither hears them (_heard_in) nor
    any other word starting where they do (_spoken_at); and only when
    both heard the word just before them, so a decode that lost the speech
    (Parakeet can return nothing for a whole clip) is no sign, and the
    ending's audio (`loudness`, its frames from `begin`) has no word said
    alone after it (_said_alone). None if it keeps every word."""
    info = _extract(result)
    tokens, timestamps = info["tokens"], info["timestamps"]
    spans = _word_spans(tokens)
    found = [(word, window_start + int(timestamps[first] * TARGET_SR)) for word, first, _last in spans]
    heard = []
    for decoded in again:
        other = _extract(decoded)
        heard.append([_heard_at(other, begin, span) for span in _word_spans(other["tokens"])])
    latest = window_end - int(_MADE_UP_SEC * TARGET_SR)
    keep = len(found)
    while (
        keep > 1
        and found[keep - 1][1] >= latest
        and not any(_heard_in(words, *found[keep - 1]) for words in heard)
        and not any(_spoken_at(words, found[keep - 1][1], found[keep - 2][0]) for words in heard)
    ):
        keep -= 1
    if keep == len(found) or not all(_heard_in(words, *found[keep - 1]) for words in heard):
        return None
    before = window_start + int(timestamps[spans[keep - 1][2]] * TARGET_SR)  # its last token
    if loudness is not None and _said_alone(loudness, (before - begin) // FRAME):
        return None
    cut = spans[keep][1]  # the first made-up word's first token, and a lone word marker opening it
    while cut > 0 and not tokens[cut - 1].replace("\u2581", " ").strip():
        cut -= 1
    return SimpleNamespace(text=_decoded(tokens[:cut]), tokens=list(tokens[:cut]), timestamps=list(timestamps[:cut]))


async def _drop_made_up_ends(
    request: Request, files: Sequence[_PreparedAudio], results: Sequence[Any], model_key: str
) -> List[Any]:
    """`results`, every file's pieces in order, without the words a piece
    made up as its input ended (_made_up_end). Finding the endings and the
    words to drop run on the audio pool, but for a clip of one piece: for
    hours of audio, that is a scan of every token. If decoding the endings
    again fails, what was heard stands."""
    results = list(results)
    if not CHECK_ENDINGS or _family(model_key.partition(":")[0]) != "parakeet":
        return results  # Whisper returns no token times to find the words by
    loop, pool = asyncio.get_running_loop(), request.app.state.audio_pool

    async def run(work: Callable[..., Any], *args: Any) -> Any:
        return work(*args) if len(results) < 2 else await loop.run_in_executor(pool, work, *args)

    def find() -> List[Tuple[int, Tuple[int, int], int, Any, List[Any]]]:
        """(in results, its window, where its ending starts, its loudness, its two audios) for each piece to check."""
        found, cursor = [], 0
        for prepared in files:
            for index, window in enumerate(prepared.windows):
                ending = _ending(prepared, index, results[cursor + index])
                if ending is not None:
                    found.append((cursor + index, window, *ending))
            cursor += len(prepared.pieces)
        return found

    def drop(again: Sequence[Any]) -> Tuple[List[Any], int]:
        """The results without the made-up words, and how many went."""
        kept, dropped = list(results), 0
        for number, (at, (window_start, window_end), begin, loudness, _audios) in enumerate(found):
            cut = _made_up_end(results[at], window_start, window_end, begin, again[2 * number : 2 * number + 2], loudness)
            if cut is not None:
                dropped += len(_word_spans(_extract(results[at])["tokens"])) - len(_word_spans(cut.tokens))
                kept[at] = cut
        return kept, dropped

    found = await run(find)
    if not found:
        return results
    try:
        again = await _infer(request, [audio for *_found, audios in found for audio in audios], model_key)
    except Exception:  # what was heard stands: never a failed request for a check
        logger.exception("decoding %d pieces' endings again failed; keeping their words", len(found))
        return results
    kept, dropped = await run(drop, again)
    if dropped:
        logger.info("dropped %d words made up where the input ends, in %d of %d pieces checked", dropped, len(found), len(results))
    return kept


# As its input starts at a chapter heading (a piece after a long silence cut
# out does), Parakeet can switch to capitals and Roman numerals, and it can't
# spell every number so: "Chapter twenty-six" came back "CHAPTER XX.",
# "CHAPTER XXIX." and "CHAPTER XXY", or right, as the start or the end of the
# input moved by 10 ms (#115). No place for the cut is safe, and a short input
# seldom does it. So a Roman numeral after a word in capitals is decoded again
# twice, from _NUMERAL_LEAD_SEC before that word and each of _NUMERAL_SEC
# long, and where both hear the same other number, theirs replaces it.
_ROMAN = re.compile(r"[IVXLCDM]+|[IVX]{2,}[A-Z]")
_HEADING = re.compile(r"[^\W\d_a-z]{4,}")
_NUMERAL_LEAD_SEC = 0.4
_NUMERAL_SEC = (6.0, 10.0)
# The most words a chapter's number takes: "one hundred and twenty six".
_NUMERAL_WORDS = 5


def _roman_value(numeral: str) -> int:
    """What a Roman numeral adds up to; 0 for one with another letter in it ("XXY")."""
    digits = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    worth = [digits.get(letter, 0) for letter in numeral]
    if 0 in worth:
        return 0
    return sum(-low if low < high else low for low, high in zip(worth, worth[1:] + [0]))


def _numerals(info: Dict[str, Any]) -> List[int]:
    """Which of a result's words (_word_spans of `info`, its _extract) are
    Roman numerals after a word in capitals."""
    if not any(_ROMAN.match(token.strip("\u2581 ")) for token in info["tokens"]):
        return []
    words = [re.sub(r"\W", "", word) for word, _first, _last in _word_spans(info["tokens"])]
    return [
        index
        for index in range(1, len(words))
        if _ROMAN.fullmatch(words[index]) and _HEADING.fullmatch(words[index - 1])
    ]


def _number_after(info: Dict[str, Any], heading: str, at: float) -> Optional[Tuple[int, int, int]]:
    """The number a decode (`info`, its _extract) heard right after
    `heading`, a word it heard within _MADE_UP_MATCH_SEC of `at` s: its
    value, and its first and last token. None if it heard no number there,
    or one in Roman numerals again."""
    spans = _word_spans(info["tokens"])
    near = [
        index
        for index, (word, first, _last) in enumerate(spans)
        if _seam_key(word) == _seam_key(heading) and abs(info["timestamps"][first] - at) <= _MADE_UP_MATCH_SEC
    ]
    if not near:
        return None
    start = min(near, key=lambda index: abs(info["timestamps"][spans[index][1]] - at)) + 1
    heard = None
    for stop in range(start, min(len(spans), start + _NUMERAL_WORDS)):
        said = " ".join(word for word, _first, _last in spans[start : stop + 1])
        if number_parse.values(spans[stop][0]) == {()}:  # no number in it, nor in "XX" or "I"
            if heard is not None and _seam_key(spans[stop][0]) == "and":
                continue  # "one hundred and six": the next word says whether it is the number's
            break
        read = [value[0].number for value in number_parse.values(said) if len(value) == 1]
        whole = [int(number) for number in read if number % 1 == 0]
        if not whole:
            break
        heard = (max(whole), spans[start][1], spans[stop][2])
        if re.search(r"[^\w\s]$", spans[stop][0]):
            break  # "Chapter five. Two towers"
    return heard


def _numbered(result: Any, word: int, again: Sequence[Any], shift: float) -> Optional[Any]:
    """`result` with its word `word`, a Roman numeral, as the number all of
    `again` heard there (decoded from `shift` s after it), or None: they
    don't agree, or agree with the numeral."""
    info = _extract(result)
    spans = _word_spans(info["tokens"])
    heading, opens, _closes = spans[word - 1]
    others = [_extract(other) for other in again]
    heard = [_number_after(other, heading, info["timestamps"][opens] - shift) for other in others]
    if None in heard or len({value for value, _first, _last in heard}) > 1:
        return None
    if heard[0][0] == _roman_value(re.sub(r"\W", "", spans[word][0])):
        return None
    _value, first, last = heard[0]
    begin, end = spans[word - 1][2] + 1, spans[word][2] + 1  # with a lone word marker before it
    tokens, timestamps = info["tokens"], info["timestamps"]
    earliest, latest = timestamps[begin - 1], timestamps[end] if end < len(tokens) else math.inf
    said = others[0]["tokens"][first : last + 1]
    if not said[0].replace("\u2581", " ").startswith(" "):
        said = ["\u2581" + said[0], *said[1:]]  # its marker was a token of its own
    times = [min(max(at + shift, earliest), latest) for at in others[0]["timestamps"][first : last + 1]]
    out = [*tokens[:begin], *said, *tokens[end:]]
    return SimpleNamespace(text=_decoded(out), tokens=out, timestamps=[*timestamps[:begin], *times, *timestamps[end:]])


async def _hear_numerals(
    request: Request, files: Sequence[_PreparedAudio], results: Sequence[Any], model_key: str
) -> List[Any]:
    """`results`, every file's pieces in order, with each chapter number
    Parakeet wrote wrong in Roman numerals as it was said (_numbered). Only
    the number changes. If decoding them again fails, what was heard stands."""
    results = list(results)
    if _family(model_key.partition(":")[0]) != "parakeet":
        return results  # Whisper returns no token times to find the number by
    loop, pool = asyncio.get_running_loop(), request.app.state.audio_pool

    async def run(work: Callable[..., Any], *args: Any) -> Any:
        return work(*args) if len(results) < 2 else await loop.run_in_executor(pool, work, *args)

    def find() -> List[Tuple[int, int, float, List[Any]]]:
        """(in results, its word, where its audio starts in the piece in s, that audio) for each numeral."""
        found = []
        pieces = [piece for prepared in files for piece in prepared.pieces]
        for at, (piece, result) in enumerate(zip(pieces, results)):
            info = _extract(result)
            for word in reversed(_numerals(info)):  # the last first: putting one in moves those after it
                heading = info["timestamps"][_word_spans(info["tokens"])[word - 1][1]]
                begin = max(0, int((heading - _NUMERAL_LEAD_SEC) * TARGET_SR))
                audio = [piece[begin : begin + int(seconds * TARGET_SR)] for seconds in _NUMERAL_SEC]
                found.append((at, word, begin / TARGET_SR, audio))
        return found

    def put(again: Sequence[Any]) -> int:
        changed = 0
        for number, (at, word, shift, audio) in enumerate(found):
            numbered = _numbered(results[at], word, again[len(audio) * number : len(audio) * (number + 1)], shift)
            if numbered is not None:
                results[at], changed = numbered, changed + 1
        return changed

    found = await run(find)
    if not found:
        return results
    try:
        again = await _infer(request, [part for *_found, audio in found for part in audio], model_key)
        changed = await run(put, again)
    except Exception:  # what was heard stands: never a failed request for a check
        logger.exception("decoding %d Roman numerals again failed; keeping them", len(found))
        return results
    if changed:
        logger.info("heard %d of %d numbers in Roman numerals as another number", changed, len(found))
    return results


def _verbose_json(
    language: str,
    duration: float,
    text: str,
    segments: Sequence[Dict[str, Any]],
    words: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """The `verbose_json` response, in OpenAI's shape."""
    return {
        "task": "transcribe",
        "language": language,
        "duration": duration,
        "text": text,
        "segments": [
            {
                "id": index,
                "seek": 0,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["segment"],
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            }
            for index, segment in enumerate(segments)
        ],
        "words": words,
    }


def _ok(model: Any, description: str, example: Any = None) -> Dict[str, Any]:
    """A response for the docs: its schema, and an example to show instead of
    one Swagger UI makes up from the schema ("string", "additionalProp1")."""
    response: Dict[str, Any] = {"model": model, "description": description}
    if example is not None:
        response["content"] = {"application/json": {"example": example}}
    return response


def _error(description: str, example: str) -> Dict[str, Any]:
    """An error response for the docs: `{"detail": example}`."""
    return _ok(ErrorResponse, description, {"detail": example})


def _form_doc(**extra: Any) -> Callable[[Dict[str, Any]], None]:
    """json_schema_extra for an optional form field. A form leaves a field out
    rather than sending null, so drop the null that Swagger UI shows as
    `string | (string | null)`; then add `extra` (an enum, say)."""

    def update(schema: Dict[str, Any]) -> None:
        branches = [branch for branch in schema.get("anyOf", []) if branch.get("type") != "null"]
        if len(branches) == 1:
            del schema["anyOf"]
            schema.update(branches[0])
        schema.update(extra)

    return update


_MODEL_DOC = (
    "The model, e.g. `parakeet-v3`, with a precision after a colon if you like "
    "(`parakeet-v3:fp16`). `GET /v1/models` lists them."
)
_QUANTIZATION_DOC = (
    "The model's precision, instead of a suffix on `model`; if both are sent, they "
    "must agree. `fp32` if neither names one."
)
_SPOKEN_NUMBERS_DOC = (
    "Write numbers, money and units in words, the way they were said (English "
    "only). Defaults to the server's `PARAKEET_SPOKEN_NUMBERS`."
)
_VAD_FILTER_DOC = (
    "Return nothing for audio with no speech in it, instead of the words the model "
    "makes up for silence or noise. Audio short enough to decode whole is decoded "
    "only if Silero hears speech in it, and then whole. Defaults to the server's "
    "`PARAKEET_VAD_FILTER`."
)
_MODEL_ERRORS = {
    503: _error(
        "The service is still starting, or the model could not be loaded "
        "(`detail` names it and why); the next request tries again.",
        "Model is not ready",
    ),
}

_EXAMPLE_TEXT = "The quick brown fox jumps over the lazy dog."
_EXAMPLE_SEGMENTS = [{"start": 0.0, "end": 2.3473125, "segment": _EXAMPLE_TEXT}]
_EXAMPLE_WORDS = [
    {"start": start, "end": end, "word": word}
    for start, end, word in [
        (0.0, 0.16, "The"),
        (0.16, 0.4, "quick"),
        (0.4, 0.72, "brown"),
        (0.72, 1.04, "fox"),
        (1.04, 1.36, "jumps"),
        (1.36, 1.6, "over"),
        (1.6, 1.76, "the"),
        (1.76, 2.0, "lazy"),
        (2.0, 2.3473125, "dog."),
    ]
]
_TRANSCRIPTION_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    200: {
        "model": Union[Transcription, VerboseTranscription],
        "description": "The transcript, in the `response_format` asked for.",
        "content": {
            "application/json": {
                "examples": {
                    "json": {"summary": "json", "value": {"text": _EXAMPLE_TEXT}},
                    "verbose_json": {
                        "summary": "verbose_json, with timestamp_granularities[]=word",
                        "value": _verbose_json("auto", 2.3473125, _EXAMPLE_TEXT, _EXAMPLE_SEGMENTS, _EXAMPLE_WORDS),
                    },
                }
            },
            "text/plain": {"schema": {"type": "string"}, "example": _EXAMPLE_TEXT},
            "application/x-subrip": {"schema": {"type": "string"}, "example": _segments_to_srt(_EXAMPLE_SEGMENTS)},
            "text/vtt": {"schema": {"type": "string"}, "example": _segments_to_vtt(_EXAMPLE_SEGMENTS)},
        },
    },
    400: _error(
        "An unknown model, quantization, response_format, timestamp_granularities, "
        "language or aligner; a language the aligner doesn't align; `aligner_quantization`, "
        "now a suffix on `aligner`; or no file, or an empty one.",
        "language must be an ISO 639-1 code, e.g. 'en'; got 'English'",
    ),
    413: _error(
        "Over a request limit: the file's size, its decoded length, or the chunks it makes.",
        f"File exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
    ),
    415: _error("The audio could not be decoded.", "Audio could not be decoded"),
    **_MODEL_ERRORS,
}
_BATCH_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    200: _ok(
        BatchTranscription,
        "Each file's transcript.",
        {
            "results": [{"filename": "fox.wav", "text": _EXAMPLE_TEXT, "duration": 2.3473125}],
            "batch_size": 1,
        },
    ),
    400: _error(
        "No files, an empty file, an unknown model, quantization or aligner, or "
        "`aligner_quantization`, now a suffix on `aligner`.",
        "No files provided",
    ),
    413: _error(
        "Over a request limit: too many files, too many bytes in all, or a file "
        "too big, too long or making too many chunks.",
        f"Batch contains {MAX_BATCH_FILES + 1} files; limit is {MAX_BATCH_FILES}",
    ),
    415: _error("A file could not be decoded; `detail` names it.", "fox.wav: audio could not be decoded"),
    **_MODEL_ERRORS,
}


_MODEL_CREATED = 1785888000  # catalog introduction (2026-08-05), fixed for stable output


def _model_card(name: str) -> Dict[str, Any]:
    config = MODEL_CONFIGS[name]
    return {
        "id": name,
        "object": "model",
        "created": _MODEL_CREATED,
        # The model's author; each quantization is someone's ONNX export of it.
        "owned_by": "openai" if _family(name) == "whisper" else "nvidia",
        "language": config["languages"],
        "quantizations": list(config["quantizations"]),
        "task": "automatic-speech-recognition",
    }


# Docs examples from the catalog, so they name a model that exists (a catalog
# has at least one; it may have no aligners).
_EXAMPLE_MODEL = next(iter(MODEL_CONFIGS))
_EXAMPLE_MODEL_CARD = _model_card(_EXAMPLE_MODEL)


@router.get(
    "/v1/models",
    tags=["models"],
    summary="List models",
    responses={
        200: _ok(
            ModelList,
            "Every model a request may name.",
            {"object": "list", "data": [_EXAMPLE_MODEL_CARD]},
        )
    },
)
def list_models():
    return {"object": "list", "data": [_model_card(name) for name in MODEL_CONFIGS]}


@router.get(
    "/v1/models/{model_id:path}",
    tags=["models"],
    summary="Retrieve a model",
    responses={
        200: _ok(ModelCard, "The model.", _EXAMPLE_MODEL_CARD),
        404: _error("No such model.", "Model 'parakeet' not found"),
    },
)
def retrieve_model(model_id: str):
    try:
        name = _validate_model(model_id)
    except HTTPException as exc:
        raise HTTPException(
            status_code=404, detail=f"Model {model_id!r} not found"
        ) from exc
    return _model_card(name)


def _aligner_card(name: str) -> Dict[str, Any]:
    config = ALIGNER_CONFIGS[name]
    return {
        "id": name,
        "object": "aligner",
        "created": _MODEL_CREATED,
        "language": list(config["languages"]),
        "quantizations": list(config["quantizations"]),
        "default_quantization": config["default_quantization"],
        "task": "forced-alignment",
    }


_EXAMPLE_ALIGNER = next(iter(ALIGNER_CONFIGS), None)
_EXAMPLE_ALIGNER_CARD = _aligner_card(_EXAMPLE_ALIGNER) if _EXAMPLE_ALIGNER else None


@router.get(
    "/v1/aligners",
    tags=["models"],
    summary="List aligners",
    responses={
        200: _ok(
            AlignerList,
            "Every aligner a request may name.",
            {"object": "list", "data": [_EXAMPLE_ALIGNER_CARD]} if _EXAMPLE_ALIGNER_CARD else None,
        )
    },
)
def list_aligners():
    """The aligners a request may name (`aligner`), as /v1/models lists models."""
    return {"object": "list", "data": [_aligner_card(name) for name in ALIGNER_CONFIGS]}


@router.get(
    "/v1/aligners/{aligner_id:path}",
    tags=["models"],
    summary="Retrieve an aligner",
    responses={
        200: _ok(AlignerCard, "The aligner.", _EXAMPLE_ALIGNER_CARD),
        404: _error("No such aligner.", "Aligner 'wav2vec2' not found"),
    },
)
def retrieve_aligner(aligner_id: str):
    name = aligner_id.strip().lower()
    if name not in ALIGNER_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Aligner {aligner_id!r} not found")
    return _aligner_card(name)


_EXAMPLE_KEY = variant_key(_EXAMPLE_MODEL)
_EXAMPLE_HEALTH = {
    "status": "healthy",
    "ready": True,
    "models": list(MODEL_CONFIGS),
    "aligners": list(ALIGNER_CONFIGS),
    "loaded": [_EXAMPLE_KEY],
    "runtime": {
        _EXAMPLE_KEY: {
            "kind": "model",
            "backend": "cpu",
            "sessions": {
                "asr._encoder": ["CPUExecutionProvider"],
                "asr._decoder_joint": ["CPUExecutionProvider"],
            },
            "fallback_reason": None,
        }
    },
    "cpu": CPU_INFO,
    "failed": [],
}


@router.get(
    "/health",
    tags=["health"],
    summary="Service status",
    responses={200: _ok(Health, "Always 200, ready or not.", _EXAMPLE_HEALTH)},
)
def health(request: Request):
    """Whether the service is ready, which models and aligners are loaded and
    what they run on, the CPU counts it sized its thread pools from, and the
    aligners that failed to load. For a readiness probe, use `/healthz`."""
    ready = bool(getattr(request.app.state, "ready", False))
    aligners = aligner.status()
    return {
        "status": "healthy" if ready else "starting",
        "ready": ready,
        "models": list(MODEL_CONFIGS.keys()),
        "aligners": list(ALIGNER_CONFIGS),
        "loaded": loaded_models() + [key for key, state in aligners.items() if state == "loaded"],
        "runtime": {**runtime_status(), **aligner.runtime_status()},
        "cpu": CPU_INFO,
        "failed": [key for key, state in aligners.items() if state == "failed"],
    }


@router.get("/compare", include_in_schema=False)
def compare_page():
    """The page for comparing models and aligners by ear (PARAKEET_COMPARE_UI):
    a client of the routes here, which runs each row through /v1/audio/transcriptions."""
    if not COMPARE_UI:
        raise HTTPException(status_code=404, detail="Not Found")
    return FileResponse(Path(__file__).with_name("compare.html"), media_type="text/html")


@router.get("/", include_in_schema=False)
@router.get("/transcribe", include_in_schema=False)
def transcribe_page(request: Request):
    """The page for transcribing one file in the browser (PARAKEET_TRANSCRIBE_UI),
    at the root too: a client of the routes here, which sends the file as is to
    /v1/audio/transcriptions. It is given the server's limits, to warn before
    sending a file they would refuse, its defaults and first preloaded model, to
    start its options there, and the other pages this server shows, to link to
    them."""
    if not TRANSCRIBE_UI:
        raise HTTPException(status_code=404, detail="Not Found")
    docs = request.app.docs_url
    settings = {
        # The model to start on: the first preloaded one, so a first visit
        # doesn't load another (the server has no default model).
        "model": variant_key(*PRELOAD_MODELS[0].split(":", 1)) if PRELOAD_MODELS else None,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
        "spoken_numbers": SPOKEN_NUMBERS,
        "vad_filter": VAD_FILTER,
        "retime_words": RETIME_WORDS,
        # Relative, as the page's API calls are, so they work behind a path prefix.
        "links": {
            "docs": docs.lstrip("/") if docs else None,
            "compare": "compare" if COMPARE_UI else None,
        },
    }
    page = Path(__file__).with_name("transcribe.html").read_text(encoding="utf-8")
    return HTMLResponse(page.replace("__SERVER_SETTINGS__", json.dumps(settings)))


@router.get(
    "/healthz",
    tags=["health"],
    summary="Readiness probe",
    responses={200: _ok(Ready, "Ready."), 503: _error("Not ready yet.", "not ready")},
)
def healthz(request: Request):
    """200 once the models in `PARAKEET_PRELOAD_MODELS` are loaded and warmed
    up, 503 until then."""
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="not ready")
    return {"status": "ok"}


def _validate_language(language: Optional[str]) -> None:
    """A request's `language` is a bare ISO 639-1 code, or empty / "auto"
    (the default); anything else is a 400, whether or not it would be used."""
    code = (language or "").strip()
    if code not in ("", "auto") and not LANGUAGE_CODE.fullmatch(code):
        raise HTTPException(
            status_code=400, detail=f"language must be an ISO 639-1 code, e.g. 'en'; got {language!r}"
        )


def _validate_aligner(value: Optional[str]) -> Optional[Tuple[str, str]]:
    """The request's `aligner`, "name" or "name:quantization", as (name,
    quantization), or None if it names none: in the catalog, at one of its
    quantizations (else its default_quantization)."""
    if value is None:
        return None
    name, quantization = _named(value, "aligner")
    normalized = name.strip().lower()
    if normalized not in ALIGNER_CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown aligner {name!r}. Available aligners: {sorted(ALIGNER_CONFIGS)}",
        )
    spec = ALIGNER_CONFIGS[normalized]
    quant = (quantization or spec["default_quantization"]).strip().lower()
    if quant not in spec["quantizations"]:
        raise HTTPException(
            status_code=400,
            detail=f"Aligner {normalized!r} has no {quant!r} quantization. Available: {list(spec['quantizations'])}",
        )
    return normalized, quant


def _validate_aligner_language(name: str, language: Optional[str]) -> None:
    """For a word request: the aligner must align its language, if it has one
    (none, with PARAKEET_ALIGN_DEFAULT_LANGUAGE empty: nothing is aligned)."""
    code = aligner.language_code(language)
    if code and not aligner.aligns(name, language):
        raise HTTPException(
            status_code=400,
            detail=f"Aligner {name!r} does not align {code!r}; it aligns {list(ALIGNER_CONFIGS[name]['languages'])}",
        )


def _transcript_language(model_name: str, language: Optional[str]) -> Optional[str]:
    """The transcript's language, for aligning and saying numbers: an
    English-only model's words are English, whatever `language` says."""
    return "en" if MODEL_CONFIGS[model_name]["languages"] == ["en"] else language


def _retimes(retime_words: Optional[bool]) -> bool:
    """Move word times out of pauses: the request's `retime_words`, else the
    server's PARAKEET_RETIME_WORDS."""
    return RETIME_WORDS if retime_words is None else retime_words


def _filters(vad_filter: Optional[bool]) -> bool:
    """Ask Silero whether a short clip has speech before decoding it: the
    request's `vad_filter`, else the server's PARAKEET_VAD_FILTER."""
    return VAD_FILTER if vad_filter is None else vad_filter


def _speaks(spoken_numbers: Optional[bool], language: Optional[str]) -> bool:
    """Say numbers in words: the request's `spoken_numbers`, else the server's
    PARAKEET_SPOKEN_NUMBERS; English only."""
    wanted = SPOKEN_NUMBERS if spoken_numbers is None else spoken_numbers
    return wanted and aligner.language_code(language) == "en"


def _hears_with(choice: Optional[Tuple[str, str]], speak: bool) -> Optional[Tuple[str, str]]:
    """The aligner for _stitch: the request's, else, to hear how its numbers
    were said, PARAKEET_SPOKEN_NUMBERS_ALIGNER. Only the request's times words."""
    return choice or (SPOKEN_NUMBERS_ALIGNER if speak else None)


async def _plain_granularities(request: Request) -> Optional[List[str]]:
    """`timestamp_granularities` without the brackets OpenAI's SDKs add. Read
    from the form rather than declared with Form(), so the docs show the
    field once."""
    return (await request.form()).getlist("timestamp_granularities") or None


async def _no_aligner_quantization(request: Request) -> None:
    """A 400 for `aligner_quantization`, gone before 2.0.0 but in the `latest`
    images for six days: FastAPI ignores a field it doesn't know, so its
    precision would quietly become the aligner's default. It says what to
    send instead."""
    form = await request.form()
    if "aligner_quantization" in form:
        name = str(form.get("aligner") or "<name>").partition(":")[0].strip()
        raise HTTPException(
            status_code=400,
            detail=f"aligner_quantization is gone: send aligner={name}:{str(form['aligner_quantization']).strip()} instead",
        )


@router.post(
    "/v1/audio/transcriptions",
    tags=["transcription"],
    summary="Transcribe audio",
    responses=_TRANSCRIPTION_RESPONSES,
    dependencies=[Depends(_no_aligner_quantization)],
)
async def transcribe(
    request: Request,
    file: UploadFile = File(..., description="The audio: anything FFmpeg can decode."),
    model: str = Form(..., description=_MODEL_DOC, examples=[_EXAMPLE_MODEL]),
    quantization: Optional[str] = Form(None, description=_QUANTIZATION_DOC, json_schema_extra=_form_doc()),
    response_format: str = Form(
        "json",
        description="`json` is just the text; `verbose_json` adds segments, and words if asked for.",
        json_schema_extra={"enum": list(_ALLOWED_FORMATS)},
    ),
    timestamp_granularities: Optional[List[str]] = Form(
        None,
        alias="timestamp_granularities[]",
        description=(
            "`word` adds `words` to a `verbose_json` response. `segment` changes nothing: "
            "`verbose_json` always has segments. Repeat the field to send both; the name "
            "without `[]` works too."
        ),
        json_schema_extra=_form_doc(items={"type": "string", "enum": sorted(_GRANULARITIES)}),
    ),
    timestamp_granularities_plain: Optional[List[str]] = Depends(_plain_granularities),
    language: Optional[str] = Form(
        None,
        description=(
            "The audio's language as an ISO 639-1 code (`en`), or `auto` (the default). "
            "The model is not told it: it is for aligning words and `spoken_numbers`, "
            "and `verbose_json` echoes it."
        ),
        json_schema_extra=_form_doc(),
    ),
    prompt: Optional[str] = Form(
        None, description="Accepted for OpenAI clients, and ignored.", json_schema_extra=_form_doc()
    ),
    temperature: Optional[float] = Form(
        None, description="Accepted for OpenAI clients, and ignored.", json_schema_extra=_form_doc()
    ),
    spoken_numbers: Optional[bool] = Form(None, description=_SPOKEN_NUMBERS_DOC, json_schema_extra=_form_doc()),
    vad_filter: Optional[bool] = Form(None, description=_VAD_FILTER_DOC, json_schema_extra=_form_doc()),
    aligner_name: Optional[str] = Form(
        None,
        alias="aligner",
        description=(
            "Time the words from the audio with a forced aligner, e.g. `wav2vec2-base-960h`, "
            "with a precision after a colon if you like. `GET /v1/aligners` lists them. "
            "None by default: words keep the model's own times, and Whisper has no words."
        ),
        json_schema_extra=_form_doc(),
    ),
    retime_words: Optional[bool] = Form(
        None,
        description=(
            "Move word times out of pauses, found by loudness. Defaults to the server's "
            "`PARAKEET_RETIME_WORDS`."
        ),
        json_schema_extra=_form_doc(),
    ),
):
    """Transcribe one audio file. OpenAI's SDKs work against it: send
    `quantization`, `spoken_numbers`, `aligner` and `retime_words`, which are this
    server's own, in `extra_body`."""
    del prompt, temperature  # accepted for OpenAI client compatibility
    model, quantization = _named(model, "model", quantization)
    model_name = _validate_model(model)
    model_key = _variant(model_name, quantization)
    family = _family(model_name)
    target_sec, max_sec, min_sec, context_sec = _chunk_bounds(model_name)
    output_format = _validate_format(response_format)
    granularities = set(timestamp_granularities or []) | set(
        timestamp_granularities_plain or []
    )
    if unknown := granularities - _GRANULARITIES:
        raise HTTPException(
            status_code=400,
            detail=f"timestamp_granularities takes {sorted(_GRANULARITIES)}; got {sorted(unknown)}",
        )
    _validate_language(language)
    heard = _transcript_language(model_name, language)
    # Naming an aligner is asking for aligned word times; there is no default.
    choice = _validate_aligner(aligner_name)
    speak = _speaks(spoken_numbers, heard)
    # Word timestamps: Parakeet emits them from its TDT tokens. Whisper returns
    # text only, so its words come purely from forced-aligning the transcript,
    # and only when the request names an aligner and the language is known —
    # never auto-detected for a multilingual Whisper request.
    want_words = output_format == "verbose_json" and "word" in granularities and (
        family == "parakeet"
        or (family == "whisper" and choice is not None and (heard or "").strip() not in ("", "auto"))
    )
    if want_words and choice is not None:
        _validate_aligner_language(choice[0], heard)
    raw = await _read_upload_limited(file)

    started = time.perf_counter()
    prepared = await _prepare_in_pool(
        request, raw, target_sec, max_sec, min_sec, context_sec, _filters(vad_filter),
        _encoder_step(model_name),
    )
    decode_ms = (time.perf_counter() - started) * 1000

    infer_started = time.perf_counter()
    results = await _infer(request, prepared.pieces, model_key)
    results = await _redo_stalled(request, [prepared], results, model_key)
    results = await _hear_numerals(request, [prepared], results, model_key)
    results = await _drop_made_up_ends(request, [prepared], results, model_key)
    infer_ms = (time.perf_counter() - infer_started) * 1000

    stitch_started = time.perf_counter()
    full_text, segments, words = await _stitch_request(
        request,
        prepared,
        results,
        align=want_words and choice is not None,
        speak=speak,
        language=heard,
        aligner_choice=_hears_with(choice, speak),
        retime_words=want_words and _retimes(retime_words),
    )
    stitch_ms = (time.perf_counter() - stitch_started) * 1000

    logger.info(
        "transcribe model=%s dur=%.2fs chunks=%d decode=%.0fms infer=%.0fms "
        "stitch=%.0fms total=%.0fms",
        model_key,
        prepared.duration,
        len(prepared.pieces),
        decode_ms,
        infer_ms,
        stitch_ms,
        (time.perf_counter() - started) * 1000,
    )

    if output_format == "text":
        return PlainTextResponse(full_text)
    if output_format == "srt":
        return Response(_segments_to_srt(segments), media_type="application/x-subrip")
    if output_format == "vtt":
        return Response(_segments_to_vtt(segments), media_type="text/vtt")
    if output_format == "verbose_json":
        return JSONResponse(
            _verbose_json(
                (language or "").strip() or "auto",
                prepared.duration,
                full_text,
                segments,
                words if want_words else None,
            )
        )
    return JSONResponse({"text": full_text})


@router.post(
    "/v1/audio/transcriptions/batch",
    tags=["transcription"],
    summary="Transcribe several files",
    responses=_BATCH_RESPONSES,
    dependencies=[Depends(_no_aligner_quantization)],
)
async def transcribe_batch(
    request: Request,
    files: List[UploadFile] = File(..., description="The audio files: repeat the field for each."),
    model: str = Form(..., description=_MODEL_DOC, examples=[_EXAMPLE_MODEL]),
    quantization: Optional[str] = Form(None, description=_QUANTIZATION_DOC, json_schema_extra=_form_doc()),
    spoken_numbers: Optional[bool] = Form(None, description=_SPOKEN_NUMBERS_DOC, json_schema_extra=_form_doc()),
    vad_filter: Optional[bool] = Form(None, description=_VAD_FILTER_DOC, json_schema_extra=_form_doc()),
    aligner_name: Optional[str] = Form(
        None,
        alias="aligner",
        description=(
            "Only to hear numbers for `spoken_numbers`, instead of the server's "
            "`PARAKEET_SPOKEN_NUMBERS_ALIGNER`: a batch returns no word times."
        ),
        json_schema_extra=_form_doc(),
    ),
):
    """Transcribe several files with one model in one request. Text only: no
    `language`, `response_format` or word times."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Batch contains {len(files)} files; limit is {MAX_BATCH_FILES}",
        )
    model, quantization = _named(model, "model", quantization)
    model_name = _validate_model(model)
    model_key = _variant(model_name, quantization)
    choice = _validate_aligner(aligner_name)  # it only hears numbers here
    target_sec, max_sec, min_sec, context_sec = _chunk_bounds(model_name)
    filenames = [upload.filename or "unnamed" for upload in files]

    raws: List[bytes] = []
    total_bytes = 0
    for upload in files:
        raw = await _read_upload_limited(upload)
        total_bytes += len(raw)
        if total_bytes > MAX_BATCH_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Batch exceeds the {MAX_BATCH_BYTES} byte limit",
            )
        raws.append(raw)

    filters = _filters(vad_filter)
    loop = asyncio.get_running_loop()
    futures = [
        loop.run_in_executor(
            request.app.state.audio_pool,
            _prepare_audio,
            raw,
            target_sec,
            max_sec,
            min_sec,
            context_sec,
            filters,
            _encoder_step(model_name),
        )
        for raw in raws
    ]
    prepared_or_errors = await asyncio.gather(*futures, return_exceptions=True)
    prepared_files: List[_PreparedAudio] = []
    for filename, item in zip(filenames, prepared_or_errors):
        if isinstance(item, _AudioTooLong):
            raise HTTPException(status_code=413, detail=f"{filename}: {item}")
        if isinstance(item, BaseException):
            logger.exception(
                "batch audio preprocessing failed for %s",
                filename,
                exc_info=(type(item), item, item.__traceback__),
            )
            raise HTTPException(
                status_code=415, detail=f"{filename}: audio could not be decoded"
            )
        prepared_files.append(item)

    total_chunks = sum(len(item.pieces) for item in prepared_files)
    if total_chunks > MAX_REQUEST_CHUNKS:
        raise HTTPException(
            status_code=413,
            detail=f"Batch produced {total_chunks} chunks; limit is {MAX_REQUEST_CHUNKS}",
        )

    flattened = [piece for item in prepared_files for piece in item.pieces]
    flat_results = await _infer(request, flattened, model_key)
    flat_results = await _redo_stalled(request, prepared_files, flat_results, model_key)
    flat_results = await _hear_numerals(request, prepared_files, flat_results, model_key)
    flat_results = await _drop_made_up_ends(request, prepared_files, flat_results, model_key)

    # The batch endpoint takes no `language`: the default decides, unless the
    # model is English-only.
    heard = _transcript_language(model_name, None)
    speak = _speaks(spoken_numbers, heard)
    cursor = 0
    response_items = []
    for filename, prepared in zip(filenames, prepared_files):
        count = len(prepared.pieces)
        item_results = flat_results[cursor : cursor + count]
        cursor += count
        text, _segments, _words = await _stitch_request(
            request, prepared, item_results, speak=speak, language=heard, aligner_choice=_hears_with(choice, speak)
        )
        response_items.append(
            {"filename": filename, "text": text, "duration": prepared.duration}
        )

    if cursor != len(flat_results):
        raise RuntimeError("inference result accounting mismatch")
    return {"results": response_items, "batch_size": len(response_items)}


_ALIGNMENT_EXAMPLE_WORDS = [
    {"word": word, "start": start, "end": end, "score": score}
    for word, start, end, score in [
        ("The", 0.04, 0.1, 0.97),
        ("quick", 0.18, 0.36, 1.0),
        ("brown", 0.42, 0.66, 0.99),
        ("fox", 0.72, 0.94, 0.02),  # the audio said something else
        ("jumps", 1.12, 1.36, 0.98),
    ]
]
_ALIGNMENT_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    200: _ok(
        Alignment,
        "Each word's times and score.",
        {
            "aligner": f"{_EXAMPLE_ALIGNER}:{ALIGNER_CONFIGS[_EXAMPLE_ALIGNER]['default_quantization']}",
            "language": "en",
            "duration": 1.5,
            "words": _ALIGNMENT_EXAMPLE_WORDS,
        }
        if _EXAMPLE_ALIGNER
        else None,
    ),
    400: _error(
        "No text, or no file, or an empty one; an unknown aligner or quantization, or a "
        "language it doesn't align; or text it can't align: not in its alphabet, or more "
        "than the audio can hold.",
        "Can't align the text: the audio is too short to hold the text",
    ),
    413: _error(
        "Over a request limit: the file's size, or its decoded length.",
        f"audio duration exceeds the alignment limit {ALIGN_MAX_AUDIO_SECONDS:.1f}s",
    ),
    415: _error("The audio could not be decoded.", "Audio could not be decoded"),
    503: _error(
        "The aligner could not be loaded; a request after 5 minutes tries again.",
        "Aligner 'wav2vec2-base-960h:int8' could not be loaded",
    ),
}


def _decode_for_alignment(raw: bytes) -> Any:
    """The upload's waveform, within the alignment endpoint's length limit."""
    # Decoding stops just past the limit, as for transcription.
    waveform = load_audio(raw, ALIGN_MAX_AUDIO_SECONDS)
    duration = float(waveform.size) / TARGET_SR
    if duration <= 0:
        raise ValueError("decoded audio is empty")
    if duration > ALIGN_MAX_AUDIO_SECONDS:
        raise _AudioTooLong(f"audio duration exceeds the alignment limit {ALIGN_MAX_AUDIO_SECONDS:.1f}s")
    return waveform


def _align_words(
    waveform: Any, words: Sequence[str], language: Optional[str], choice: Tuple[str, str]
) -> Optional[List[Optional[aligner.Timed]]]:
    """(start, end, score) per word from aligner `choice`, or None if it could not load."""
    chunk = aligner.for_chunk(waveform, language, *choice)
    return None if chunk is None else chunk.words(words)


@router.post(
    "/v1/audio/alignments",
    tags=["alignment"],
    summary="Align known text to audio",
    responses=_ALIGNMENT_RESPONSES,
)
async def align(
    request: Request,
    file: UploadFile = File(..., description="The audio: anything FFmpeg can decode."),
    text: str = Form(
        ...,
        description=(
            "What the audio says, in order. Each run of characters between spaces is one "
            "word of the response, punctuation and all."
        ),
    ),
    aligner_name: str = Form(
        ...,
        alias="aligner",
        description=(
            "The forced aligner, e.g. `wav2vec2-base-960h`, with a precision after a colon "
            "if you like. `GET /v1/aligners` lists them."
        ),
        examples=[_EXAMPLE_ALIGNER] if _EXAMPLE_ALIGNER else None,
    ),
    language: Optional[str] = Form(
        None,
        description=(
            "The text's language as an ISO 639-1 code (`en`), or `auto` (the default): "
            "the server's `PARAKEET_ALIGN_DEFAULT_LANGUAGE`."
        ),
        json_schema_extra=_form_doc(),
    ),
):
    """Time each word of a text you already have (lyrics, a script, a book's
    text) from the audio, without transcribing it, so nothing is misheard. A
    forced aligner places every word somewhere, said or not: each word's
    `score` tells one the audio holds from one forced onto it."""
    words = text.split()
    if not words:
        raise HTTPException(status_code=400, detail="No text provided")
    _validate_language(language)
    choice = _validate_aligner(aligner_name)  # a required field: never None
    code = aligner.language_code(language)
    if not code:
        raise HTTPException(
            status_code=400, detail="Send `language`: this server has no default language to align"
        )
    _validate_aligner_language(choice[0], language)
    raw = await _read_upload_limited(file)

    started = time.perf_counter()
    loop, state = asyncio.get_running_loop(), request.app.state
    try:
        waveform = await loop.run_in_executor(state.audio_pool, _decode_for_alignment, raw)
    except _AudioTooLong as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("audio decode failed")
        raise HTTPException(status_code=415, detail="Audio could not be decoded") from exc
    duration = float(waveform.size) / TARGET_SR
    key = f"{choice[0]}:{choice[1]}"
    # The aligner's model runs on the one-worker align pool, as word requests' does.
    try:
        timed = await loop.run_in_executor(state.align_pool, _align_words, waveform, words, language, choice)
    except aligner.AlignmentError as exc:
        raise HTTPException(status_code=400, detail=f"Can't align the text: {exc}") from exc
    if timed is None:
        raise HTTPException(status_code=503, detail=f"Aligner {key!r} could not be loaded")
    logger.info(
        "align aligner=%s dur=%.2fs words=%d total=%.0fms",
        key,
        duration,
        len(words),
        (time.perf_counter() - started) * 1000,
    )
    return {
        "aligner": key,
        "language": code,
        "duration": duration,
        "words": [
            {"word": word, "start": None, "end": None, "score": None}
            if span is None
            else {"word": word, "start": min(duration, span[0]), "end": min(duration, span[1]), "score": span[2]}
            for word, span in zip(words, timed)
        ],
    }
