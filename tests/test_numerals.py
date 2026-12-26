"""A chapter's number Parakeet writes wrong in Roman numerals (#115), and that only the number changes."""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import UploadFile

from parakeet_service import numerals, routes
from parakeet_service.config import TARGET_SR

# The heading as a piece that starts at it hears it (token, start in s).
WRONG = [("\u2581CHAPTER", 0.0), ("\u2581", 0.72), ("X", 0.72), ("X", 0.8), (".", 0.96), ("\u2581Ly", 1.84), ("sander", 2.0), (".", 2.4)]
SAID = [("\u2581Chapter", 0.08), ("\u2581twenty", 0.72), ("\u2581six", 1.04), (".", 1.2), ("\u2581Lysander", 1.84)]


def _decode(tokens):
    return SimpleNamespace(
        text=routes._decoded([token for token, _at in tokens]),
        tokens=[token for token, _at in tokens],
        timestamps=[at for _token, at in tokens],
    )


def _numbered(numeral):
    """WRONG, with its number as the tokens of `numeral`."""
    return WRONG[:2] + [(letter, 0.72 + 0.04 * i) for i, letter in enumerate(numeral)] + WRONG[4:]


def _file(*seconds):
    """A file of pieces this long, with no context."""
    ranges, start = [], 0
    for length in seconds:
        ranges.append((start, start + int(length * TARGET_SR)))
        start = ranges[-1][1]
    wav = np.arange(start, dtype=np.float32)
    return routes._PreparedAudio(
        waveform=wav, ranges=ranges, windows=list(ranges), speech=None,
        pieces=[wav[a:b] for a, b in ranges], duration=start / TARGET_SR,
    )


class _Worker:
    """Hears `again`'s decodes in turn, and keeps the audio it was given."""

    def __init__(self, *again):
        self.again, self.audio = list(again), []

    async def submit_many(self, pieces, _model_key):
        self.audio += pieces
        heard = [self.again.pop(0) for _piece in pieces]
        if any(isinstance(result, Exception) for result in heard):
            raise next(result for result in heard if isinstance(result, Exception))
        return [_decode(tokens) for tokens in heard]


async def _heard(files, results, worker, model="parakeet-v3:int8"):
    state = SimpleNamespace(worker=worker, ready=True, audio_pool=None)  # None: asyncio's own pool
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    return await routes._hear_numerals(request, files, [_decode(tokens) for tokens in results], model)


@pytest.mark.asyncio
async def test_issue_115_a_number_wrong_in_roman_numerals_is_heard_again():
    worker = _Worker(SAID, SAID)
    [result] = await _heard([_file(54)], [WRONG], worker)
    # Only the number changes: the rest is as the piece heard it.
    assert result.text == "CHAPTER twenty six. Lysander."
    assert routes._group_words(routes._extract(result)) == [
        ("CHAPTER", 0.0, 0.0), ("twenty", 0.72, 0.72), ("six.", 1.04, 1.2), ("Lysander.", 1.84, 2.4)
    ]
    assert [(audio[0] / TARGET_SR, audio.size / TARGET_SR) for audio in worker.audio] == [(0, 6), (0, 10)]


@pytest.mark.asyncio
@pytest.mark.parametrize("numeral", ["XXIX", "XXIV", "XXY", "X"])
async def test_every_wrong_spelling_is_put_right(numeral):
    [result] = await _heard([_file(54)], [_numbered(numeral)], _Worker(SAID, SAID))
    assert result.text == "CHAPTER twenty six. Lysander."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "again",
    [
        [SAID, [*SAID[:2], *SAID[3:]]],  # twenty-six and twenty: which is it?
        [SAID, WRONG],
        [SAID, []],
        [SAID, SAID[1:]],  # the heading not heard, so nothing says the number is its
        [[], []],
        [RuntimeError("no"), SAID],
    ],
    ids=["two numbers", "a numeral again", "nothing in one", "no heading", "nothing", "a failure"],
)
async def test_the_numeral_stays_unless_both_decodes_hear_the_same_number(again):
    [result] = await _heard([_file(54)], [WRONG], _Worker(*again))
    assert result.text == "CHAPTER XX. Lysander."


@pytest.mark.asyncio
async def test_a_numeral_that_is_right_stays_as_it_is_written():
    [result] = await _heard([_file(54)], [_numbered("XXVI")], _Worker(SAID, SAID))
    assert result.text == "CHAPTER XXVI. Lysander."


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Henry VIII was king", "THE XX CLUB", "CHAPTER I have just returned", "Chapter twenty six Lysander", "and I did"])
async def test_words_that_are_no_heading_s_numeral_are_not_decoded_again(text):
    worker = _Worker()
    words = [("\u2581" + word, 0.4 * i) for i, word in enumerate(text.split())]
    [result] = await _heard([_file(54)], [words], worker, "parakeet-v3:int8")
    assert result.text == text and not worker.audio


@pytest.mark.asyncio
@pytest.mark.parametrize("after", ["six", "SIX", "Six,", "five"])
async def test_a_number_the_piece_already_has_after_the_numeral_is_not_put_in_again(after):
    piece = [("\u2581CHAPTER", 0.0), ("\u2581XX", 0.72), ("\u2581" + after, 1.04), ("\u2581Lysander", 1.84)]
    [result] = await _heard([_file(54)], [piece], _Worker(SAID, SAID))
    assert result.text == f"CHAPTER XX {after} Lysander"


@pytest.mark.asyncio
@pytest.mark.parametrize("after", ["Five", "five"])
async def test_a_number_that_opens_the_chapter_leaves_its_own_to_be_put_right(after):
    piece = [("\u2581CHAPTER", 0.0), ("\u2581XX", 0.72), (".", 0.96), ("\u2581" + after, 1.84), ("\u2581men", 2.0)]
    again = [*SAID[:4], ("\u2581Five", 1.84), ("\u2581men", 2.0)]
    [result] = await _heard([_file(54)], [piece], _Worker(again, again))
    assert result.text == f"CHAPTER twenty six. {after} men"


@pytest.mark.asyncio
async def test_a_chapter_opening_with_its_own_number_keeps_every_word():
    # Jane Eyre: "Chapter five. Five o'clock had hardly struck".
    piece = [("\u2581CHAPTER", 0.0), ("\u2581V", 0.6), ("\u2581FIVE", 1.2), ("\u2581O'CLOCK", 1.5)]
    again = [("\u2581CHAPTER", 0.4), ("\u2581five", 1.0), ("\u2581Five", 1.6), ("\u2581o'clock", 1.9)]
    [result] = await _heard([_file(54)], [piece], _Worker(again, again))
    assert result.text == "CHAPTER V FIVE O'CLOCK"


@pytest.mark.asyncio
async def test_capitals_that_only_look_like_a_numeral_stay():
    words = [("\u2581WHAT", 0.0), ("\u2581DID", 0.4), ("\u2581HE", 0.8)]
    lower = [("\u2581What", 0.4), ("\u2581did", 0.8), ("\u2581he", 1.2)]
    [result] = await _heard([_file(54)], [words], _Worker(lower, lower))
    assert result.text == "WHAT DID HE"


@pytest.mark.asyncio
async def test_whisper_is_left_alone():
    worker = _Worker()
    [result] = await _heard([_file(20)], [WRONG], worker, "whisper-small:int8")
    assert result.text == "CHAPTER XX. Lysander." and not worker.audio


@pytest.mark.asyncio
async def test_each_numeral_is_heard_where_it_is_in_its_own_piece_and_file():
    # The second file's second piece has two headings, 12 s into it and 30 s.
    late = [[(token, at + shift) for token, at in WRONG] for shift in (12.0, 30.0)]
    plain = [("\u2581Hello", 0.2)]
    seven = [("\u2581Chapter", 0.4), ("\u25817", 1.1), (".", 1.3)]
    shifted = [(token, at + 0.4) for token, at in SAID]
    worker = _Worker(shifted, shifted, seven, seven)
    results = await _heard([_file(20), _file(10, 50)], [plain, plain, late[0] + late[1]], worker)
    assert [result.text for result in results] == [
        "Hello", "Hello", "CHAPTER twenty six. Lysander. CHAPTER 7. Lysander."
    ]
    # 30 s into the file: its first piece is 10 s long.
    assert [audio[0] / TARGET_SR for audio in worker.audio] == pytest.approx([21.6, 21.6, 39.6, 39.6])
    times = results[2].timestamps
    assert times == sorted(times)


class _ByLength:
    """Hears a short piece as SAID and a longer one as WRONG."""

    async def submit_many(self, pieces, _model_key):
        return [_decode(SAID if piece.size <= max(numerals._CLIP_SEC) * TARGET_SR else WRONG) for piece in pieces]


@pytest.fixture
def request_115(monkeypatch):
    """A request to a server whose every upload is 54 s heard as WRONG."""
    monkeypatch.setattr(routes, "_prepare_audio", lambda *_args: _file(54))
    monkeypatch.setattr(routes, "_redo_stalled", _as_heard)
    with ThreadPoolExecutor(2) as audio, ThreadPoolExecutor(1) as align:
        state = SimpleNamespace(worker=_ByLength(), ready=True, audio_pool=audio, align_pool=align)
        yield SimpleNamespace(app=SimpleNamespace(state=state))


async def _as_heard(_request, _files, results, _model_key):
    return results  # the clips hold no speech for its VAD


@pytest.mark.asyncio
async def test_issue_115_a_transcription_has_the_number_that_was_said(request_115):
    response = await routes.transcribe(
        request=request_115,
        file=UploadFile(io.BytesIO(b"clip"), filename="a.wav"),
        model="parakeet-v3",
        quantization="int8",
        response_format="verbose_json",
        timestamp_granularities=["word"],
        timestamp_granularities_plain=None,
        language=None,
        prompt=None,
        temperature=None,
        spoken_numbers=None,
        aligner_name=None,
        retime_words=None,
        vad_filter=None,
    )
    body = json.loads(response.body)
    assert body["text"] == "CHAPTER twenty six. Lysander."
    assert [word["word"] for word in body["words"]] == body["text"].split()


@pytest.mark.asyncio
async def test_issue_115_a_batch_has_the_number_that_was_said(request_115):
    body = await routes.transcribe_batch(
        request=request_115,
        files=[UploadFile(io.BytesIO(b"clip"), filename=f"{i}.wav") for i in range(2)],
        model="parakeet-v3",
        quantization="int8",
        spoken_numbers=None,
        aligner_name=None,
        vad_filter=None,
    )
    assert [item["text"] for item in body["results"]] == ["CHAPTER twenty six. Lysander."] * 2


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Chapter one hundred and twenty six Lysander", 126),
        ("Chapter one hundred six Lysander", 106),
        ("Chapter one hundred and Lysander", 100),
        ("Chapter five. Two towers", 5),
        ("Chapter 26 Lysander", 26),
        ("Chapter twenty-six and then", 26),
        ("Chapter twenty I was born", 20),
        # It runs on into another number: which words are the chapter's?
        ("Chapter five Five o'clock had struck", None),
        ("Chapter five, Five o'clock had struck", None),
        ("Chapter twenty, six men", None),
        ("Chapter one eighteen oh one", None),
        ("Chapter one 1801", None),
        ("Chapter one oh six", None),
        ("Chapter one o five Does the whale", None),
        ("Chapter twenty hundred", None),
        ("Chapter twenty twenty six", None),
        ("Chapter 26.5 Lysander", None),
        ("Chapter 5th Lysander", None),
        ("Chapter nil Lysander", None),
        ("Chapter one. 1801. I have", 1),
        ("Chapter five. Five o'clock had struck", 5),
        ("Chapter XX Lysander", None),
        ("Chapter Lysander", None),
        ("Chapter", None),
    ],
)
def test_the_number_after_a_heading(text, number):
    tokens = ["\u2581" + word for word in text.split()]
    heard = numerals._number_after(numerals.Heard(tokens, [0.3 * at for at in range(len(tokens))]), "CHAPTER", 0.2)
    assert (heard and heard[0]) == number


@pytest.mark.parametrize(("numeral", "value"), [("I", 1), ("IV", 4), ("XX", 20), ("XXVI", 26), ("XLIX", 49), ("CXII", 112), ("XXY", 0)])
def test_a_numeral_s_value(numeral, value):
    assert numerals._value(numeral) == value
