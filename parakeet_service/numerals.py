"""A chapter's number that Parakeet spelled wrong in Roman numerals (#115).

As its input starts at a chapter heading (a piece after a long silence cut out
does), Parakeet can switch to capitals and Roman numerals, and it can't spell
every number so: "Chapter twenty-six" came back "CHAPTER XX.", "CHAPTER XXIX."
and "CHAPTER XXY", or right, as the start or the end of the input moved by
10 ms. No place for the cut is safe, and a short input seldom does it. So a
Roman numeral after a word in capitals is decoded again twice, as two short
clips (`checks`), and where both hear the same other number, theirs replaces
it (`corrected`). Nothing else changes.

This stands alone: it needs a decode's tokens and their times, the audio they
came from, and number_parse. The caller does the decoding.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, NamedTuple, Optional

from . import number_parse

# A numeral; one Parakeet broke off, "XXY", has another letter at its end.
# Never a lone "I": it can be the word, "CHAPTER I have just returned".
_NUMERAL = re.compile(r"(?!I$)(?:[IVXLCDM]+|[IVX]{2,}[A-Z])")
_HEADING = re.compile(r"[^\W\d_a-z]{4,}")  # a word in capitals
_LEAD_SEC = 0.4  # audio before the heading in a clip
_CLIP_SEC = (6.0, 10.0)  # each clip's length
_NEAR_SEC = 1.0  # the farthest apart two decodes time the same heading
_MOST_WORDS = 5  # in a number: "one hundred and twenty six"
_STOP = re.compile(r"[.:;!?\u2026]\W*$")  # what ends a heading's number: "Chapter five. Two towers"


class Heard(NamedTuple):
    """A decode: its tokens, and when each starts, in s from its audio's start."""

    tokens: Sequence[str]
    times: Sequence[float]


class Check(NamedTuple):
    """A numeral to hear again."""

    piece: int  # which of the pieces it is in
    word: int  # which of that piece's words it is
    start: float  # where its clips start in the piece, in s
    clips: list[Any]  # their samples


class _Word(NamedTuple):
    text: str
    first: int  # its first token, with a word marker that is a token of its own
    spoken: int  # its first token with a letter or sign in it
    last: int


def _words(tokens: Sequence[str]) -> list[_Word]:
    """`tokens` as words: each opens with a word marker ("\u2581", or a space),
    which can be a token of its own."""
    words: list[_Word] = []
    marker = None  # the token of a marker whose word has yet to come
    for at, token in enumerate(tokens):
        plain = token.replace("\u2581", " ")
        text = plain.strip()
        if not text:
            marker = at if marker is None else marker
        elif words and marker is None and not plain.startswith(" "):
            words[-1] = words[-1]._replace(text=words[-1].text + text, last=at)
        else:
            words.append(_Word(text, at if marker is None else marker, at, at))
            marker = None
    return words


def _letters(word: str) -> str:
    return re.sub(r"\W", "", word)


def _value(numeral: str) -> int:
    """What a Roman numeral adds up to; 0 for one with another letter in it."""
    digits = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    worth = [digits.get(letter, 0) for letter in numeral]
    if 0 in worth:
        return 0
    return sum(-low if low < high else low for low, high in zip(worth, worth[1:] + [0]))


def checks(pieces: Sequence[Any], heard: Sequence[Heard], rate: int) -> list[Check]:
    """Each Roman numeral after a word in capitals in what was `heard` in
    `pieces` (samples, `rate` a second), with the clips to decode again."""
    found = []
    for piece, (samples, (tokens, times)) in enumerate(zip(pieces, heard)):
        if not any(_NUMERAL.match(token.strip("\u2581 ")) for token in tokens):
            continue  # nearly every piece
        words = _words(tokens)
        for at in range(1, len(words)):
            heading = words[at - 1]
            if _NUMERAL.fullmatch(_letters(words[at].text)) and _HEADING.fullmatch(_letters(heading.text)):
                begin = max(0, int((times[heading.spoken] - _LEAD_SEC) * rate))
                clips = [samples[begin : begin + int(seconds * rate)] for seconds in _CLIP_SEC]
                found.append(Check(piece, at, begin / rate, clips))
    return found


def _is_number(word: str) -> bool:
    """Whether a word is a number, or a part of one ("hundred", the "o" of "one o five")."""
    return word == "o" or number_parse.values(word) != {()}


def _number_after(heard: Heard, heading: str, at: float) -> Optional[tuple[int, int, int]]:
    """The number `heard` right after `heading`, a word it heard about `at` s
    in: its value, and its first and last token. None if it heard no number
    there, one in Roman numerals again, or one that runs on into another
    ("Chapter five Five o'clock"): which words are the chapter's is a guess."""
    words = _words(heard.tokens)
    near = [
        (abs(heard.times[word.spoken] - at), index)
        for index, word in enumerate(words)
        if _letters(word.text).casefold() == _letters(heading).casefold()
    ]
    if not near or min(near)[0] > _NEAR_SEC:
        return None
    start = min(near)[1] + 1
    parts: list[tuple[str, int]] = []  # and the word each is in: "twenty-six" is two
    for index in range(start, min(len(words), start + _MOST_WORDS + 1)):
        parts += [(part, index) for part in re.findall(r"[^\W_]+", words[index].text.casefold())]
        if _STOP.search(words[index].text):
            break
    read = number_parse.cardinal([part for part, _index in parts])
    if read is None:
        return None
    value, used = read
    if value == 0 or (used < len(parts) and _is_number(parts[used][0])):
        return None
    last = parts[used - 1][1]
    if used < len(parts) and parts[used][1] == last:
        return None  # it ends inside a word: "5th", "26.5"
    if any(re.search(r"[^\w\s-]$", word.text) for word in words[start:last]):
        return None  # "twenty, six" is two
    return int(value), words[start].first, words[last].last


def _replaced(heard: Heard, check: Check, again: Sequence[Heard]) -> Optional[Heard]:
    """`heard` with the numeral of `check` as the number that all of `again`
    heard, or None where they don't agree, or agree with the numeral."""
    words = _words(heard.tokens)
    heading, numeral = words[check.word - 1], words[check.word]
    at = heard.times[heading.spoken] - check.start
    numbers = [_number_after(other, heading.text, at) for other in again]
    if None in numbers or len({value for value, _first, _last in numbers}) != 1:
        return None
    value, first, last = numbers[0]
    if value == _value(_letters(numeral.text)):
        return None
    if check.word + 1 < len(words):  # is the word after the numeral the number's last, said once?
        after = words[check.word + 1].text
        ending = _words(again[0].tokens[first : last + 1])[-1].text
        if _letters(after).casefold() == _letters(ending).casefold():
            return None
        if _is_number(_letters(after).casefold()) and not _STOP.search(numeral.text):
            return None
    end = numeral.last + 1
    earliest = heard.times[numeral.first - 1]
    latest = heard.times[end] if end < len(heard.tokens) else math.inf
    times = [min(max(time + check.start, earliest), latest) for time in again[0].times[first : last + 1]]
    return Heard(
        [*heard.tokens[: numeral.first], *again[0].tokens[first : last + 1], *heard.tokens[end:]],
        [*heard.times[: numeral.first], *times, *heard.times[end:]],
    )


def corrected(heard: Sequence[Heard], found: Sequence[Check], again: Sequence[Heard]) -> dict[int, Heard]:
    """The pieces of `heard` with a number put right, by their index. `again`
    is what was heard in the clips of `found`, all of them, in order."""
    changed: dict[int, Heard] = {}
    clips = len(_CLIP_SEC)
    for at in reversed(range(len(found))):  # the last first: one put in moves the words after it
        check = found[at]
        better = _replaced(changed.get(check.piece, heard[check.piece]), check, again[clips * at : clips * (at + 1)])
        if better is not None:
            changed[check.piece] = better
    return changed
