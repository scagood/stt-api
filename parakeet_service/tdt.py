"""Parakeet's (TDT) greedy decoding, with a second look at the gaps between tokens.

A TDT model says one token at a time, and with it how many 80 ms frames to jump
before listening again. Greedy decoding can so lose a short word two ways, both
seen on real speech (#121): the jump lands past a frame where the word scored
0.99, or silence beats it by a little in each of a few frames ("after all how
few days": silence 0.64, "how" 0.36). Either way the word before is then timed
right up to the word after.

So once a token is found, the frames between it and the one before are scored
again for a word that was passed over, and it is said if both hold:

* over a few frames in a row it was more likely said than not (MISSED_MIN);
* with it said, the model still comes to the token that was found, at the same
  place, whatever else it says on the way ("myths [of that] elder").
  That keeps this to words that went missing: a frame that scores another
  spelling or another word for what was said ("mister" for "Mr", "will" for
  "would") leads somewhere else.

Until such a word turns up, this decodes exactly as the loop it follows, onnx-asr's
(MIT, Ilya Stupakov). It needs nothing from the rest of the service.
"""
from __future__ import annotations

from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import numpy as np

# How sure the model must be that the word was said, over so many frames in a
# row (the farthest it jumps).
MISSED_MIN = 0.5
_MISSED_FRAMES = 4
# How much later, in frames, the next token may come once the missed word is said.
_NEXT_MOVE_MAX = 2

# (previous token, state, frames [n, features]) -> (scores [n, tokens + steps], new state)
Joint = Callable[[int, Any, np.ndarray], Tuple[np.ndarray, Any]]


class _Said(NamedTuple):
    token: int
    frame: int
    step: int  # frames to jump, as the model scored it
    logprob: float
    state: Any  # to decode the next token from


class Decoded(NamedTuple):
    tokens: List[int]
    frames: List[int]
    logprobs: List[float]


def decode(
    joint: Joint, encoded: np.ndarray, state: Any, *, blank: int, word_start: np.ndarray, max_per_frame: int
) -> Decoded:
    """The tokens said in `encoded` (one row per frame), from `state`.
    `word_start` marks, for each token, whether it opens a word."""
    said: List[_Said] = []
    previous, frame, here = blank, 0, 0  # here: tokens said at `frame` so far
    while True:
        found = _next(joint, encoded, previous, state, frame, blank, len(word_start))
        if found is None:
            break
        if said:
            missed = _missed(joint, encoded, said[-1], found, blank, word_start)
            if missed:
                said += missed[:-1]
                found = missed[-1]
        here = here + 1 if found.frame == frame else 1
        said.append(found)
        previous, state, frame = found.token, found.state, found.frame
        if found.step > 0 or here == max_per_frame:
            frame, here = frame + max(found.step, 1), 0
    return Decoded(*([getattr(s, name) for s in said] for name in ("token", "frame", "logprob")))


def _next(
    joint: Joint, encoded: np.ndarray, previous: int, state: Any, frame: int, blank: int, vocab_size: int
) -> Optional[_Said]:
    """The next token said from `frame` on, or None."""
    while frame < len(encoded):
        scores, after = joint(previous, state, encoded[frame : frame + 1])
        token = int(scores[0, :vocab_size].argmax())
        step = int(scores[0, vocab_size:].argmax())
        if token != blank:
            return _Said(token, frame, step, float(_log_softmax(scores[0, :vocab_size])[token]), after)
        frame += max(step, 1)
    return None


def _missed(
    joint: Joint, encoded: np.ndarray, before: _Said, found: _Said, blank: int, word_start: np.ndarray
) -> List[_Said]:
    """The words passed over between two tokens, then `found` as decoded after
    them; [] where there are none."""
    first = before.frame + 1
    if found.frame <= first:
        return []
    vocab_size = len(word_start)
    scores, _ = joint(before.token, before.state, encoded[first : found.frame])
    chance = np.exp(_log_softmax(scores[:, :vocab_size])) * word_start
    chance[:, found.token] = 0  # heard early, not missed
    chance[:_MISSED_FRAMES, before.token] = 0  # the same sound heard twice, not a repeat
    # Log of the chance it was not said in the frames up to each one, then in
    # the last few of those: over a long pause, small chances would add up.
    unsaid = np.cumsum(np.log1p(-np.minimum(chance, 1 - 1e-6)), axis=0)
    unsaid[_MISSED_FRAMES:] -= unsaid[:-_MISSED_FRAMES].copy()
    likeliest = 1 - np.exp(unsaid.min(axis=0))
    token = int(likeliest.argmax())
    if likeliest[token] < MISSED_MIN:
        return []
    frame = first + int(chance[:, token].argmax())
    scores, after = joint(before.token, before.state, encoded[frame : frame + 1])
    step = int(scores[0, vocab_size:].argmax())
    said = [_Said(token, frame, step, float(_log_softmax(scores[0, :vocab_size])[token]), after)]
    while True:
        last = said[-1]
        following = _next(joint, encoded, last.token, last.state, last.frame + max(last.step, 1), blank, vocab_size)
        if following is None or following.frame > found.frame + _NEXT_MOVE_MAX:
            return []
        said.append(following)
        if following.token == found.token:
            return said


def _log_softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    return scores - np.log(np.exp(scores).sum(axis=-1, keepdims=True))
