"""tdt.decode: greedy TDT decoding, plus the words it passes over (#121)."""
from __future__ import annotations

import numpy as np
import pytest

from parakeet_service import tdt

# Ids of a small vocabulary; the blank is last, as in Parakeet's.
VOCAB = [" down", " in", " the", " mister", " Mr", "s", ",", "<blk>"]
DOWN, IN, THE, MISTER, MR, S, COMMA, BLANK = range(len(VOCAB))
WORD_START = np.array([token.startswith(" ") for token in VOCAB])
STEPS = 5


class Model:
    """A joint that reads its scores from a script: for each previous token,
    what each frame says, as {token: chance} with the rest left to the blank,
    and how far it then jumps. `asked` counts frames per call."""

    def __init__(self, script):
        self.script, self.asked = script, []

    def __call__(self, previous, state, frames):
        self.asked.append(len(frames))
        rows = []
        for (frame,) in frames.astype(int):
            chances, step = self.script.get(previous, {}).get(frame, ({}, 1))
            row = np.full(len(VOCAB), 1e-6)
            for token, chance in chances.items():
                row[token] = chance
            row[BLANK] = max(1e-6, 1 - sum(chances.values()))
            steps = np.zeros(STEPS)
            steps[step] = 1
            rows.append(np.concatenate([np.log(row), steps]))
        return np.array(rows, dtype=np.float32), state + 1


def decode(script, length=12):
    said = tdt.decode(
        Model(script), np.arange(length, dtype=np.float32)[:, None], 0,
        blank=BLANK, word_start=WORD_START, max_per_frame=3,
    )
    return [(VOCAB[token].strip(), frame) for token, frame in zip(said.tokens, said.frames)]


def test_says_a_word_the_jump_went_past():
    # After "down" the model jumps 3 frames, over one where "in" is certain.
    script = {
        BLANK: {0: ({DOWN: 0.99}, 3)},
        DOWN: {2: ({IN: 0.99}, 2), 3: ({THE: 0.7}, 2)},
        IN: {4: ({THE: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("in", 2), ("the", 4)]


def test_says_a_word_silence_only_just_beat_in_two_frames():
    # 0.36 and 0.29: under a half in each, over a half (0.55) across both.
    script = {
        BLANK: {0: ({DOWN: 0.99}, 2)},
        DOWN: {2: ({IN: 0.29}, 1), 3: ({IN: 0.36}, 1), 5: ({THE: 0.95}, 2)},
        IN: {5: ({THE: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("in", 3), ("the", 5)]


def test_says_two_words_missed_in_a_row():
    script = {
        BLANK: {0: ({DOWN: 0.99}, 4)},
        DOWN: {2: ({IN: 0.9}, 1), 6: ({MR: 0.9}, 1), 4: ({}, 2)},
        IN: {3: ({THE: 0.9}, 2)},
        THE: {6: ({MR: 0.99}, 1)},
    }
    assert decode(script) == [("down", 0), ("in", 2), ("the", 3), ("Mr", 6)]


def test_leaves_out_a_word_that_was_probably_not_said():
    script = {
        BLANK: {0: ({DOWN: 0.99}, 2)},
        DOWN: {2: ({IN: 0.25}, 1), 3: ({IN: 0.25}, 1), 5: ({THE: 0.95}, 2)},
        IN: {5: ({THE: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("the", 5)]


def test_small_chances_in_a_long_pause_do_not_add_up_to_a_word():
    # 0.1 in each of 9 frames: 0.61 over the pause, 0.34 over any 4 frames.
    script = {
        BLANK: {0: ({DOWN: 0.99}, 1)},
        DOWN: {**{frame: ({IN: 0.1}, 1) for frame in range(1, 10)}, 10: ({THE: 0.99}, 1)},
        IN: {10: ({THE: 0.99}, 1)},
    }
    assert decode(script) == [("down", 0), ("the", 10)]


def test_leaves_out_another_spelling_of_the_next_word():
    # " mister" scored just before " Mr": with it said, " Mr" isn't.
    script = {
        BLANK: {0: ({DOWN: 0.99}, 3)},
        DOWN: {2: ({MISTER: 0.9}, 2), 3: ({MR: 0.7}, 2)},
        MISTER: {5: ({S: 0.6}, 1)},
        MR: {5: ({THE: 0.9}, 1)},
    }
    assert decode(script) == [("down", 0), ("Mr", 3), ("the", 5)]


def test_leaves_out_a_word_that_moves_the_next_one_away():
    script = {
        BLANK: {0: ({DOWN: 0.99}, 3)},
        DOWN: {2: ({IN: 0.9}, 2), 3: ({THE: 0.9}, 2)},
        IN: {8: ({THE: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("the", 3)]


@pytest.mark.parametrize("next_token", [S, COMMA])
def test_says_a_word_passed_over_before_punctuation_or_a_word_ending(next_token):
    # "give it up, sub subs" had only one "sub".
    script = {
        BLANK: {0: ({DOWN: 0.99}, 3)},
        DOWN: {2: ({IN: 0.9}, 1), 3: ({next_token: 0.9}, 2)},
        IN: {3: ({next_token: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("in", 2), (VOCAB[next_token], 3)]


def test_the_next_word_heard_early_is_said_once():
    script = {
        BLANK: {0: ({DOWN: 0.99}, 3)},
        DOWN: {2: ({THE: 0.99}, 2), 3: ({THE: 0.99}, 2)},
    }
    assert decode(script) == [("down", 0), ("the", 3)]


@pytest.mark.parametrize("frame, said", [(4, []), (5, [("in", 5)])])
def test_a_word_is_repeated_only_when_said_again_later(frame, said):
    # Dutch "Heb je je" had a third "je" one frame after the second.
    script = {
        BLANK: {0: ({IN: 0.99}, 1)},
        # The frame before jumps past the repeat.
        IN: {frame - 1: ({}, 2), frame: ({IN: 0.6}, 1), 8: ({THE: 0.99}, 1)},
    }
    assert decode(script) == [("in", 0), *said, ("the", 8)]


def test_says_nothing_before_the_first_word_or_after_the_last():
    script = {
        BLANK: {1: ({IN: 0.45}, 1), 2: ({IN: 0.45}, 1), 4: ({DOWN: 0.99}, 1)},
        DOWN: {6: ({IN: 0.45}, 1), 7: ({IN: 0.45}, 1)},
        IN: {4: ({DOWN: 0.99}, 1)},
    }
    assert decode(script) == [("down", 4)]


def test_stops_listening_to_a_frame_after_max_per_frame_tokens():
    # A step of 0 stays on the frame, which here never runs out of "s".
    script = {BLANK: {0: ({S: 0.99}, 0)}, S: {0: ({S: 0.99}, 0)}}
    assert decode(script) == [("s", 0)] * 3
