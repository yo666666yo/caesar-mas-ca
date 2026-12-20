"""What one model call returned: the decoded text together with the exact tokens that were sampled."""
from __future__ import annotations

from typing import Sequence, Tuple


class Generated(str):
    """The decoded text, usable as a plain string, plus

    token_ids   the sampled tokens, with the end token when (and only when) the model produced it
    stopped     True: the model ended the reply itself; False: it was cut at the length limit

    Training scores `token_ids`, never a re-encoding of the text: decoding drops special tokens, and encoding the
    text again may split it differently from what was sampled.
    """
    token_ids: Tuple[int, ...]
    stopped: bool

    def __new__(cls, text: str, token_ids: Sequence[int], stopped: bool) -> "Generated":
        self = super().__new__(cls, text)
        self.token_ids = tuple(int(t) for t in token_ids)
        self.stopped = bool(stopped)
        return self


def cut_at_stop(row: Sequence[int], eos_ids: Sequence[int]) -> Tuple[Tuple[int, ...], bool]:
    """One row of a padded generate() output -> (sampled tokens, stopped). The first end token is part of the
    sample; everything after it is padding. Without an end token the row was cut at the length limit."""
    stop = set(eos_ids)
    for i, t in enumerate(row):
        if t in stop:
            return tuple(row[:i + 1]), True
    return tuple(row), False


def sampled_tokens(text: str) -> Tuple[int, ...]:
    if not isinstance(text, Generated):
        raise TypeError("training needs the sampled tokens: generate() must return Generated, got {}".format(type(text)))
    return text.token_ids
