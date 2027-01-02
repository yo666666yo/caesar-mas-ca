"""What a model saw and wrote, token by token (no torch).

A conversation is kept as one growing list of tokens: the opening prompt, then replies and messages in turn. Every reply is
stored with the tokens that were sampled, never with a re-encoding of its text, and the next message is appended after them.
So the tokens a model is trained on are exactly the tokens it saw and wrote, and a whole conversation, with all its replies
and all the readings along the way, is a single sequence for the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from .plan_format import Form


class Reply(str):
    """The decoded text of one reply, usable as a plain string, plus

    start, end   its place in the conversation: ids[start:end] are the sampled tokens, with the end token when (and only
                 when) the model produced it
    stopped      True: the model ended the reply itself; False: it was cut at the length limit
    """
    start: int
    end: int
    stopped: bool

    def __new__(cls, text: str, start: int, end: int, stopped: bool) -> "Reply":
        self = super().__new__(cls, text)
        self.start, self.end, self.stopped = int(start), int(end), bool(stopped)
        return self

    @property
    def n_tokens(self) -> int:
        return self.end - self.start

    def __getnewargs__(self):           # so that it can be pickled (evaluate.py saves finished batches)
        return str(self), self.start, self.end, self.stopped


@dataclass
class Conversation:
    ids: List[int]
    replies: List[Reply] = field(default_factory=list)
    form: "Optional[Form]" = None       # what the next reply of a Planner has to look like (plan_format.py); None: anything
    review: bool = False                # a Planner whose team does not get on decides here whether to go on (team.py)
    probe: Optional[Dict] = None        # of an evaluation: what the format did to the next reply (plan_format.new_probe)

    def fork(self) -> "Conversation":
        return replace(self, ids=list(self.ids), replies=list(self.replies))


class Template:
    """The pieces of a chat template that a growing conversation is made of, as tokens.

    render(messages, add_generation_prompt) -> str and encode(text) -> tokens come from the tokenizer. The pieces are encoded
    one by one, which gives the same tokens as encoding the whole text because special tokens stand at every joint.
    """

    def __init__(self, render: Callable[[List[Dict], bool], str], encode: Callable[[str], List[int]]):
        self._render, self._encode = render, encode
        self._one = [{"role": "user", "content": "x"}]
        self._bare = render(self._one, False)
        opened = render(self._one, True)
        if not opened.startswith(self._bare):
            raise ValueError("the chat template changes earlier messages when it adds the generation prompt")
        self.generation = list(encode(opened[len(self._bare):]))        # what stands in front of every reply
        mark = "\u241e"
        closed = render(self._one + [{"role": "assistant", "content": mark}], False)
        self.close = list(encode(closed.split(mark)[-1]))               # what stands between a reply and the next message

    def message(self, content: str) -> List[int]:
        """One more user message and the generation prompt."""
        text = self._render(self._one + [{"role": "user", "content": content}], True)
        if not text.startswith(self._bare):
            raise ValueError("the chat template changes earlier messages when a message is added")
        return list(self._encode(text[len(self._bare):]))

    def closing(self, last_token: int) -> List[int]:
        """The end of a reply whose last sampled token is given: a reply that was cut still needs its end token."""
        return self.close[1:] if self.close and last_token == self.close[0] else self.close


# ---- what a model is trained on ------------------------------------------------------------------------------------
@dataclass
class Read:
    """A reading: the model sees the first `cut` tokens of the sequence, then `suffix`, which nothing else sees. The reading
    is taken after the last token of the suffix; `target` is what it should have been."""
    cut: int
    suffix: List[int]
    target: float = 0.0


@dataclass
class Sample:
    """One sequence. The model runs through it once, whatever the number of replies and readings.

    replies   (start, end, advantage): ids[start:end] were sampled by the model and share one advantage
    forms     start of a reply -> the format it was written in; a reply that is not listed could be anything
    """
    role: str                                                           # whose model: planner | worker
    ids: List[int]
    replies: List[Tuple[int, int, float]] = field(default_factory=list)
    reads: List[Read] = field(default_factory=list)
    forms: "Dict[int, Form]" = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.ids) + sum(len(r.suffix) for r in self.reads)

    @property
    def branched(self) -> bool:
        """False: a plain sequence. A single reading at its end only makes it longer."""
        return len(self.reads) > 1 or any(r.cut < len(self.ids) for r in self.reads)
