"""The format of what the Planner writes in the v2 protocol, enforced while it writes.

    the first plan            numbered lines, at most Form.lines of them
    every later round         numbered lines, or DONE
    in a review (team.py)     DONE, or MORE and then numbered lines on the next line

Everything else is up to the model. It writes token by token, and every token is drawn from the model's own distribution, limited to
the tokens with which the reply can still get this format:

    pi(x | conversation, reply so far)  =  exp(z_x / temperature) / sum of exp(z_y / temperature) over all y in A      (0 outside of A)

z are the logits. A is what is left of the vocabulary after three steps, in this order: without the two reserved tokens of the
readings; without the tokens that the format excludes at this place (PlanFormat.rule); and of these the top_k with the largest logits.
An evaluation does not draw, it takes the most likely token of the same distribution.

What the format excludes depends on the tokens of the reply so far and on its Form, and on nothing else. So the update (policy.py)
finds the same sets again from the tokens, and what it trains is the probability with which the plans were really drawn. Where a single
token is left, like the "1" and the "." in front of the first line, its probability is 1 and it has no gradient.

Both models of a team use the vocabulary of Qwen, a byte-level BPE. This module needs torch only when a model writes.
"""
from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

PROTOCOL = "numbered-web-v2"
ROOM = 10                       # no further line is begun when fewer tokens are left
PHRASE = 5                      # so many tokens in a row are not repeated within one line


class Form(NamedTuple):
    """What one reply has to look like."""
    later: bool                 # not the first plan: DONE is possible
    lines: int                  # at most so many numbered lines
    tokens: int                 # the reply is cut after so many tokens
    review: bool = False        # DONE or MORE comes first


class PlanFormat:
    def __init__(self, model, size: int):
        """model: a policy.Policy; size: of its vocabulary, which is padded beyond the one of the tokenizer."""
        import torch

        self.torch, self.size = torch, size
        tok = model.tok
        self.eos = tuple(sorted(set(model.eos_ids)))
        self.done, self.dot, *self.numbers = [self.one(tok, s) for s in ("DONE", ".", "1", "2", "3", "4")]
        self.more, self.newline = self.one(tok, "MORE"), self.one(tok, "\n")
        vocab = tok.get_vocab()
        self.markup = {self.one(tok, s) for s in ("<think>", "</think>", "<tool_call>", "</tool_call>") if s in vocab}
        assert self.eos and max(self.eos) < size
        # Of the vocabulary only tokens of plain text can be written: no special tokens, no angle brackets, tabs or carriage returns, and
        # newlines only at the end of a token (the end of a line can share a token with a period).
        self.line_end = set()
        text, at_start = set(), set()
        special = set(tok.all_special_ids) | set(model.read_ids) | set(self.eos)
        for word, i in vocab.items():
            if i >= size or i in special or i == self.done or not word:
                continue
            if any(ch in word for ch in "<>čĉ") or "Ċ" in word.rstrip("Ċ"):
                continue
            if "Ċ" in word:
                self.line_end.add(i)
            elif re.match(r"^Ġ*[a-zA-Z0-9]", word):
                at_start.add(i)
            text.add(i)
        if len(at_start) < 5000 or self.newline not in self.line_end:
            raise ValueError("Unexpected tokenizer for numbered plans")
        # True: excluded
        self.masks = {"begin": self._mask(at_start, model.device), "short": self._mask(text - self.line_end, model.device),
                      "body": self._mask(text | set(self.eos), model.device)}

    def _mask(self, allowed, device):
        out = self.torch.ones(self.size, dtype=self.torch.bool)
        out[list(allowed)] = False
        return out.to(device)

    @staticmethod
    def one(tok, s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) != 1 or tok.decode(ids) != s:
            raise ValueError("Planner tokenizer lacks required prefix")
        return ids[0]

    # ---- the rules -------------------------------------------------------------------------------------------------------
    def rule(self, reply: Sequence[int], form: Form) -> Tuple[Union[str, Tuple[int, ...]], List[int]]:
        """What can follow after the tokens `reply`: (the only tokens that can, or the name of a mask; tokens that cannot either)."""
        ids, later = reply, form.later
        if form.review:
            assert form.later, "there is nothing to review before the first round"
            if not ids:
                return (self.done, self.more), []
            if ids[0] == self.more:                     # the two tokens of MORE count in the length of the reply
                if len(ids) == 1:
                    return (self.newline,), []
                if ids[1] != self.newline:
                    raise ValueError("invalid review prefix")
                ids, later = ids[2:], False
        rule = self._plan_rule(ids, later, form.lines, form.tokens - len(reply))
        return rule, self._repeated(ids) if rule in ("short", "body") else []

    def _plan_rule(self, ids: Sequence[int], later: bool, lines: int, left: int) -> Union[str, Tuple[int, ...]]:
        assert 1 <= lines <= len(self.numbers)
        if not ids:
            return (self.numbers[0], self.done) if later else (self.numbers[0],)
        if ids[0] == self.done:
            return self.eos
        written, begun = self._lines(ids)
        length = len(ids) - begun
        if length == 0:                                 # a new line, or the end
            return self.eos if written >= lines or left < ROOM else (self.numbers[written],) + self.eos
        if length == 1:
            return (self.dot,)
        if length == 2:                                 # the text of a line begins with a letter or a digit ...
            return "begin"
        return "short" if length < 5 else "body"        # ... and has three tokens at least

    def _lines(self, ids: Sequence[int]) -> Tuple[int, int]:
        """(how many lines are finished, where the present one begins)"""
        ends = [i for i, token in enumerate(ids) if token in self.line_end]
        return len(ends), ends[-1] + 1 if ends else 0

    def _repeated(self, ids: Sequence[int]) -> List[int]:
        """The tokens that would repeat a phrase of the present line."""
        n = PHRASE - 1
        return [ids[j + n] for j in range(self._lines(ids)[1], len(ids) - n) if ids[j:j + n] == ids[-n:]]

    # ---- the distribution -----------------------------------------------------------------------------------------------
    def restrict(self, logits, rows: Sequence[Optional[Tuple[Sequence[int], Form]]]):
        """Set the logits of everything that the format excludes to -inf, in place. rows: for every row of logits the tokens of the reply
        so far and its form; None: the row stays as it is."""
        assert logits.shape == (len(rows), self.size)
        groups: Dict[Union[str, Tuple[int, ...]], List[int]] = {}
        out: Tuple[List[int], List[int]] = ([], [])
        for i, row in enumerate(rows):
            if row is not None:
                rule, repeated = self.rule(*row)
                groups.setdefault(rule, []).append(i)
                out[0].extend([i] * len(repeated))
                out[1].extend(repeated)
        none = float("-inf")
        if out[0]:
            logits[out] = none
        for rule, index in groups.items():
            if isinstance(rule, str):
                if len(index) == len(rows):
                    logits.masked_fill_(self.masks[rule], none)
                else:
                    logits[index] = logits[index].masked_fill_(self.masks[rule], none)
            else:
                kept = logits[index][:, list(rule)]
                logits[index] = none
                at = self.torch.tensor(index, device=logits.device), self.torch.tensor(rule, device=logits.device)
                logits[at[0][:, None], at[1][None, :]] = kept
        return logits


def new_probe() -> Dict:
    """What an evaluation records about one reply: how often the format changed the token that the model preferred, how often that was a
    thinking or tool tag, and whether the format ended the reply."""
    return dict(inspected=0, overridden=0, top_tags=0, streak=0, longest_top_tag_run=0, top_start="unknown", boundary="")


def choose(model, hidden, chats, rows: Sequence[int], begun: Sequence[int], max_new: int, greedy: bool):
    """The next token of the conversations `rows`, all of which have a form -> (as a tensor, as a list). A row whose reply is finished gets
    one, too, which decoding.converse ignores."""
    logits = model._sampling_logits(hidden)
    fmt = model.plan_format(logits.shape[-1])
    replies, forms = [chats[i].ids[begun[i]:] for i in rows], [chats[i].form for i in rows]
    assert all(form.tokens == max_new for form in forms)
    preferred = logits.argmax(-1) if greedy else None
    fmt.restrict(logits, [None if ids and ids[-1] in fmt.eos else (ids, form) for ids, form in zip(replies, forms)])
    tokens = model.draw(logits, greedy)
    if not greedy:
        return tokens, tokens.tolist()
    # What the model preferred depends on the tokens before, which have the format. It does not show what it would have written without.
    pairs = fmt.torch.stack((preferred, tokens), 1).tolist()
    for i, ids, form, (top, token) in zip(rows, replies, forms, pairs):
        probe = chats[i].probe
        if probe is None or ids and (ids[-1] in fmt.eos or len(ids) >= max_new):
            continue
        probe["inspected"] += 1
        probe["overridden"] += int(top != token)
        probe["top_tags"] += int(top in fmt.markup)
        probe["streak"] = probe["streak"] + 1 if top in fmt.markup else 0
        probe["longest_top_tag_run"] = max(probe["longest_top_tag_run"], probe["streak"])
        if not ids:
            probe["top_start"] = ("tag" if top in fmt.markup else "done" if top == fmt.done else "more" if top == fmt.more else
                                  "number" if top == fmt.numbers[0] else "other")
        plan = ids[2:] if form.review and ids and ids[0] == fmt.more else ids
        if token in fmt.eos and plan and plan[-1] in fmt.line_end:
            if sum(t in fmt.line_end for t in plan) >= form.lines:
                probe["boundary"] = "line_limit"
            elif max_new - len(ids) < ROOM:
                probe["boundary"] = "remaining_budget"
    return tokens, [token for _, token in pairs]
