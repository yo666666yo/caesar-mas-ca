"""Constrain only the planner's greedy generation to numbered text or a stop decision.
Subtask text and the decision to finish after a round still come from the model.
Both model checkpoints use the Qwen byte-BPE vocabulary. No sampling or extra calls.
"""
from __future__ import annotations

import re

PROTOCOL = "numbered-web-v2"


class PlanFormat:
    def __init__(self, model, size):
        import torch
        self.torch = torch
        tok = model.tok
        self.size = size
        self.eos = tuple(sorted(set(model.eos_ids)))
        self.done, self.dot, *self.numbers = [self.one(tok, s) for s in ("DONE", ".", "1", "2", "3", "4")]
        self.more, self.newline = self.one(tok, "MORE"), self.one(tok, "\n")
        self.eos_set = set(self.eos)
        vocab = tok.get_vocab()
        self.markup = {self.one(tok,s) for s in ("<think>","</think>","<tool_call>","</tool_call>") if s in vocab}
        assert self.eos and max(self.eos) < size
        # Model vocabularies are padded beyond the tokenizer vocabulary. Opt in
        # only to lexical tokens. An end-of-line may share a token with a period.
        self.line_end = set()
        body, at_start = set(), set()
        special = set(tok.all_special_ids) | set(model.read_ids) | set(self.eos)
        for word, idx in vocab.items():
            if idx >= size or idx in special or idx == self.done or not word:
                continue
            if any(ch in word for ch in '<>čĉ') or 'Ċ' in word.rstrip('Ċ'):
                continue
            if 'Ċ' in word:
                self.line_end.add(idx)
            elif re.match(r"^Ġ*[a-zA-Z0-9]", word):
                at_start.add(idx)
            body.add(idx)
        if len(at_start)<5000 or self.one(tok, "\n") not in self.line_end:
            raise ValueError("Unexpected tokenizer for numbered plans")
        self.body = self.mask(body | self.eos_set, model.device)
        self.begin = self.mask(at_start, model.device)
        self.short = self.mask(body - self.line_end, model.device)

    def mask(self, allowed, device):
        t = self.torch
        result = t.ones(self.size, dtype=t.bool)
        result[list(allowed)] = False
        return result.to(device)

    @staticmethod
    def one(tok, s):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) != 1 or tok.decode(ids) != s:
            raise ValueError("Planner tokenizer lacks required prefix")
        return ids[0]

    def allowed(self, ids, turn, lines, remaining):
        """Return a small legal set, or the name of a prebuilt vocabulary mask."""
        assert 1 <= lines <= len(self.numbers)
        if not ids:
            return (self.numbers[0], self.done) if turn else (self.numbers[0],)
        if ids[0] == self.done:
            return self.eos
        endings = [i for i, token in enumerate(ids) if token in self.line_end]
        length = len(ids) - (endings[-1] + 1 if endings else 0)
        if length == 0:
            if len(endings) >= lines or remaining < 10:
                return self.eos
            return (self.numbers[len(endings)],) + self.eos
        if length == 1:
            return (self.dot,)
        if length == 2:
            return 'begin'
        if length < 5:
            return 'short'
        return 'body'

    def select(self, logits, histories, turn, lines, limit, reviews=None):
        # Each prefix may be at a different point. Restrict the next token
        # before argmax. A completed row is ignored by decoding.converse.
        assert logits.shape == (len(histories), self.size)
        groups = {}
        ban_rows, ban_ids = [], []
        for i, raw_ids in enumerate(histories):
            ids = raw_ids
            plan_turn = turn
            if ids and ids[-1] in self.eos_set:
                continue
            if reviews is not None and reviews[i]:
                # The same model chooses to stop or propose a different plan. A continuation
                # consumes two tokens (MORE and newline) of the original per-round allowance.
                if not turn:
                    raise ValueError("cannot review before the first round")
                if not ids:
                    groups.setdefault((self.done, self.more), []).append(i)
                    continue
                if ids[0] == self.more:
                    if len(ids) == 1:
                        groups.setdefault((self.newline,), []).append(i)
                        continue
                    if ids[1] != self.newline:
                        raise ValueError("invalid review prefix")
                    ids = ids[2:]
                    plan_turn = 0
            rule = self.allowed(ids, plan_turn, lines, limit - len(raw_ids))
            groups.setdefault(rule, []).append(i)
            if rule in ('body','short') and len(ids) >= 5:
                # Do not repeat an exact five-token phrase in a single line.
                # Other numbered lines may legitimately use the same context.
                start = next((j+1 for j in range(len(ids)-1,-1,-1) if ids[j] in self.line_end),0)
                for j in range(start, len(ids)-4):
                    if ids[j:j+4] == ids[-4:]:
                        ban_rows.append(i)
                        ban_ids.append(ids[j+4])
        if ban_rows:
            logits[ban_rows,ban_ids] = -float('inf')
        for rule, rows in groups.items():
            if isinstance(rule,str):
                mask = getattr(self, rule)
                if len(rows) == len(histories):
                    logits.masked_fill_(mask, -float('inf'))
                else:
                    logits[rows] = logits[rows].masked_fill_(mask,-float('inf'))
            else:
                chosen = logits[rows][:,list(rule)]
                logits[rows] = -float('inf')
                r = self.torch.tensor(rows, device=logits.device)
                c = self.torch.tensor(rule, device=logits.device)
                logits[r[:,None], c[None,:]] = chosen
        return logits.argmax(-1)


def choose(model, hidden, chats, rows, begun, max_new, audit=False):
    spec = getattr(chats[rows[0]], 'plan_spec', None)
    assert all(getattr(chats[i], 'plan_spec', None) == spec for i in rows)
    if spec is None:
        return model.next_tokens(hidden, True)
    logits = model._sampling_logits(hidden)
    if not hasattr(model, '_numbered_format'):
        model._numbered_format = PlanFormat(model,logits.shape[-1])
    fmt = model._numbered_format
    histories = [chats[i].ids[begun[i]:] for i in rows]
    # The unrestricted top candidate is conditional on this constrained prefix.
    # It cannot predict what an independent unconstrained rollout would have done.
    raw = logits.argmax(-1) if audit else None
    reviews = [getattr(chats[i], "plan_review", False) for i in rows]
    selected = fmt.select(logits, histories, *spec, max_new, reviews)
    if not audit:
        return selected
    pairs = fmt.torch.stack((raw, selected), 1).tolist()
    for row, ids, (top, token) in zip(rows, histories, pairs):
        if ids and (ids[-1] in fmt.eos_set or len(ids) >= max_new):
            continue
        counts = chats[row].plan_probe
        counts["inspected"] += 1
        counts["overridden"] += int(top != token)
        counts["top_tags"] += int(top in fmt.markup)
        counts["streak"] = counts["streak"] + 1 if top in fmt.markup else 0
        counts["longest_top_tag_run"] = max(counts["longest_top_tag_run"], counts["streak"])
        if not ids:
            counts["top_start"] = ("tag" if top in fmt.markup else "done" if top == fmt.done else "more" if top == fmt.more else
                                   "number" if top == fmt.numbers[0] else "other")
        planned = ids[2:] if getattr(chats[row],"plan_review",False) and ids and ids[0]==fmt.more else ids
        if token in fmt.eos_set and planned and planned[-1] in fmt.line_end:
            if sum(t in fmt.line_end for t in planned) >= spec[1]:
                counts["boundary"] = "line_limit"
            elif max_new - len(ids) < 10:
                counts["boundary"] = "remaining_budget"
    return selected, [token for _,token in pairs]
