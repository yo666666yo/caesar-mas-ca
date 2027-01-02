"""Generation of whole conversations, in which nothing is read twice.

A Worker's conversation grows by a few hundred tokens per step and may reach max_seq_tokens. The keys and values of everything
it has seen stay in a cache, so that a step costs only its new tokens. A batch of conversations goes round and round:

  1. read    every conversation reads its new tokens: at first the prompt, later the result of its tool call;
  2. write   all of them write together, one token per forward pass, until only a quarter of them is still writing;
  3. act     conversations whose reply is finished get their next message, or are over. The slow ones go on in the next round.

The cache is a rectangle, conversations x tokens of the longest one, and stays below `budget`. When a batch has grown too large
its longest conversations wait and are read again later, next to others of their length. When half of a batch is over and
others are waiting, a new full batch is put together. Neither changes what is written: the reply is drawn from the same
distribution whichever conversations share the batch (tests/test_policy_torch.py).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Sequence

import torch

from .plan_format import choose
from .sequences import Conversation, Reply

READ = 2048             # new tokens per forward pass
LAG = 0.25              # share of a batch that may still be writing when the others go on
CACHED = "rolemas_cached"


# ---- attention with a cache --------------------------------------------------------------------------------------------
def cached_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """While a batch writes, the library's attention copies the keys and values of every head at every token, because a batch
    with padding needs a mask and masked attention does not take grouped heads. Here the query heads that share a key head
    are lined up behind it, so that the cache is only read. Same result."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    new = query.shape[2]
    if new > 8:         # reading: the memory-efficient kernel is the better choice
        return ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    rows, heads, _, width = query.shape
    groups = key.shape[1]
    share = heads // groups
    q = query.reshape(rows, groups, share * new, width)
    weights = torch.matmul(q, key.transpose(2, 3)) * (scaling if scaling is not None else width ** -0.5)
    weights = weights.masked_fill(~attention_mask.repeat(1, 1, share, 1), float("-inf"))
    weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(weights, value).reshape(rows, heads, new, width)
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def with_cached_attention(model):
    from transformers import AttentionInterface

    AttentionInterface.register(CACHED, cached_attention)
    before = model.config._attn_implementation
    model.config._attn_implementation = CACHED
    try:
        yield
    finally:
        model.config._attn_implementation = before


class KVCache:
    """Keys and values of all layers. New columns are written in place into memory that was reserved for them; the library's own
    cache is copied as a whole for every token."""

    def __init__(self, device):
        self.device = device
        self.keys: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.seen = None        # rows x columns: True where the column holds a token of the row
        self.columns = self.room = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.columns

    def update(self, key, value, layer_idx, cache_kwargs=None):
        """Called by the attention layers."""
        if layer_idx == len(self.keys):
            shape = (key.shape[0], key.shape[1], self.room, key.shape[3])
            self.keys.append(key.new_empty(shape))
            self.values.append(value.new_empty(shape))
        end = self.columns + key.shape[2]
        self.keys[layer_idx][:, :, self.columns:end] = key
        self.values[layer_idx][:, :, self.columns:end] = value
        return self.keys[layer_idx][:, :, :end], self.values[layer_idx][:, :, :end]

    def rearrange(self, rows: Sequence[int], more: int) -> None:
        """Keep these rows, move their tokens together and reserve room for `more` columns."""
        if self.seen is None:
            self.seen = torch.zeros((len(rows), 0), dtype=torch.bool, device=self.device)
            self.room = more
            return
        index = torch.tensor(rows, device=self.device)
        seen = self.seen[index]
        n = int(seen.sum(1).max())
        order = torch.argsort(seen.int(), dim=1, stable=True)[:, seen.shape[1] - n:]    # the tokens of a row, in order, at its end
        self.seen, self.columns, self.room = seen.gather(1, order), n, n + more
        for store in (self.keys, self.values):
            for i, old in enumerate(store):
                store[i] = old.new_empty((len(rows), old.shape[1], self.room, old.shape[3]))
                store[i][:, :, :n] = old[index[:, None], :, order].transpose(1, 2)

    def forward(self, body, ids, new):
        """Hidden states of the next tokens. ids, new: rows x columns; new is False where a row has nothing to read."""
        have, m = self.columns, ids.shape[1]
        position = (self.seen.sum(1, keepdim=True) + new.long().cumsum(1) - 1).clamp(min=0)
        self.seen = torch.cat([self.seen, new], 1)
        mask = self.seen[:, None, None, :].repeat(1, 1, m, 1)
        if m > 1:
            mask &= torch.ones((m, have + m), dtype=torch.bool, device=self.device).tril(have)
        own = torch.arange(m, device=self.device)
        mask[:, :, own, have + own] = True          # padding sees itself; attention over nothing would be undefined
        out = body(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=self, use_cache=True)
        self.columns += m
        return out.last_hidden_state

    def read(self, body, texts: Sequence[Sequence[int]], pad: int):
        """Every row reads its own tokens; returns the hidden state at the last one of each row."""
        last = None
        for a in range(0, max(len(t) for t in texts), READ):
            part = [t[a:a + READ] for t in texts]
            m = max(len(t) for t in part)
            ids = torch.tensor([list(t) + [pad] * (m - len(t)) for t in part], device=self.device)
            new = torch.tensor([[True] * len(t) + [False] * (m - len(t)) for t in part], device=self.device)
            hidden = self.forward(body, ids, new)
            if last is None:
                last = hidden.new_zeros((len(texts), hidden.shape[-1]))
            for b, t in enumerate(texts):
                if a < len(t) <= a + READ:
                    last[b] = hidden[b, len(t) - 1 - a]
        return last


class Trunk:
    """Keys and values of one text that many others begin with. What the others add is read on top of it, many at a time, and
    nothing of that is kept."""

    def __init__(self, body, ids: Sequence[int], device):
        cache = KVCache(device)
        cache.rearrange([0], len(ids))
        cache.read(body, [ids], 0)
        self.keys, self.values, self.device, self.columns = cache.keys, cache.values, device, len(ids)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.columns

    def update(self, key, value, layer_idx, cache_kwargs=None):
        """Called by the attention layers."""
        return tuple(torch.cat([old[:, :, :self.columns].expand(new.shape[0], -1, -1, -1), new], 2)
                     for old, new in ((self.keys[layer_idx], key), (self.values[layer_idx], value)))

    def read(self, body, cuts: Sequence[int], texts: Sequence[Sequence[int]], pad: int):
        """Hidden states of every text, read after the first `cut` tokens of the trunk: rows x columns, padded at the end."""
        self.columns, m = max(cuts), max(len(t) for t in texts)
        ids = torch.tensor([list(t) + [pad] * (m - len(t)) for t in texts], device=self.device)
        cut = torch.tensor(cuts, device=self.device)[:, None]
        begin = torch.arange(self.columns, device=self.device)[None] < cut
        own = torch.ones((m, m), dtype=torch.bool, device=self.device).tril()
        mask = torch.cat([begin[:, None, None, :].expand(-1, 1, m, -1), own.expand(len(texts), 1, -1, -1)], 3)
        return body(input_ids=ids, attention_mask=mask, position_ids=cut + torch.arange(m, device=self.device)[None],
                    past_key_values=self, use_cache=True).last_hidden_state


# ---- conversations ---------------------------------------------------------------------------------------------------------
def converse(model, chats: List[Conversation], act: Callable, max_new: int, greedy: bool, budget: int) -> int:
    """Go on with every conversation, in place, until it is over; see the top of this file and team.py for `act`. model: a
    policy.Policy. Returns the budget, which is lowered when the memory turns out to be too small."""
    begun = [len(c.ids) for c in chats]             # where the reply that is being written starts
    over = [False] * len(chats)

    def run(rows: List[int], others: bool) -> None:
        """One batch, until it is over or should be put together anew. others: conversations are waiting outside."""
        cache = KVCache(model.device)
        fresh = {i: chats[i].ids for i in rows}     # what each conversation still has to read
        slots = list(range(len(rows)))              # its row in the cache

        def area(some: List[int]) -> int:           # of the cache at the end of the next round
            return len(some) * (max(len(chats[i].ids) - len(fresh[i]) for i in some) + max(len(fresh[i]) for i in some) + max_new)

        while rows:
            shortest = sorted(range(len(rows)), key=lambda b: len(chats[rows[b]].ids))
            n = len(rows)
            while n > 1 and area([rows[b] for b in shortest[:n]]) > budget:
                n -= 1
            others = others or n < len(rows)
            keep = sorted(shortest[:n])
            rows, slots = [rows[b] for b in keep], [slots[b] for b in keep]
            if others and cache.columns and 2 * area(rows) <= budget:
                return
            cache.rearrange(slots, max(len(fresh[i]) for i in rows) + max_new)
            hidden = cache.read(model.body, [fresh[i] for i in rows], model.tok.pad_token_id)
            writing = [True] * len(rows)
            while True:
                if chats[rows[0]].form is not None:             # a Planner in the v2 protocol
                    tokens, values = choose(model, hidden, chats, rows, begun, max_new, greedy)
                else:
                    tokens = model.draw(model._sampling_logits(hidden), greedy)
                    values = tokens.tolist()
                for b, t in enumerate(values):
                    if writing[b]:
                        ids = chats[rows[b]].ids
                        ids.append(t)
                        writing[b] = t not in model.eos_ids and len(ids) - begun[rows[b]] < max_new
                if sum(writing) <= int(LAG * len(rows)):
                    break
                hidden = cache.forward(model.body, tokens[:, None], torch.tensor(writing, device=model.device)[:, None])[:, -1]
            done = [i for b, i in enumerate(rows) if not writing[b]]
            for i in done:
                ids = chats[i].ids
                text = model.tok.decode(ids[begun[i]:], skip_special_tokens=True)
                chats[i].replies.append(Reply(text, begun[i], len(ids), ids[-1] in model.eos_ids))
            fresh = {i: chats[i].ids[-1:] for i in rows}                # the last token has been written but not read
            for i, message in zip(done, act([(i, chats[i]) for i in done])):
                if message is None:
                    over[i] = True
                    continue
                more = model.template.closing(chats[i].ids[-1]) + model.template.message(message)
                fresh[i] = fresh[i] + more
                chats[i].ids += more
                begun[i] = len(chats[i].ids)
            slots = [b for b, i in enumerate(rows) if not over[i]]
            rows = [rows[b] for b in slots]

    while not all(over):
        waiting = sorted((i for i in range(len(chats)) if not over[i]), key=lambda i: -len(chats[i].ids))
        width = len(chats[waiting[0]].ids) + max_new
        n = min(len(waiting), max(1, budget // width))
        try:
            run(waiting[:n], n < len(waiting))
            continue
        except torch.cuda.OutOfMemoryError as exc:
            if n == 1:
                raise
            reason = str(exc)[:120]
        budget = int(0.7 * min(budget, n * width))
        print("[generate] out of memory, continuing with gen_tokens = {}: {}".format(budget, reason), flush=True)
        torch.cuda.empty_cache()
    return budget
