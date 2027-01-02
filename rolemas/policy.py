"""One model: generation of conversations, forward-only scoring and the clipped update.

The Planner, the Workers and the frozen Aggregator (trainable=False) are three instances of this class. The model of the
Workers also produces the reading: two reserved vocabulary entries are never sampled, and the difference of their logits at
the end of a reading context is the reading (the SAPO parameterisation). There is no critic network.

    converse(chats, act, max_new, greedy)       goes on with conversations: temperature / top-k sampling, reserved tokens
                                                suppressed, keys and values cached between the replies (decoding.py)
    logprob(prompts, completions, alike)        log-probability of a text under the plain model (team score); what prompts
                                                have in common is read once
    sample_logprob(prompts, token_ids)          log-probability of tokens under the sampling distribution (checks, tests)
    read(samples)                               the readings of every sample, forward only
    update(samples, ...)                        PPO clipped objective under the sampling distribution + reading regression

One forward pass per conversation. read() and update() run through a Sample (sequences.py) once, however many replies and
readings it has. The replies are scored where they stand. The suffix of each reading is placed after the conversation, takes
the positions that follow its cut, and may attend to the conversation up to the cut and to itself, so the model computes
exactly what it would for "the conversation up to the cut, then the suffix" alone, and nothing else sees the suffix.

Two ways of training. All parameters (the Workers, 4B): the bf16 model lives on the GPU; with offload=True the fp32 master weights
and the AdamW moments live in (pinned) CPU memory, and the optimiser step runs there. LoRA (the Planner, 30B; lora_rank > 0): the
bf16 weights stay as they are, the small fp32 matrices of lora.py are trained on the GPU, and only they are saved.

On many GPUs (crew): all parameters of both models are trained, and every process keeps a part of them (shards.py).

Models that do not fit on one GPU together take turns on it (Turns): the weights of the others wait in CPU memory.
"""
from __future__ import annotations

import functools
import glob
import json
import os
from contextlib import contextmanager, nullcontext
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from . import decoding
from .experts import stack_experts
from .lora import add_lora
from .plan_format import PlanFormat
from .policy_batches import budget_batches
from .shards import Shards, skeleton
from .sequences import Conversation, Sample, Template

MASTER_FILE = "master_fp32.pt"
LORA_FILE, LORA_INFO = "lora.safetensors", "lora.json"
MASK_CELLS = 600_000_000        # rows x length x length of one attention mask: two rows of 16k tokens
WORTH_SHARING = 4096            # tokens that must be saved before prompts are read in two parts
PIECE = 1024                    # tokens whose logits over the whole vocabulary are held at the same time in an update (1 GB)


@contextmanager
def explicit_kv_sdpa(enabled: bool = True):
    """Expand grouped-query attention to full heads before scaled_dot_product_attention. Mathematically identical
    to native GQA; needed on accelerators whose fused kernel rejects enable_gqa for some shapes, harmless on A100."""
    if not enabled:
        yield
        return
    original = torch.nn.functional.scaled_dot_product_attention

    def wrapped(q, k, v, *args, **kwargs):
        if kwargs.get("enable_gqa", False):
            if q.shape[-3] % k.shape[-3] or k.shape[-3] != v.shape[-3]:
                raise RuntimeError("invalid GQA shapes: {}, {}, {}".format(q.shape, k.shape, v.shape))
            repeat = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(repeat, dim=-3)
            v = v.repeat_interleave(repeat, dim=-3)
            kwargs["enable_gqa"] = False
        return original(q, k, v, *args, **kwargs)

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", wrapped):
        yield


def common_beginning(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


class Turns:
    """Parties of models that share one GPU. The weights of one party are there, those of the others wait in CPU memory. Any use of
    a model calls its party (on_gpu)."""

    def __init__(self, *parties: Sequence["Policy"]):
        self.parties, self.there = [list(p) for p in parties], None
        for policy in {id(q): q for party in self.parties for q in party}.values():
            policy.park(self)

    def call(self, policy: "Policy") -> None:
        party = next(p for p in self.parties if policy in p)
        if party is self.there:
            return
        for q in self.there or []:
            q.leave()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for q in party:
            q.arrive()
        self.there = party


def on_gpu(method):
    @functools.wraps(method)
    def called(self, *args, **kwargs):
        if self.turns is not None:
            self.turns.call(self)
        return method(self, *args, **kwargs)
    return called


class Policy:
    def __init__(self, model_path: str, lr: float = 1e-6, seed: int = 0, device: str = "cuda",
                 offload: bool = False, grad_ckpt: bool = True, weight_decay: float = 0.0,
                 train_tokens: int = 16384, gen_tokens: int = 128_000, row_budget: int = 3072,
                 trainable: bool = True, readout_plus: str = "<|box_start|>", readout_minus: str = "<|box_end|>",
                 readout_scale: float = 1.0, temperature: float = 1.0, top_k: int = 20,
                 enable_thinking: bool = False, explicit_kv: bool = True, lora_rank: int = 0, lora_alpha: float = 32.0,
                 base: str = "", on_cpu: bool = False, crew=None, holder: bool = True):
        """model_path: a model, or a directory that save() wrote for a model trained with LoRA; that holds the small matrices and the
        place of the released model, which `base` overrides. on_cpu: load the weights into CPU memory; Turns moves them.
        crew: the processes that share the work and the training (crew.py); holder: this one writes and scores with the model."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        saved = None
        if os.path.exists(os.path.join(model_path, LORA_INFO)):
            with open(os.path.join(model_path, LORA_INFO)) as f:
                saved = json.load(f)
            lora_rank, lora_alpha = saved["rank"], saved["alpha"]
        self.lora_from = {"base": os.path.abspath(base or (saved["base"] if saved else model_path)), "rank": lora_rank, "alpha": lora_alpha}
        weights = self.lora_from["base"] if saved else model_path
        self.tok = AutoTokenizer.from_pretrained(model_path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.crew, self.shards = crew, None
        if crew:
            assert not lora_rank, "on many GPUs all parameters are trained"
            on_cpu = True
        try:
            self.model = skeleton(weights) if crew else AutoModelForCausalLM.from_pretrained(weights, dtype=dtype)
        except TypeError:       # transformers older than 4.56 names the argument torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(weights, torch_dtype=dtype)
        if crew:
            self.shards = Shards(self.model, weights, crew, dtype, trainable, holder)
        elif lora_rank or not trainable:
            stack_experts(self.model)
        self.lora = add_lora(self.model, lora_rank, lora_alpha) if lora_rank else {}
        if not on_cpu:
            self.model.to(device)
        for t in [*self.lora.values(), *self.model.buffers()]:
            t.data = t.data.to(device)
        self.body = self.model.base_model
        self.head = self.model.get_output_embeddings()
        self.device, self.offload, self.trainable = device, offload, trainable
        self.grad_ckpt = grad_ckpt and trainable
        self.train_tokens, self.gen_tokens, self.row_budget = train_tokens, gen_tokens, row_budget
        self.temperature, self.top_k = temperature, top_k
        self.enable_thinking, self.explicit_kv = enable_thinking, explicit_kv
        self.readout_scale = readout_scale
        self.read_ids = [self._single_token(readout_plus), self._single_token(readout_minus)]
        assert self.read_ids[0] != self.read_ids[1]
        declared = getattr(self.model.generation_config, "eos_token_id", None)      # Qwen3 declares two end tokens
        declared = declared if isinstance(declared, (list, tuple)) else [declared]
        self.eos_ids = sorted({int(t) for t in [self.tok.eos_token_id, *declared] if t is not None})
        self.template = Template(self._render, self.encode)
        self.model.config.use_cache = False
        if self.grad_ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        own = {id(p) for p in self.lora.values()}
        self.weights = [p for p in self.model.parameters() if id(p) not in own]         # of the released model, or all there are
        self.params = list(self.lora.values()) or self.weights                          # what is trained
        for p in self.weights:
            p.requires_grad_(trainable and not self.lora)
        for p in self.lora.values():
            p.requires_grad_(trainable)
        if saved:
            self._load_lora(model_path)
        if trainable:
            if self.shards:
                self.master = self.shards.master
            elif self.lora:
                self.master = self.params
            else:
                where = "cpu" if offload else device
                self.master = [p.detach().to(where, torch.float32).clone() for p in self.params]
                if offload and torch.cuda.is_available():
                    self.master = [m.pin_memory() for m in self.master]
                for m in self.master:
                    m.requires_grad_(True)
            self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, foreach=True)
        else:
            self.model.eval()
        self._plan_format: Optional[PlanFormat] = None
        self.turns: Optional[Turns] = None
        self.changed = False                            # weights that were trained since they arrived on the GPU

    def ready(self) -> None:
        """With a crew: all processes call this before the model writes or scores."""
        self.shards.ready()

    # ---- taking turns on one GPU --------------------------------------------------------------------------------
    def park(self, turns: Turns) -> None:
        """From now on the weights are in CPU memory unless it is this model's turn. The LoRA matrices stay on the GPU."""
        self.turns = turns
        for p in self.weights:                          # one by one: the memory never holds the model twice
            p.data = p.data.cpu()
            if torch.cuda.is_available():
                p.data = p.data.pin_memory()
        self.home = [p.data for p in self.weights]

    def arrive(self) -> None:
        for p, home in zip(self.weights, self.home):
            p.data = home.to(self.device, non_blocking=True, copy=True)

    def leave(self) -> None:
        for p, home in zip(self.weights, self.home):
            if self.changed:
                home.copy_(p.data)
            p.data = home
        self.changed = False

    def _single_token(self, token: str) -> int:
        ids = self.tok(token, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError("readout token {!r} is not a single vocabulary entry of this tokenizer (got {}); "
                             "set readout_plus / readout_minus to two unused special tokens".format(token, ids))
        return int(ids[0])

    # ---- prompts ----------------------------------------------------------------------------------------------
    def _render(self, messages: List[Dict], add_generation_prompt: bool = True) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            enable_thinking=self.enable_thinking)

    def chat(self, messages: List[Dict]) -> str:
        return self._render(messages)

    def encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def clip(self, text: str, n: int) -> str:
        ids = self.encode(text)
        return text if len(ids) <= n else self.tok.decode(ids[:n], skip_special_tokens=True)

    # ---- forward passes ------------------------------------------------------------------------------------------
    def _hidden(self, ids, mask=None, position=None):
        """Without a mask every row is a plain sequence, padded at its end: no token looks at the padding behind it."""
        with explicit_kv_sdpa(self.explicit_kv):
            if mask is None:
                return self.body(input_ids=ids).last_hidden_state
            return self.body(input_ids=ids, attention_mask=mask, position_ids=position).last_hidden_state

    def _pad(self, rows: Sequence[Sequence[int]]):
        ids = torch.full((len(rows), max(len(r) for r in rows)), self.tok.pad_token_id, dtype=torch.long)
        for b, r in enumerate(rows):
            ids[b, :len(r)] = torch.tensor(r, dtype=torch.long)
        return ids.to(self.device)

    def _pack(self, samples: Sequence[Sample]):
        """-> (ids, mask, positions) of one batch, and per sample the column at which each reading is taken."""
        ids = self._pad([list(s.ids) + [t for r in s.reads for t in r.suffix] for s in samples])
        mask = position = None
        if any(s.branched for s in samples):
            n = ids.shape[1]
            mask = torch.ones((n, n), dtype=torch.bool, device=self.device).tril().repeat(len(samples), 1, 1, 1)
            position = torch.arange(n, device=self.device).repeat(len(samples), 1)
        columns = []
        for b, s in enumerate(samples):
            end, at = len(s.ids), []
            for r in s.reads:
                start, end = end, end + len(r.suffix)
                if mask is not None:
                    mask[b, 0, start:end, r.cut:start] = False
                    position[b, start:end] = torch.arange(r.cut, r.cut + len(r.suffix), device=self.device)
                at.append(end - 1)
            columns.append(at)
        return ids, mask, position, columns

    def _batches(self, samples: Sequence[Sample], tokens: int, rows: Optional[Sequence[int]] = None) -> List[List[int]]:
        """Branched samples need a mask, plain ones do not: they are never mixed."""
        out = []
        for branched in (True, False):
            index = [i for i, s in enumerate(samples) if s.branched == branched]
            out += [[index[j] for j in chunk] for chunk in budget_batches(
                [samples[i].size for i in index], tokens, rows=[rows[i] for i in index] if rows else None,
                row_budget=self.row_budget if rows else 0, square_budget=MASK_CELLS if branched else 0)]
        return out

    # ---- generation -------------------------------------------------------------------------------------------
    @on_gpu
    @torch.no_grad()
    def converse(self, chats: Sequence[Conversation], act: Callable, max_new: int, greedy: bool = False) -> None:
        """Every conversation goes on, in place, until act() has no further message for it (team.py)."""
        self.model.eval()
        with decoding.with_cached_attention(self.model):
            self.gen_tokens = decoding.converse(self, list(chats), act, max_new, greedy, self.gen_tokens)

    # ---- the sampling distribution --------------------------------------------------------------------------------
    # converse(), update() and sample_logprob() all use this one definition: reserved readout tokens removed, logits
    # divided by the temperature, for a reply with a form also the tokens that its format excludes removed (plan_format.py), then
    # everything below the k-th largest logit removed (ties with it are kept).
    def _sampling_logits(self, h):
        logits = self.head(h).float()
        if self.temperature != 1.0:
            logits = logits / self.temperature
        logits[:, self.read_ids] = float("-inf")
        return logits

    def _top_k_mask(self, logits):
        """True for the tokens that can be sampled; None when there is no truncation."""
        if not self.top_k or self.top_k >= logits.shape[-1]:
            return None
        return (logits >= torch.topk(logits, self.top_k, dim=-1).values[:, -1:]) & (logits > float("-inf"))

    def draw(self, logits, greedy: bool):
        """The next token of every row."""
        if greedy:
            return logits.argmax(-1)
        keep = self._top_k_mask(logits)
        if keep is not None:
            logits = logits.masked_fill(~keep, float("-inf"))
        return torch.multinomial(torch.softmax(logits, -1), 1)[:, 0]

    def plan_format(self, size: int) -> PlanFormat:
        if self._plan_format is None:
            self._plan_format = PlanFormat(self, size)
        return self._plan_format

    def _support(self, logits, targets, made=None):
        """The sampleable tokens of every row as a padded index matrix: ((index, valid), targets added by hand). made: how the targets
        came about, per row the tokens of the reply before it and the form of the reply, or None (plan_format.restrict).
        A sampled token can fall just outside the set when it is recomputed, because padding and the KV cache change
        bf16 logits slightly; it was sampled, so it belongs to the set. The format excludes the same tokens every time."""
        formed = made is not None and any(m is not None for m in made)
        if formed:
            logits = self.plan_format(logits.shape[-1]).restrict(logits, made)
            if bool(torch.isinf(logits.gather(1, targets[:, None])).any()):
                raise RuntimeError("a reply of the Planner holds a token that its format excludes")
        keep = self._top_k_mask(logits)
        if keep is None:
            if not formed:
                return None, 0
            keep = logits > float("-inf")
        added = int((~keep.gather(1, targets[:, None])).sum())
        keep.scatter_(1, targets[:, None], True)
        counts = keep.sum(1)
        r, c = keep.nonzero(as_tuple=True)
        pos = torch.arange(len(r), device=r.device) - (counts.cumsum(0) - counts)[r]
        valid = torch.arange(int(counts.max()), device=r.device)[None] < counts[:, None]
        index = torch.zeros_like(valid, dtype=torch.long)
        index[r, pos] = c
        return (index, valid), added

    @staticmethod
    def _support_logprobs(logits, targets, support):
        """log-probability of each target when the sampleable set is `support` (None: every token)."""
        chosen = logits.gather(-1, targets[:, None]).squeeze(-1)
        if support is not None:
            index, valid = support
            logits = logits.gather(1, index).masked_fill(~valid, float("-inf"))
        return chosen - torch.logsumexp(logits, dim=-1)

    def _reply_logprobs(self, h, targets, supports=None, made=None):
        """Log-probabilities of reply tokens under the sampling distribution, with their gradient -> (values, supports, targets added
        by hand). supports: the sets the tokens were drawn from, one entry per PIECE tokens; None: take them from these logits, and from
        `made` (_support). The logits of a piece are computed again in the backward pass instead of being kept."""
        spans = [slice(a, a + PIECE) for a in range(0, len(targets), PIECE)]
        added = 0
        if supports is None:
            supports = []
            with torch.no_grad():
                for s in spans:
                    support, n = self._support(self._sampling_logits(h[s]), targets[s], made and made[s])
                    supports.append(None if support is None else tuple(x.cpu() for x in support))
                    added += n

        def piece(hidden, tokens, *support):
            return self._support_logprobs(self._sampling_logits(hidden), tokens, support or None)
        values = [checkpoint(piece, h[s], targets[s], *[x.to(self.device) for x in support or ()], use_reentrant=False)
                  for s, support in zip(spans, supports)]
        return torch.cat(values), supports, added

    # ---- forward-only scoring -----------------------------------------------------------------------------------
    def _raw_logprobs(self, h, targets):
        logits = self.head(h).float()
        return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)

    def _sampling_logprobs(self, h, targets):
        logits = self._sampling_logits(h)
        keep = self._top_k_mask(logits)
        if keep is not None:
            logits = logits.masked_fill(~keep, float("-inf"))
        return self._support_logprobs(logits, targets, None)

    @on_gpu
    @torch.no_grad()
    def _score(self, seqs: Sequence[Tuple[List[int], List[int]]], token_logprobs) -> List[float]:
        """Sum over each completion of token_logprobs(hidden states, targets); seqs: (prompt ids, completion ids)."""
        out = [0.0] * len(seqs)
        self.model.eval()
        keep = [i for i, (_, c) in enumerate(seqs) if c]
        for chunk in budget_batches([len(seqs[i][0]) + len(seqs[i][1]) for i in keep], self.gen_tokens):
            chunk = [keep[j] for j in chunk]
            hidden = self._hidden(self._pad([list(seqs[i][0]) + list(seqs[i][1]) for i in chunk]))
            rows, cols, targets, owner = [], [], [], []
            for b, i in enumerate(chunk):
                p, c = seqs[i]
                for t in range(0 if p else 1, len(c)):   # the hidden state at position len(p) + t - 1 predicts c[t]
                    rows.append(b)
                    cols.append(len(p) + t - 1)
                    targets.append(c[t])
                    owner.append(b)
            sums = torch.zeros(len(chunk), dtype=torch.float64, device=self.device)
            for s in range(0, len(rows), 1024):
                r = torch.tensor(rows[s:s + 1024], device=self.device)
                col = torch.tensor(cols[s:s + 1024], device=self.device)
                tgt = torch.tensor(targets[s:s + 1024], device=self.device)
                lp = token_logprobs(hidden[r, col], tgt)
                sums.index_add_(0, torch.tensor(owner[s:s + 1024], device=self.device), lp.double())
            for b, i in enumerate(chunk):
                out[i] = float(sums[b])
            del hidden
        return out

    def logprob(self, prompts: Sequence[str], completions: Sequence[str], alike: Optional[Sequence[int]] = None) -> List[float]:
        """Log-probability of a given text under the plain model (temperature 1, no truncation). This is the team
        score's "probability of the reference answer"; it is NOT the probability of a sampled action.

        alike: a number per prompt. Prompts with the same number begin alike (the reports of one trajectory, after each round and
        with one of them left out); the longest is read once, and of the others only what comes after the common beginning."""
        seqs = [(self.encode(p), self.encode(c)) for p, c in zip(prompts, completions)]
        groups: Dict[int, List[int]] = {}
        for i, a in enumerate(alike if alike is not None else range(len(seqs))):
            groups.setdefault(a, []).append(i)
        out, rest = [0.0] * len(seqs), []
        for index in groups.values():
            trunk = max((seqs[i][0] for i in index), key=len)
            cuts = {i: min(common_beginning(seqs[i][0], trunk), len(seqs[i][0]) - 1) for i in index}
            if sum(cuts.values()) - max(cuts.values()) < WORTH_SHARING:
                rest += index
                continue
            for i, value in self._score_on_trunk(trunk, seqs, cuts):
                out[i] = value
        for i, value in zip(rest, self._score([seqs[i] for i in rest], self._raw_logprobs)):
            out[i] = value
        return out

    @on_gpu
    @torch.no_grad()
    def _score_on_trunk(self, trunk: List[int], seqs, cuts: Dict[int, int]) -> List[Tuple[int, float]]:
        out = []
        self.model.eval()
        with decoding.with_cached_attention(self.model):
            begin = decoding.Trunk(self.body, trunk[:max(cuts.values())], self.device)
            size = lambda i: len(seqs[i][0]) + len(seqs[i][1]) - cuts[i]  # noqa: E731
            todo = sorted(cuts, key=lambda i: -size(i))
            while todo:
                n = 1
                while n < len(todo):
                    width = size(todo[0]) + max(cuts[i] for i in todo[:n + 1])
                    if (n + 1) * width > self.gen_tokens or (n + 1) * size(todo[0]) * width > MASK_CELLS:
                        break
                    n += 1
                chunk, todo = todo[:n], todo[n:]
                hidden = begin.read(self.body, [cuts[i] for i in chunk], [(seqs[i][0] + seqs[i][1])[cuts[i]:] for i in chunk],
                                    self.tok.pad_token_id)
                for b, i in enumerate(chunk):
                    prompt, completion = seqs[i]
                    at = len(prompt) - cuts[i] - 1              # the hidden state before a token predicts it
                    lp = self._raw_logprobs(hidden[b, at:at + len(completion)], torch.tensor(completion, device=self.device))
                    out.append((i, float(lp.double().sum())))
        return out

    def sample_logprob(self, prompts: Sequence[str], token_ids: Sequence[Sequence[int]]) -> List[float]:
        """Log-probability that converse() samples exactly these tokens after the prompt; -inf when the truncated
        distribution cannot produce them."""
        return self._score([(self.encode(p), list(c)) for p, c in zip(prompts, token_ids)], self._sampling_logprobs)

    def completion_ids(self, text: str) -> Tuple[int, ...]:
        """The tokens of a text followed by the end token."""
        return tuple(self.encode(text)) + (int(self.tok.eos_token_id),)

    def _readout(self, h):
        w = self.head.weight[self.read_ids].float()
        z = torch.nn.functional.linear(h.float(), w)
        return self.readout_scale * (z[:, 0] - z[:, 1])

    @on_gpu
    @torch.no_grad()
    def read(self, samples: Sequence[Sample]) -> List[List[float]]:
        """The readings of every sample: scale * (logit of the plus token - logit of the minus token)."""
        out: List[List[float]] = [[] for _ in samples]
        self.model.eval()
        index = [i for i, s in enumerate(samples) if s.reads]
        for chunk in self._batches([samples[i] for i in index], self.gen_tokens):
            chunk = [index[j] for j in chunk]
            ids, mask, position, columns = self._pack([samples[i] for i in chunk])
            hidden = self._hidden(ids, mask, position)
            rows = [b for b, at in enumerate(columns) for _ in at]
            v = self._readout(hidden[torch.tensor(rows, device=self.device),
                                     torch.tensor([c for at in columns for c in at], device=self.device)])
            for b, value in zip(rows, v.tolist()):
                out[chunk[b]].append(value)
            del hidden, mask
        return out

    # ---- update -----------------------------------------------------------------------------------------------
    @on_gpu
    def update(self, samples: Sequence[Sample], clip_eps: float = 0.2, epochs: int = 2, value_coef: float = 0.5,
               max_grad_norm: float = 1.0, max_seq_tokens: int = 16384) -> Dict[str, float]:
        """loss = - mean over replies [ mean over tokens min(r * A, clip(r, 1 - eps, 1 + eps) * A) ]
               + value_coef * mean over readings (V - target)^2

        Every token of a reply shares its advantage A, and a reply counts once whatever its length. The sampled tokens are
        trained on as they are: the end token is among them only if it was sampled, so a reply cut at the length limit gets no
        stop. r is the ratio of the current to the pre-update token probability, both under the distribution that converse()
        samples from (temperature, top-k, reserved tokens removed, and for the Planner the format of its plans). `epochs` optimiser
        steps are taken on the batch; in the first one r = 1, so the old log-probabilities are simply recorded there, together with
        the set of tokens that could be drawn at every position. Later steps keep that set: it is where the tokens were drawn from, and
        a set that moves with the parameters would give ratios of exactly 0 without a gradient.
        """
        assert self.trainable, "this Policy was loaded for inference only"
        with self.shards.updating() if self.shards else nullcontext():
            return self._update(samples, clip_eps, epochs, value_coef, max_grad_norm, max_seq_tokens)

    def _update(self, samples, clip_eps, epochs, value_coef, max_grad_norm, max_seq_tokens) -> Dict[str, float]:
        kept, skipped = [], 0
        for s in samples:
            replies = [r for r in s.replies if abs(r[2]) > 1e-8]
            if len(s.ids) > max_seq_tokens:         # does not happen to Workers, who hand in their report before
                skipped += 1
            elif replies or s.reads:
                kept.append(Sample(s.role, s.ids, replies, s.reads, s.forms))
        count_pi, count_v = sum(len(s.replies) for s in kept), sum(len(s.reads) for s in kept)
        n_pi, n_v = max(1, sum(len(s.replies) for s in samples)), max(1, count_v)       # a credit of exactly 0 (DONE) counts, too
        n_tokens = [sum(e - a for a, e, _ in s.replies) for s in kept]
        batches = self._batches(kept, self.train_tokens, rows=n_tokens)
        everything = batches
        if self.crew:           # every process takes some of the batches, and all of them equally many: the layers are opened together
            dealt = self.crew.deal([len(c) * max(kept[i].size for i in c) for c in batches], range(self.crew.size))
            batches = [batches[j] for j in dealt[self.crew.rank]]
            batches += [[]] * (max(len(d) for d in dealt.values()) - len(batches))
        old: Dict[int, torch.Tensor] = {}           # per micro-batch: log-probabilities before the update
        supports: Dict[int, List] = {}              # per micro-batch: the sets the tokens were drawn from
        support_added = 0
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "grad_norm": 0.0, "clip_frac": 0.0, "approx_kl": 0.0}
        self.model.train()
        for epoch in range(epochs):
            for p in self.params:
                p.grad = None
            self.opt.zero_grad(set_to_none=True)
            loss_pi_sum = loss_v_sum = 0.0
            clipped = 0
            kl = 0.0
            finite = True
            for j, chunk in enumerate(batches):
                # an empty batch: a pass that only keeps in step with the other processes
                ids, mask, position, columns = self._pack([kept[i] for i in chunk] or [Sample("", [self.tok.pad_token_id])])
                hidden = self._hidden(ids, mask, position)
                rows, cols, targets, made, adv, inv_len, vrows, vcols, vtargets = [], [], [], [], [], [], [], [], []
                for b, i in enumerate(chunk):
                    s = kept[i]
                    for start, end, a in s.replies:     # the hidden state before a token predicts it
                        rows += [b] * (end - start)
                        cols += range(start - 1, end - 1)
                        targets += s.ids[start:end]
                        if j not in supports:
                            form = s.forms.get(start)
                            made += [form and (s.ids[start:t], form) for t in range(start, end)]
                        adv += [a] * (end - start)
                        inv_len += [1.0 / (end - start)] * (end - start)
                    vrows += [b] * len(s.reads)
                    vcols += columns[b]
                    vtargets += [r.target for r in s.reads]
                loss = hidden.new_zeros((), dtype=torch.float32)
                if rows:
                    h = hidden[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)]
                    logp, supports[j], added = self._reply_logprobs(h, torch.tensor(targets, device=self.device), supports.get(j), made)
                    support_added += added
                    if epoch == 0:
                        old[j] = logp.detach().cpu()
                    old_lp = old[j].to(self.device)
                    A = torch.tensor(adv, device=self.device, dtype=torch.float32)
                    w = torch.tensor(inv_len, device=self.device, dtype=torch.float32)
                    ratio = torch.exp(logp - old_lp)
                    surrogate = torch.minimum(ratio * A, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A)
                    loss_pi = -(surrogate * w).sum() / n_pi
                    loss = loss + loss_pi
                    loss_pi_sum += float(loss_pi.detach())
                    clipped += int(((ratio.detach() - 1.0).abs() > clip_eps).sum())
                    kl += float((old_lp - logp.detach()).sum())
                if vrows:
                    v = self._readout(hidden[torch.tensor(vrows, device=self.device), torch.tensor(vcols, device=self.device)])
                    target = torch.tensor(vtargets, device=self.device, dtype=torch.float32)
                    loss_v = value_coef * ((v - target) ** 2).sum() / n_v
                    loss = loss + loss_v
                    loss_v_sum += float(loss_v.detach())
                if self.shards:
                    loss = loss + 0.0 * hidden.float().sum()        # every layer gets a gradient in every process
                if not torch.isfinite(loss):
                    finite = False                  # the others do not know yet
                    if not self.crew:
                        raise FloatingPointError("non-finite loss")
                if self.shards:
                    with explicit_kv_sdpa(self.explicit_kv):
                        self.shards.run_backward(loss)
                elif loss.requires_grad:
                    # gradient checkpointing re-runs the forward pass inside backward(): it must take the same path
                    with explicit_kv_sdpa(self.explicit_kv):
                        loss.backward()
                del hidden, loss, mask
            if self.crew:
                bad, loss_pi_sum, loss_v_sum, clipped, kl = self.crew.total([not finite, loss_pi_sum, loss_v_sum, clipped, kl])
                if bad:
                    raise FloatingPointError("non-finite loss")
            stats["grad_norm"] = self._step(max_grad_norm) if batches else 0.0
            stats["loss_pi"], stats["loss_v"] = loss_pi_sum, loss_v_sum
            stats["clip_frac"] = clipped / max(1, sum(n_tokens))
            stats["approx_kl"] = kl / max(1, sum(n_tokens))
        if self.crew:
            support_added = int(self.crew.total([support_added])[0])
        stats.update({"policy_steps": count_pi, "value_rows": count_v, "skipped": skipped, "epochs": epochs,
                      "sequences": len(kept), "policy_tokens": sum(n_tokens), "support_added": support_added,
                      "forward_tokens": sum(len(c) * max(kept[i].size for i in c) for c in everything)})
        return stats

    def _step(self, max_grad_norm: float) -> float:
        if self.shards:
            return self.shards.step(self.opt, max_grad_norm)
        if not self.lora:
            for p, m in zip(self.params, self.master):
                m.grad = None if p.grad is None else p.grad.detach().to(m.device, torch.float32, non_blocking=True)
                p.grad = None
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        grads = [m for m in self.master if m.grad is not None]
        if not grads:
            return 0.0
        gnorm = float(torch.nn.utils.clip_grad_norm_(grads, max_grad_norm))
        if gnorm != gnorm or gnorm == float("inf"):
            raise FloatingPointError("non-finite gradient")
        self.opt.step()
        if not self.lora:
            self.changed = True
            with torch.no_grad():
                for p, m in zip(self.params, self.master):
                    p.copy_(m.to(p.device, p.dtype, non_blocking=True))
        return gnorm

    # ---- checkpoints ------------------------------------------------------------------------------------------
    def save(self, path: str, with_master: bool = False) -> str:
        """The whole model, or with LoRA only the small matrices and where the released model is."""
        os.makedirs(path, exist_ok=True)
        if self.shards:                 # all processes together; the state holds no second copy of the model
            if with_master:
                self.shards.save_state(path, self.opt)
            else:
                self.shards.save_model(path)
                if self.crew.first:
                    self.tok.save_pretrained(path)
            return path
        self.tok.save_pretrained(path)
        if self.lora:
            from safetensors.torch import save_file

            save_file({name: p.detach().cpu().contiguous() for name, p in self.lora.items()}, os.path.join(path, LORA_FILE))
            with open(os.path.join(path, LORA_INFO), "w") as f:
                json.dump(self.lora_from, f, indent=1)
        else:
            self.model.save_pretrained(path)
        if with_master and self.trainable:
            masters = [] if self.lora else [m.detach().cpu() for m in self.master]
            torch.save({"master": masters, "opt": self.opt.state_dict()}, os.path.join(path, MASTER_FILE))
        return path

    def _load_lora(self, path: str) -> None:
        from safetensors.torch import load_file

        state = load_file(os.path.join(path, LORA_FILE))
        assert set(state) == set(self.lora), "{} was not saved by this model".format(path)
        with torch.no_grad():
            for name, p in self.lora.items():
                p.copy_(state[name].to(p.device, p.dtype))

    def load(self, path: str) -> None:
        """Restore a state written by save(); with the master file the optimiser state is restored too."""
        if self.shards:
            return self.shards.load_state(path, self.opt)
        if self.lora:
            self._load_lora(path)
        else:
            self._load_weights(path)
        master_path = os.path.join(path, MASTER_FILE)
        if not self.trainable:
            return
        with torch.no_grad():
            if os.path.exists(master_path):
                saved = torch.load(master_path, map_location="cpu")
                self.opt.load_state_dict(saved["opt"])
                if not self.lora:
                    assert len(saved["master"]) == len(self.master)
                    for p, m, s in zip(self.params, self.master, saved["master"]):
                        m.copy_(s)
                        p.copy_(m.to(p.device, p.dtype))
            elif not self.lora:
                for p, m in zip(self.params, self.master):
                    m.copy_(p.float())

    def _load_weights(self, path: str) -> None:
        from safetensors.torch import load_file

        state = {}
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            state.update(load_file(f))
        self.changed = True
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                key = name if name in state else None
                if key is None and name.endswith("lm_head.weight"):
                    tied = [k for k in state if k.endswith("embed_tokens.weight") or k.endswith("wte.weight")]
                    key = tied[0] if tied else None
                assert key is not None, "checkpoint {} lacks {}".format(path, name)
                p.copy_(state[key].to(p.device, p.dtype))
