"""The shared model: batched generation, forward-only scoring and the clipped update.

One causal language model plays every role (the role is the prompt) and also produces the reading: two reserved
vocabulary entries are never sampled, and the difference of their logits at the end of a reading context is the
reading (the SAPO parameterisation). There is no critic network.

    generate(prompts, max_new, greedy)                      sampling with temperature / top-k, reserved tokens suppressed
    logprob(prompts, completions, add_eos, temperature, top_k)   sum of token log-probabilities, forward only
    read(contexts)                                          readings, forward only
    update(policy_samples, value_samples, ...)              PPO clipped objective + reading regression

Full-parameter training as in the lab's earlier runs: the bf16 model lives on the GPU; with offload=True the fp32
master weights and the AdamW moments live in (pinned) CPU memory, and the optimiser step runs there.
"""
from __future__ import annotations

import glob
import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import torch

from .policy_batches import budget_batches

MASTER_FILE = "master_fp32.pt"
MAX_COMPLETION = 384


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


class Policy:
    def __init__(self, model_path: str, lr: float = 1e-6, seed: int = 0, device: str = "cuda",
                 offload: bool = False, grad_ckpt: bool = True, weight_decay: float = 0.0,
                 train_tokens: int = 16384, gen_tokens: int = 128_000, row_budget: int = 3072,
                 trainable: bool = True, readout_plus: str = "<|box_start|>", readout_minus: str = "<|box_end|>",
                 readout_scale: float = 1.0, temperature: float = 1.0, top_k: int = 20,
                 enable_thinking: bool = False, explicit_kv: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model_path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
        except TypeError:       # transformers older than 4.56 names the argument torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device)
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
        self.model.config.use_cache = False
        if self.grad_ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.params = list(self.model.parameters())
        if trainable:
            for p in self.params:
                p.requires_grad_(True)
            where = "cpu" if offload else device
            self.master = [p.detach().to(where, torch.float32).clone() for p in self.params]
            if offload and torch.cuda.is_available():
                self.master = [m.pin_memory() for m in self.master]
            for m in self.master:
                m.requires_grad_(True)
            self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, foreach=True)
        else:
            for p in self.params:
                p.requires_grad_(False)
            self.model.eval()

    def _single_token(self, token: str) -> int:
        ids = self.tok(token, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError("readout token {!r} is not a single vocabulary entry of this tokenizer (got {}); "
                             "set readout_plus / readout_minus to two unused special tokens".format(token, ids))
        return int(ids[0])

    # ---- prompts ----------------------------------------------------------------------------------------------
    def chat(self, messages: List[Dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=self.enable_thinking)

    def count_tokens(self, texts: Sequence[str]) -> int:
        texts = [t for t in texts if t]
        return sum(len(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]) if texts else 0

    def _encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _pad(self, rows: Sequence[List[int]]):
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for b, r in enumerate(rows):
            ids[b, :len(r)] = torch.tensor(r, dtype=torch.long)
            att[b, :len(r)] = 1
        return ids.to(self.device), att.to(self.device)

    def _hidden(self, ids, att):
        with explicit_kv_sdpa(self.explicit_kv):
            return self.body(input_ids=ids, attention_mask=att).last_hidden_state

    # ---- generation -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: List[str], max_new: int, greedy: bool = False) -> List[str]:
        if not prompts:
            return []
        model = self.model
        was_training = model.training
        model.eval()
        if self.grad_ckpt:
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        self.tok.padding_side = "left"
        ids = [self._encode(p) for p in prompts]
        out: List[Optional[str]] = [None] * len(prompts)
        sample = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=self.temperature,
                                                           top_k=self.top_k, top_p=1.0)
        try:
            for chunk in budget_batches([len(x) + max_new for x in ids], self.gen_tokens):
                for i, text in zip(chunk, self._generate_chunk([ids[i] for i in chunk], max_new, sample)):
                    out[i] = text
        finally:
            self.tok.padding_side = "right"
            model.config.use_cache = False
            if self.grad_ckpt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if was_training:
                model.train()
        return out  # type: ignore[return-value]

    def _generate_chunk(self, chunk_ids, max_new, sample):
        """One padded generate call; when the kernel or the memory rejects the batch it is split in half."""
        enc = self.tok.pad({"input_ids": chunk_ids}, return_tensors="pt").to(self.device)
        try:
            with explicit_kv_sdpa(self.explicit_kv):
                gen = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id,
                                          use_cache=True, suppress_tokens=list(self.read_ids), **sample)
        except RuntimeError as exc:
            if len(chunk_ids) == 1:
                raise
            print("[generate] split a batch of {} after: {}".format(len(chunk_ids), str(exc)[:200]), flush=True)
            del enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            half = len(chunk_ids) // 2
            return (self._generate_chunk(chunk_ids[:half], max_new, sample)
                    + self._generate_chunk(chunk_ids[half:], max_new, sample))
        return self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    # ---- forward-only scoring -----------------------------------------------------------------------------------
    def _token_logprobs(self, h, targets, temperature: float = 1.0, top_k: int = 0):
        """log-probability of each target under the (optionally tempered and top-k truncated) next-token
        distribution, with the reserved readout tokens removed, as in generation."""
        logits = self.head(h).float()
        if temperature != 1.0:
            logits = logits / temperature
        if temperature != 1.0 or top_k:
            logits[:, self.read_ids] = float("-inf")
        if top_k and top_k < logits.shape[-1]:
            kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)

    @torch.no_grad()
    def logprob(self, prompts: Sequence[str], completions: Sequence[str], add_eos: bool = False,
                temperature: float = 1.0, top_k: int = 0) -> List[float]:
        """Sum of the log-probabilities of the completion tokens given the prompt (plus the end token when
        add_eos). With temperature / top_k it is the probability under the distribution that was sampled from;
        a completion that the truncated distribution cannot produce gets -inf."""
        eos = self.tok.eos_token if add_eos else ""
        seqs = [(self._encode(p), self._encode(c + eos)) for p, c in zip(prompts, completions)]
        out = [0.0] * len(seqs)
        self.model.eval()
        keep = [i for i, (_, c) in enumerate(seqs) if c]
        for chunk in budget_batches([len(seqs[i][0]) + len(seqs[i][1]) for i in keep], self.gen_tokens):
            chunk = [keep[j] for j in chunk]
            ids, att = self._pad([seqs[i][0] + seqs[i][1] for i in chunk])
            hidden = self._hidden(ids, att)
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
                lp = self._token_logprobs(hidden[r, col], tgt, temperature, top_k)
                sums.index_add_(0, torch.tensor(owner[s:s + 1024], device=self.device), lp.double())
            for b, i in enumerate(chunk):
                out[i] = float(sums[b])
            del hidden
        return out

    def _readout(self, h):
        w = self.head.weight[self.read_ids].float()
        z = torch.nn.functional.linear(h.float(), w)
        return self.readout_scale * (z[:, 0] - z[:, 1])

    @torch.no_grad()
    def read(self, contexts: Sequence[str]) -> List[float]:
        """The reading at the end of each context: scale * (logit of the plus token - logit of the minus token)."""
        seqs = [self._encode(c) for c in contexts]
        out = [0.0] * len(seqs)
        self.model.eval()
        for chunk in budget_batches([len(s) for s in seqs], self.gen_tokens):
            ids, att = self._pad([seqs[i] for i in chunk])
            hidden = self._hidden(ids, att)
            last = torch.tensor([len(seqs[i]) - 1 for i in chunk], device=self.device)
            v = self._readout(hidden[torch.arange(len(chunk), device=self.device), last])
            for b, i in enumerate(chunk):
                out[i] = float(v[b])
            del hidden
        return out

    # ---- update -----------------------------------------------------------------------------------------------
    def update(self, policy_samples: Sequence[Tuple[str, str, float]], value_samples: Sequence[Tuple[str, float]],
               clip_eps: float = 0.2, epochs: int = 2, value_coef: float = 0.5, max_grad_norm: float = 1.0,
               max_seq_tokens: int = 8192) -> Dict[str, float]:
        """policy_samples: (prompt, completion, advantage); every token of a completion shares its advantage and
        a completion counts once whatever its length. value_samples: (reading context, target).

        loss = - mean_steps [ mean_tokens min(r * A, clip(r, 1 - eps, 1 + eps) * A) ]  +  value_coef * mean (V - target)^2

        with r the ratio of the current to the pre-update token probability. `epochs` optimiser steps are taken
        on the batch; in the first one r = 1, so the old log-probabilities are simply recorded there.
        """
        assert self.trainable, "this Policy was loaded for inference only"
        eos = self.tok.eos_token
        seqs: List[Tuple[str, List[int], List[int], float]] = []
        skipped = 0
        for p, c, a in policy_samples:
            if abs(a) <= 1e-8:
                continue
            pi, ci = self._encode(p), self._encode(c + eos)[:MAX_COMPLETION]
            if not pi or not ci or len(pi) + len(ci) > max_seq_tokens:
                skipped += 1
                continue
            seqs.append(("pi", pi, ci, float(a)))
        for ctx, target in value_samples:
            ids = self._encode(ctx)
            if not ids or len(ids) > max_seq_tokens:
                skipped += 1
                continue
            seqs.append(("v", ids, [], float(target)))
        count_pi = sum(1 for s in seqs if s[0] == "pi")
        count_v = len(seqs) - count_pi
        n_pi, n_v = max(1, count_pi), max(1, count_v)
        batches = budget_batches([len(s[1]) + len(s[2]) for s in seqs], self.train_tokens,
                                 rows=[len(s[2]) for s in seqs], row_budget=self.row_budget)
        old: Dict[int, torch.Tensor] = {}
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "grad_norm": 0.0, "clip_frac": 0.0, "approx_kl": 0.0}
        self.model.train()
        for epoch in range(epochs):
            for p in self.params:
                p.grad = None
            self.opt.zero_grad(set_to_none=True)
            loss_pi_sum = loss_v_sum = 0.0
            clipped = n_tokens = 0
            kl = 0.0
            for chunk in batches:
                ids, att = self._pad([seqs[i][1] + seqs[i][2] for i in chunk])
                hidden = self._hidden(ids, att)
                rows, cols, targets, adv, inv_len, vrows, vcols, vtargets = [], [], [], [], [], [], [], []
                spans = []
                for b, i in enumerate(chunk):
                    kind, p, c, number = seqs[i]
                    if kind == "pi":
                        spans.append((i, len(rows), len(c)))
                        for t in range(len(c)):
                            rows.append(b)
                            cols.append(len(p) + t - 1)
                            targets.append(c[t])
                            adv.append(number)
                            inv_len.append(1.0 / len(c))
                    else:
                        vrows.append(b)
                        vcols.append(len(p) - 1)
                        vtargets.append(number)
                loss = hidden.new_zeros((), dtype=torch.float32)
                if rows:
                    h = hidden[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)]
                    logp = self._token_logprobs(h, torch.tensor(targets, device=self.device))
                    if epoch == 0:
                        for i, start, n in spans:
                            old[i] = logp[start:start + n].detach().cpu()
                    old_lp = torch.cat([old[i] for i, _, _ in spans]).to(self.device)
                    A = torch.tensor(adv, device=self.device, dtype=torch.float32)
                    w = torch.tensor(inv_len, device=self.device, dtype=torch.float32)
                    ratio = torch.exp(logp - old_lp)
                    surrogate = torch.minimum(ratio * A, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A)
                    loss_pi = -(surrogate * w).sum() / n_pi
                    loss = loss + loss_pi
                    loss_pi_sum += float(loss_pi.detach())
                    clipped += int(((ratio.detach() - 1.0).abs() > clip_eps).sum())
                    kl += float((old_lp - logp.detach()).sum())
                    n_tokens += len(rows)
                if vrows:
                    hv = hidden[torch.tensor(vrows, device=self.device), torch.tensor(vcols, device=self.device)]
                    v = self._readout(hv)
                    target = torch.tensor(vtargets, device=self.device, dtype=torch.float32)
                    loss_v = value_coef * ((v - target) ** 2).sum() / n_v
                    loss = loss + loss_v
                    loss_v_sum += float(loss_v.detach())
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                if loss.requires_grad:
                    # gradient checkpointing re-runs the forward pass inside backward(): it must take the same path
                    with explicit_kv_sdpa(self.explicit_kv):
                        loss.backward()
                del hidden, loss
            stats["grad_norm"] = self._step(max_grad_norm)
            stats["loss_pi"], stats["loss_v"] = loss_pi_sum, loss_v_sum
            stats["clip_frac"] = clipped / max(1, n_tokens)
            stats["approx_kl"] = kl / max(1, n_tokens)
        stats.update({"policy_steps": count_pi, "value_rows": count_v, "skipped": skipped, "epochs": epochs})
        return stats

    def _step(self, max_grad_norm: float) -> float:
        for p, m in zip(self.params, self.master):
            m.grad = None if p.grad is None else p.grad.detach().to(m.device, torch.float32, non_blocking=True)
            p.grad = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        grads = [m for m in self.master if m.grad is not None]
        if not grads:
            return 0.0
        gnorm = float(torch.nn.utils.clip_grad_norm_(grads, max_grad_norm))
        if gnorm != gnorm or gnorm == float("inf"):
            raise FloatingPointError("non-finite gradient")
        self.opt.step()
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                p.copy_(m.to(p.device, p.dtype, non_blocking=True))
        return gnorm

    # ---- checkpoints ------------------------------------------------------------------------------------------
    def save(self, path: str, with_master: bool = False) -> str:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        if with_master and self.trainable:
            torch.save({"master": [m.detach().cpu() for m in self.master], "opt": self.opt.state_dict()},
                       os.path.join(path, MASTER_FILE))
        return path

    def load(self, path: str) -> None:
        """Restore a state written by save(); with the master file the optimiser state is restored too."""
        from safetensors.torch import load_file

        state = {}
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            state.update(load_file(f))
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                key = name if name in state else None
                if key is None and name.endswith("lm_head.weight"):
                    tied = [k for k in state if k.endswith("embed_tokens.weight") or k.endswith("wte.weight")]
                    key = tied[0] if tied else None
                assert key is not None, "checkpoint {} lacks {}".format(path, name)
                p.copy_(state[key].to(p.device, p.dtype))
        if not self.trainable:
            return
        master_path = os.path.join(path, MASTER_FILE)
        with torch.no_grad():
            if os.path.exists(master_path):
                saved = torch.load(master_path, map_location="cpu")
                assert len(saved["master"]) == len(self.master)
                for m, s in zip(self.master, saved["master"]):
                    m.copy_(s)
                self.opt.load_state_dict(saved["opt"])
                for p, m in zip(self.params, self.master):
                    p.copy_(m.to(p.device, p.dtype))
            else:
                for p, m in zip(self.params, self.master):
                    m.copy_(p.float())
