"""Mixture-of-experts layers of the Planner, SearchSwarm-30B-A3B (Qwen3-MoE), that are quick for few tokens.

The library sends the tokens of a layer to its 128 experts one expert after the other. In 48 layers these are about 6,000 separate
steps per forward pass, and while plans are being written every pass has just one token per conversation. Here the weights of the
experts are stacked, and all experts work at once as long as there are few tokens. Same result (tests/test_policy_torch.py).
The stacked weights are trained themselves on many GPUs (shards.py); with LoRA they stay as they are (lora.py).
"""
from __future__ import annotations

import torch

FEW = 1024          # tokens of a forward pass up to which all experts work at once
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class Experts(torch.nn.Module):
    """Takes the place of one Qwen3MoeSparseMoeBlock."""

    def __init__(self, block):
        super().__init__()
        self.gate, self.top_k, self.normalise, self.act = block.gate, block.top_k, block.norm_topk_prob, block.experts[0].act_fn
        self.scale = 0.0                # of the matrices of lora.py; 0: there are none
        for name in PROJECTIONS:                                        # experts x in x out
            stacked = torch.stack([getattr(e, name).weight.data.T for e in block.experts])
            setattr(self, name, torch.nn.Parameter(stacked, requires_grad=False))

    def _project(self, name, x, which):
        whole = isinstance(which, slice)
        out = x @ (getattr(self, name) if whole else self._apart[name][which])
        if self.scale:
            a, b = ((getattr(self, name + end) if whole else self._apart[name + end][which]).to(x.dtype) for end in ("_A", "_B"))
            out = out + (x @ a) @ b * self.scale
        return out

    def _work(self, x, which):
        return self._project("down_proj", self.act(self._project("gate_proj", x, which)) * self._project("up_proj", x, which), which)

    def forward(self, hidden):
        x = hidden.reshape(-1, hidden.shape[-1])
        share, expert = torch.softmax(self.gate(x), -1, dtype=torch.float32).topk(self.top_k, dim=-1)
        if self.normalise:
            share = share / share.sum(-1, keepdim=True)
        expert, order = expert.flatten().sort(stable=True)              # every token is with top_k experts; sorted by expert
        token, share = order // self.top_k, share.flatten()[order, None].to(x.dtype)
        count = torch.bincount(expert, minlength=len(self.gate_proj))
        begin = count.cumsum(0) - count
        out = torch.zeros_like(x)
        if len(x) <= FEW:                                               # one row of tokens per expert, padded
            place = torch.arange(len(expert), device=x.device) - begin[expert]
            rows = x.new_zeros((len(count), int(count.max()), x.shape[1]))
            rows[expert, place] = x[token]
            out.index_add_(0, token, self._work(rows, slice(None))[expert, place] * share)
        else:
            # taken apart once: picking single experts from the stack would cost a gradient of the size of the stack for each
            self._apart = {name: p.unbind(0) for name, p in self._parameters.items()}
            for e, (a, n) in enumerate(zip(begin.tolist(), count.tolist())):
                if n:
                    out.index_add_(0, token[a:a + n], self._work(x[token[a:a + n]], e) * share[a:a + n])
            self._apart = {}
        return out.reshape(hidden.shape)


def stack_experts(model) -> int:
    """Replace the mixture-of-experts layers of a model in place; returns how many there were."""
    layers = [m for m in model.modules() if isinstance(getattr(getattr(m, "mlp", None), "experts", None), torch.nn.ModuleList)]
    for m in layers:
        m.mlp = Experts(m.mlp)
    return len(layers)
