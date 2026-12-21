"""LoRA (Hu et al., 2022) for the Planner. Training all parameters of a 30B model would take several hundred GB of GPU memory.

The weights of the released model stay as they are. Next to every projection of the attention and of the feed-forward layers there
is a product of two small matrices, A B, and only these are trained. In a mixture-of-experts layer every expert has its own pair;
each token passes through top_k experts, so their rank is divided by top_k. A and B are kept in fp32 and are never added to the
weights: those are bf16, in which so small a change would mostly be rounded away. A trained Planner therefore computes in the
evaluation what it computed in the training.

    add_lora(model, rank, alpha)    the output of each projection becomes  x W + (alpha / rank) * (x A) B,  with B = 0 at first
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from .experts import PROJECTIONS, Experts


def _pair(*shape: int, rank: int):
    """A: ... x in x rank, random as in the reference implementation; B: ... x rank x out, zeros."""
    *more, wide, out = shape
    a = torch.empty(*more, wide, rank, dtype=torch.float32).uniform_(-1 / math.sqrt(wide), 1 / math.sqrt(wide))
    return torch.nn.Parameter(a), torch.nn.Parameter(torch.zeros(*more, rank, out, dtype=torch.float32))


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int, scale: float):
        super().__init__()
        self.base, self.scale = base, scale
        self.lora_A, self.lora_B = _pair(base.in_features, base.out_features, rank=rank)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.to(x.dtype)) @ self.lora_B.to(x.dtype) * self.scale


def add_lora(model, rank: int, alpha: float) -> Dict[str, torch.nn.Parameter]:
    """Freeze the model and add the matrices; returns them by name. The experts must have been stacked before."""
    for p in model.parameters():
        p.requires_grad_(False)
    before = {id(p) for p in model.parameters()}
    for layer in model.base_model.layers:
        for part, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, PROJECTIONS)):
            if isinstance(part, Experts):
                small = max(1, rank // part.top_k)
                part.scale = alpha / small
                for name in names:
                    a, b = _pair(*getattr(part, name).shape, rank=small)
                    part.register_parameter(name + "_A", a)
                    part.register_parameter(name + "_B", b)
            else:
                for name in names:
                    setattr(part, name, LoRALinear(getattr(part, name), rank, alpha / rank))
    return {name: p for name, p in model.named_parameters() if id(p) not in before}
