"""Training one large model with all its parameters on many GPUs.

The parameters are cut into units: one per layer, and one for the rest (embeddings, last norm, output matrix). Every process owns
an equal part of each unit: the fp32 master weights and the AdamW moments of its part, in CPU memory. That is the only lasting copy.

    open(u)     a unit is put together on the GPU from the parts of all processes, in bf16;  close(u) frees it
    ready()     the processes that use the model for writing and scoring keep all units open
    training    each layer is opened just before it computes, and closed right after. In the backward pass its gradient is summed over
                the processes, every process keeps the part it owns (fp32), and the layer is closed again. So a GPU never holds more than
                about two layers and its own share of the weights and of the gradient.

The result is the update that one process would make with all the samples (tests/test_crew_torch.py).
"""
from __future__ import annotations

import glob
import json
import os
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch

from .experts import PROJECTIONS, Experts


def skeleton(path: str):
    """The model without its weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from .experts import stack_experts

    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    model.base_model.rotary_emb = type(model.base_model.rotary_emb)(config=config)      # computed, not part of the checkpoint
    assert not any(b.is_meta for b in model.buffers())
    if config.tie_word_embeddings:
        model.tie_weights()
    if os.path.exists(os.path.join(path, "generation_config.json")):
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(path)
    stack_experts(model)
    return model


class Checkpoint:
    """The tensors of a model directory, read one by one."""

    def __init__(self, path: str):
        from safetensors import safe_open

        self.where = {}
        for name in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            f = safe_open(name, framework="pt")
            self.where.update({key: f for key in f.keys()})

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.where[key].get_tensor(key)


class Shards:
    def __init__(self, model, path: str, crew, dtype, trainable: bool, holder: bool):
        """holder: this process uses the model for writing and scoring."""
        self.model, self.crew, self.dtype, self.trainable, self.holder = model, crew, dtype, trainable, holder
        self.device = crew.device
        layers = list(model.base_model.layers)
        inside = {id(p): u for u, layer in enumerate(layers) for p in layer.parameters()}
        self.rest = len(layers)
        self.units: List[List[Tuple[str, torch.nn.Parameter, int]]] = [[] for _ in range(len(layers) + 1)]   # (name, parameter, begin)
        length = [0] * len(self.units)
        fresh = {}
        for name, p in model.named_parameters():                        # a tied output matrix is listed once
            u = inside.get(id(p), self.rest)
            self.units[u].append((name, p, length[u]))
            length[u] += p.numel()
        self.part = [-(-n // crew.size) for n in length]                # how much of each unit every process owns
        self.length = length
        self.flat = []
        for u, unit in enumerate(self.units):                           # the parameters of a unit are views of one tensor
            flat = torch.empty(self.part[u] * crew.size, dtype=dtype, device=self.device)
            for k, (name, p, a) in enumerate(unit):
                fresh[id(p)] = torch.nn.Parameter(flat[a:a + p.numel()].view(p.shape), requires_grad=trainable)
                unit[k] = (name, fresh[id(p)], a)
            flat.untyped_storage().resize_(0)
            self.flat.append(flat)
        for m in model.modules():
            for key, p in m._parameters.items():
                if p is not None:
                    m._parameters[key] = fresh[id(p)]
        self.stacked = {name + "." + p for name, m in model.named_modules() if isinstance(m, Experts) for p in PROJECTIONS}
        self.is_open = [False] * len(self.units)
        self.training = self.backward = False
        self.stale = True                                               # the open units are older than the master weights
        self.pieces: List[torch.Tensor] = []
        self.grads: List[torch.Tensor] = []
        checkpoint = Checkpoint(path)
        if trainable:
            self.master = [torch.zeros(n) for n in self.part]
            if torch.cuda.is_available():
                self.master = [m.pin_memory() for m in self.master]
            for u in range(len(self.units)):
                self._read(checkpoint, u, self.master[u], crew.rank * self.part[u])
            for u, layer in enumerate(layers):
                layer.register_forward_pre_hook(lambda m, x, u=u: self.open(u) if self.training and not self.is_open[u] else None)
                layer.register_forward_hook(lambda m, x, y, u=u: self.close(u) if self.training and not self.backward else None)
                for _, p, _ in self.units[u]:
                    p.register_post_accumulate_grad_hook(lambda p, u=u: self._arrived(u))
            self.missing = [len(unit) for unit in self.units]
        elif holder:                                                    # frozen: only those who use it have it
            for u in range(len(self.units)):
                self.flat[u].untyped_storage().resize_(self.flat[u].numel() * self.flat[u].element_size())
                self._read(checkpoint, u, self.flat[u], 0)
                self.is_open[u] = True

    # ---- names in the checkpoint -------------------------------------------------------------------------------
    def _keys(self, name: str, p) -> List[Tuple[str, bool]]:
        """The tensors of the released format that make up a parameter, and whether they are transposed (experts.py)."""
        if name not in self.stacked:
            return [(name, False)]
        layer, projection = name.rsplit(".", 1)
        return [("{}.experts.{}.{}.weight".format(layer, e, projection), True) for e in range(len(p))]

    def _read(self, checkpoint: Checkpoint, u: int, out: torch.Tensor, begin: int) -> None:
        """Fill `out` with what the unit holds from position `begin` on."""
        for name, p, a in self.units[u]:
            keys = self._keys(name, p)
            size = p.numel() // len(keys)
            for i, (key, transposed) in enumerate(keys):
                low, high = max(begin, a + i * size), min(begin + len(out), a + (i + 1) * size)
                if low < high:
                    t = checkpoint[key]
                    assert t.numel() == size, (name, t.shape, p.shape)
                    t = (t.T if transposed else t).reshape(-1)
                    out[low - begin:high - begin].copy_(t[low - a - i * size:high - a - i * size])

    # ---- opening and closing -----------------------------------------------------------------------------------
    @torch.no_grad()
    def open(self, u: int) -> None:
        flat = self.flat[u]
        flat.untyped_storage().resize_(flat.numel() * flat.element_size())
        piece = self.pieces[u] if self.pieces else self.master[u].to(self.device, self.dtype)
        self.crew.dist.all_gather_into_tensor(flat, piece)
        self.is_open[u] = True

    def close(self, u: int) -> None:
        self.flat[u].untyped_storage().resize_(0)
        self.is_open[u] = False

    def ready(self) -> None:
        """All processes together: those that use the model get the current weights."""
        if not (self.trainable and self.stale):
            return
        for u in range(len(self.units)):
            self.open(u)
            if not self.holder:
                self.close(u)
        self.stale = False

    # ---- training ----------------------------------------------------------------------------------------------
    @contextmanager
    def updating(self):
        for u in range(len(self.units)):
            self.close(u)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.pieces = [m.to(self.device, self.dtype) for m in self.master]
        self.grads = [torch.zeros(n, device=self.device) for n in self.part]
        self.training = True
        self.open(self.rest)
        try:
            yield
        finally:
            self.training = self.backward = False
            for u in range(len(self.units)):
                self.close(u)
            for p in self.model.parameters():
                p.grad = None
            self.pieces, self.grads, self.stale = [], [], True
            self.missing = [len(unit) for unit in self.units]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run_backward(self, loss) -> None:
        self.backward = True
        loss.backward()
        self.backward = False
        self._collect(self.rest)

    def _arrived(self, u: int) -> None:
        self.missing[u] -= 1
        if self.missing[u] == 0:
            self.missing[u] = len(self.units[u])
            self._collect(u)
            self.close(u)

    @torch.no_grad()
    def _collect(self, u: int) -> None:
        """The gradient of a unit, summed over the processes; each keeps its own part."""
        whole = torch.zeros(self.part[u] * self.crew.size, device=self.device)
        for _, p, a in self.units[u]:
            if p.grad is not None:
                whole[a:a + p.numel()].copy_(p.grad.reshape(-1))
                p.grad = None
        own = torch.empty_like(self.grads[u])
        self.crew.dist.reduce_scatter_tensor(own, whole)
        self.grads[u] += own

    def step(self, opt, max_grad_norm: float) -> float:
        """One step of the optimiser, on the CPU. Returns the norm of the whole gradient."""
        square = torch.stack([g.double().pow(2).sum() for g in self.grads]).sum()
        self.crew.dist.all_reduce(square)
        norm = float(square) ** 0.5
        if norm != norm or norm == float("inf"):
            raise FloatingPointError("non-finite gradient")
        scale = min(1.0, max_grad_norm / (norm + 1e-6))
        for m, g in zip(self.master, self.grads):
            m.grad = (g * scale).cpu()
            g.zero_()
        opt.step()
        with torch.no_grad():
            for m, piece in zip(self.master, self.pieces):
                m.grad = None
                piece.copy_(m)
        self.close(self.rest)
        self.open(self.rest)
        return norm

    # ---- files -------------------------------------------------------------------------------------------------
    def save_model(self, path: str) -> None:
        """The whole model in the released format, one file per unit, written by the first process."""
        from safetensors.torch import save_file

        where = {}
        for u, unit in enumerate(self.units):
            keep = self.is_open[u]
            self.open(u)                        # by all processes, whether or not they have it already
            if self.crew.first:
                tensors, file = {}, "model-{:05d}-of-{:05d}.safetensors".format(u + 1, len(self.units))
                for name, p, _ in unit:
                    keys = self._keys(name, p)
                    for (key, transposed), t in zip(keys, p.detach().cpu() if len(keys) > 1 else [p.detach().cpu()]):
                        tensors[key] = (t.T if transposed else t).contiguous().clone()
                        where[key] = file
                save_file(tensors, os.path.join(path, file), metadata={"format": "pt"})
            if not keep:
                self.close(u)
        if self.crew.first:
            with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {}, "weight_map": where}, f)
            self.model.config.save_pretrained(path)
            self.model.generation_config.save_pretrained(path)

    def save_state(self, path: str, opt) -> None:
        moments = [opt.state.get(m, {}) for m in self.master]
        torch.save({"master": self.master, "opt": moments, "length": self.length},
                   os.path.join(path, "shard_{:05d}_of_{:05d}.pt".format(self.crew.rank, self.crew.size)))

    def load_state(self, path: str, opt) -> None:
        """The state may come from another number of processes."""
        saved = [torch.load(f, map_location="cpu", mmap=True) for f in sorted(glob.glob(os.path.join(path, "shard_*.pt")))]
        assert saved and all(s["length"] == self.length for s in saved), "{} holds no state of this model".format(path)
        assert len(saved) == int(glob.glob(os.path.join(path, "shard_*.pt"))[0][-8:-3]), "{} is not complete".format(path)
        with torch.no_grad():
            for u, m in enumerate(self.master):
                self._mine([s["master"][u] for s in saved], u, m)
                if saved[0]["opt"][u]:
                    state = {"step": saved[0]["opt"][u]["step"].clone()}
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = torch.zeros_like(m)
                        self._mine([s["opt"][u][key] for s in saved], u, state[key])
                    opt.state[m] = state
        self.stale = True

    def _mine(self, parts: List[torch.Tensor], u: int, out: torch.Tensor) -> None:
        begin, old = self.crew.rank * self.part[u], len(parts[0])
        out.zero_()
        for i, t in enumerate(parts):
            low, high = max(begin, i * old), min(begin + len(out), (i + 1) * old, self.length[u])
            if low < high:
                out[low - begin:high - begin].copy_(t[low - i * old:high - i * old])
