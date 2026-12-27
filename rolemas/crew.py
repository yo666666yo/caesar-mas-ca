"""Many GPUs: one process per GPU, started by torchrun (scripts/run_train.sh).

Every process runs the same program and holds the same trajectories. Whenever a model has work to do (write replies, score sets of
reports, take readings), the pieces are dealt out to the processes that hold this model, and the results are exchanged, so that
afterwards all processes know the same again. About one GPU in eight holds the Planner; every other one holds the Workers and the
Aggregator. The updates use all GPUs for both models (shards.py).
"""
from __future__ import annotations

import os
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence

from .sequences import Conversation

PATIENCE = timedelta(hours=6)       # how long a process waits for the others
CREW_FROM = 6                       # GPUs from which on a training is divided among them; with fewer the 30B Planner does not fit


def planners(size: int) -> int:
    """How many processes hold the Planner: the first ones."""
    return max(1, round(size / 8))


class Crew:
    def __init__(self, device: str = "cuda"):
        import torch
        import torch.distributed as dist

        self.dist, self.torch = dist, torch
        self.rank, self.size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        cuda = device.startswith("cuda")
        self.device = "cuda:{}".format(int(os.environ.get("LOCAL_RANK", 0))) if cuda else device
        if cuda:
            torch.cuda.set_device(self.device)
        dist.init_process_group("nccl" if cuda else "gloo", timeout=PATIENCE)
        self.talk = dist.new_group(backend="gloo", timeout=PATIENCE)            # for Python objects, through CPU memory
        n = planners(self.size)
        self.holds = {"planner": list(range(n)), "worker": list(range(n, self.size))}
        self.holds["aggregator"] = self.holds["worker"]

    @property
    def first(self) -> bool:
        return self.rank == 0

    def gather(self, thing: Any) -> List[Any]:
        """What every process has, in the order of the processes."""
        out = [None] * self.size
        self.dist.all_gather_object(out, thing, group=self.talk)
        return out

    def wait(self) -> None:
        self.dist.barrier(group=self.talk)

    def total(self, values: Sequence[float]) -> List[float]:
        """The sums over all processes."""
        return [sum(column) for column in zip(*self.gather(list(values)))]

    def check_same(self, thing: Any) -> None:
        if any(other != thing for other in self.gather(thing)):
            raise RuntimeError("the processes no longer agree about the trajectories")

    def deal(self, costs: Sequence[float], ranks: Sequence[int]) -> Dict[int, List[int]]:
        """Which process does which piece: the most expensive first, each to the process that has the least to do."""
        load, out = {r: 0.0 for r in ranks}, {r: [] for r in ranks}
        for i in sorted(range(len(costs)), key=lambda i: -costs[i]):
            r = min(ranks, key=lambda r: (load[r], r))
            out[r].append(i)
            load[r] += costs[i]
        return out

    def share(self, who: str, costs: Sequence[float], work: Callable[[List[int]], Sequence[Any]]) -> Dict[int, Any]:
        """work(indices) does some of the pieces and returns one result for each. -> the results of the other processes, by index"""
        mine = self.deal(costs, self.holds[who]).get(self.rank, [])
        done = dict(zip(mine, work(mine))) if mine else {}
        return {i: result for r, part in enumerate(self.gather(done)) if r != self.rank for i, result in part.items()}


def renew(chat: Conversation, ids: List[int], replies: List) -> None:
    """Bring a conversation up to date; the replies that were there before stay the same objects."""
    chat.ids[:] = ids
    chat.replies += replies[len(chat.replies):]


class Member:
    """A model of the crew, used like a Policy by the team and by the credit code. Every process must call it with the same work."""

    exchanges = True                            # see Role.converse

    def __init__(self, policy, crew: Crew, who: str):
        self.policy, self.crew, self.who = policy, crew, who

    def __getattr__(self, name):                # chat, encode, clip, template, enable_thinking, update, save, load
        return getattr(self.policy, name)

    def converse(self, chats: Sequence[Conversation], act: Callable, max_new: int, greedy: bool = False,
                 items: Optional[Sequence] = None) -> None:
        """items: the objects act() writes to, one per conversation, which each holds as .chat; they are exchanged as a whole."""
        def work(mine):
            self.policy.converse([chats[i] for i in mine], lambda done: act([(mine[j], c) for j, c in done]), max_new, greedy)
            return [items[i] if items else (chats[i].ids, chats[i].replies) for i in mine]
        self.policy.ready()
        for i, new in self.crew.share(self.who, [len(c.ids) for c in chats], work).items():
            if items:
                chat = items[i].chat
                chat.ids[:], chat.replies[:] = new.chat.ids, new.chat.replies
                items[i].__dict__.update(new.__dict__)
                items[i].chat = chat
            else:
                renew(chats[i], *new)

    def logprob(self, prompts, completions, alike=None) -> List[float]:
        self.policy.ready()
        groups: Dict[int, List[int]] = {}
        for i, a in enumerate(alike if alike is not None else range(len(prompts))):
            groups.setdefault(a, []).append(i)
        index, out = list(groups.values()), [0.0] * len(prompts)

        def work(mine):
            some = [(g, i) for g in mine for i in index[g]]
            values = self.policy.logprob([prompts[i] for _, i in some], [completions[i] for _, i in some], [g for g, _ in some])
            for (_, i), v in zip(some, values):
                out[i] = v
            return [[out[i] for i in index[g]] for g in mine]
        for g, values in self.crew.share(self.who, [sum(len(prompts[i]) for i in g) for g in index], work).items():
            for i, v in zip(index[g], values):
                out[i] = v
        return out

    def read(self, samples) -> List[List[float]]:
        self.policy.ready()
        out: List[List[float]] = [[] for _ in samples]

        def work(mine):
            for i, v in zip(mine, self.policy.read([samples[i] for i in mine])):
                out[i] = v
            return [out[i] for i in mine]
        for i, v in self.crew.share(self.who, [s.size for s in samples], work).items():
            out[i] = v
        return out
