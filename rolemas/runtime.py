"""Small helpers shared by train.py and evaluate.py (no torch)."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

from . import data as D
from . import tools as TL
from .stats import mean, spread  # noqa: F401 - used by train.py and evaluate.py


def derive_seed(*parts) -> int:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:12], 16)


def append_json(path: Path, obj: Dict) -> None:
    with Path(path).open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def question_ids(n: int, seed: int, update: int, batch: int) -> List[int]:
    """The questions of an update: consecutive slices of a seeded permutation, reshuffled every pass over the data.
    Depends only on (seed, update), so two runs with the same seed see the same questions in the same order."""
    epoch, offset = divmod(update * batch, n)
    order = list(range(n))
    random.Random(derive_seed("order", seed, epoch)).shuffle(order)
    ids = order[offset:offset + batch]
    if len(ids) < batch:
        nxt = list(range(n))
        random.Random(derive_seed("order", seed, epoch + 1)).shuffle(nxt)
        ids += nxt[:batch - len(ids)]
    return ids


def load_rows(kind: str, path: str, split: str = "train") -> List[Dict]:
    if kind == "bcp":
        return D.load_bcp_split(path, split)
    if kind == "jsonl":
        return D.load_jsonl(path)
    if kind == "gaia":
        return D.load_gaia(path)
    raise ValueError(kind)


def build_tools(search: str, index: str = "", cache: str = "", max_requests: int = 0):
    """(tools, source) where source selects the wording of the prompts: a fixed corpus or the web."""
    if search == "bm25":
        if not index:
            raise ValueError("--index is required with --search bm25")
        return TL.BM25Tools(index), "corpus"
    web = {"deepseek": TL.DeepSeekTools, "tavily": TL.TavilyTools}
    if search in web:
        if not cache:
            raise ValueError("--cache is required with --search {}".format(search))
        return web[search](cache, max_requests=max_requests), "web"
    raise ValueError(search)
