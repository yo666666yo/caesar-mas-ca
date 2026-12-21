"""Micro-batch packing (no torch, unit-tested on CPU)."""
from __future__ import annotations

from typing import List, Optional, Sequence


def budget_batches(lengths: Sequence[int], token_budget: int, rows: Optional[Sequence[int]] = None,
                   row_budget: int = 0, max_batch: int = 256, square_budget: int = 0) -> List[List[int]]:
    """Pack sequences into micro-batches, longest first, so that padded length x batch size stays within
    `token_budget` (and, when given, the total of `rows` within `row_budget`, and padded length squared x batch size, which is
    the size of an attention mask, within `square_budget`). Pure Python: unit-tested."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, batch, longest, n_rows = [], [], 0, 0
    for i in order:
        r = rows[i] if rows is not None else 0
        width = max(longest, lengths[i])
        too_long = batch and (width * (len(batch) + 1) > token_budget
                              or square_budget and width * width * (len(batch) + 1) > square_budget)
        too_many = batch and row_budget and n_rows + r > row_budget
        if too_long or too_many or len(batch) >= max_batch:
            batches.append(batch)
            batch, longest, n_rows = [], 0, 0
        batch.append(i)
        longest = max(longest, lengths[i])
        n_rows += r
    if batch:
        batches.append(batch)
    return batches
