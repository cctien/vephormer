"""Flattening CSR row ranges into gathers.

The one owner of the ``repeat_interleave``-over-row-lengths idiom; the
sparse kernels and the feature pipeline read their row expansions from
here rather than respelling it.
"""

import torch
from jaxtyping import Int, Num
from torch import Tensor


def chunk_bounds(sizes: Num[Tensor, " n"], budget: int) -> list[tuple[int, int]]:
    """Consecutive index ranges whose sizes sum to at most ``budget``, an
    entry above it alone in its own: how a row expansion whose total is
    unbounded -- a graph's two-hop entries, a dense graph's ball rows -- is
    cut so that each chunk's live tensors stay near the budget."""
    bounds: list[tuple[int, int]] = []
    sizes_list = sizes.tolist()
    lo, total = 0, 0
    for i, size in enumerate(sizes_list):
        if total + size > budget and i > lo:
            bounds.append((lo, i))
            lo, total = i, 0
        total += size
    bounds.append((lo, len(sizes_list)))
    return bounds


def csr_row_ids(crow: Int[Tensor, " n_rows_plus_1"]) -> Int[Tensor, " nnz"]:
    """Row id of every stored entry, in storage order.

    ``out[i]`` is the row that ``col_indices()[i]`` / ``values()[i]``
    belongs to — the COO row array reconstructed from CSR offsets.
    """
    row_lens = crow[1:] - crow[:-1]
    n_rows = crow.size(0) - 1
    return torch.repeat_interleave(
        torch.arange(n_rows, dtype=torch.long, device=crow.device), row_lens
    )


def expand_csr_rows(
    crow: Int[Tensor, " n_rows_plus_1"],
    nodes: Int[Tensor, " B"],
) -> tuple[Int[Tensor, " total"], Int[Tensor, " total"]]:
    """Flatten the selected rows' CSR ranges into one gather.

    Returns ``(row_of, flat_idx)``: ``flat_idx`` indexes the CSR
    ``col_indices()`` / ``values()`` arrays, and ``row_of[i]`` is the
    position in ``nodes`` whose row flat entry ``i`` came from.

    Reads the total length to the host once, explicitly: it sizes an
    ``arange`` and gates the early return, both of which sync anyway, and
    a tensor left in place would hide that behind an implicit
    ``__index__``.
    """
    device = crow.device
    starts = crow[nodes]
    lengths = crow[nodes + 1] - starts
    total = int(lengths.sum())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    row_of = torch.repeat_interleave(
        torch.arange(nodes.size(0), dtype=torch.long, device=device), lengths
    )
    offsets = torch.repeat_interleave(starts - (torch.cumsum(lengths, 0) - lengths), lengths)
    return row_of, torch.arange(total, dtype=torch.long, device=device) + offsets
