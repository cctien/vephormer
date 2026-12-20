r"""The graph autoencoder's reconstruction loss over every pair of vertices
(`config.TrainLossName.ADJACENCY_BCE`), formed in blocks of rows of the score
matrix so that no $n \times n$ matrix but the query edge's cells is ever held.

The scores are $S = Z Z^\top$, with $a^\top c_{uv} + a_0$ added where the query
edge's standardized cells $c$ add their term, and the loss is
$\frac{1}{|\Omega|} \sum_{\Omega} \mathrm{BCE}(\sigma(S_{uv}), A_{uv})$ as
`F.binary_cross_entropy` computes it on the sigmoid's output, each logarithm
floored at $-100$, so a pair whose sigmoid rounds to its wrong end carries a
loss of 100 and no gradient, as in HeaRT's GAE.
A block's terms are summed and divided by $|\Omega|$, the one mean over
every pair, so the epoch's gradient is the whole matrix's whatever the block.
"""

import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from loguru import logger
from torch import Tensor

BLOCK_ENTRIES: int = 2**27
"""Entries of the score matrix one block forms: the scores, their sigmoid, the
target and the weight, each float32, are 2 GiB of it."""


CELL_CHUNK: int = 2**18
"""Pairs one evaluation of the query edge's cells takes: at extent 2 a pair's pass
holds its three tokens' entries alone, so the chunk is sized to amortize the
per-chunk overhead rather than to bound memory."""


def adjacency_rows(
    crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"], lo: int, hi: int
) -> Float[Tensor, "R N"]:
    """Rows ``lo:hi`` of the binary adjacency a CSR holds, dense, in float32."""
    n = crow.numel() - 1
    lengths = crow[lo + 1 : hi + 1] - crow[lo:hi]
    start, stop = int(crow[lo]), int(crow[hi])
    row = torch.repeat_interleave(torch.arange(hi - lo, device=col.device), lengths)
    block = torch.zeros(hi - lo, n, dtype=torch.float32, device=col.device)
    block[row, col[start:stop].long()] = 1.0
    return block


def _row_blocks(n: int) -> list[tuple[int, int]]:
    rows = max(1, BLOCK_ENTRIES // max(n, 1))
    return [(lo, min(lo + rows, n)) for lo in range(0, n, rows)]


@torch.no_grad()
def query_edge_cells(
    cells_of: Callable[[Int[Tensor, "B 2"], Bool[Tensor, " B"]], Float[Tensor, "B W"]],
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    width: int,
    chunk: int,
) -> Float[Tensor, "N N W"]:
    """Every ordered pair's query-edge cells, ``cells_of`` evaluated on ``chunk``
    pairs at a time, each pair told whether the graph holds it; zero on the
    diagonal, which is no query.

    Raises:
        ValueError: where the device cannot hold the $n^2$ cells.
    """
    n = crow.numel() - 1
    device = col.device
    needed = n * n * width * 4
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if needed > free:
            raise ValueError(
                f"the query edge's cells over every pair of {n:,} vertices are "
                f"{needed / 2**30:.1f} GiB, beyond the {free / 2**30:.1f} GiB free on {device}; "
                "train.loss 'adjacency_bce' reads them only under the inner product alone here."
            )
    cells = torch.zeros(n, n, width, dtype=torch.float32, device=device)
    rows_per_chunk = max(1, chunk // max(n - 1, 1))
    started = time.monotonic()
    for index, lo in enumerate(range(0, n, rows_per_chunk)):
        if index and index % 64 == 0:
            elapsed = time.monotonic() - started
            logger.info(
                f"    query-edge cells: {lo:,} of {n:,} rows in {elapsed:.0f} s, "
                f"{elapsed * (n - lo) / lo / 60:.0f} min left at this rate"
            )
        hi = min(lo + rows_per_chunk, n)
        u = torch.arange(lo, hi, device=device).repeat_interleave(n)
        v = torch.arange(n, device=device).repeat(hi - lo)
        off_diagonal = u != v
        held = adjacency_rows(crow, col, lo, hi).reshape(-1) > 0.5
        edges = torch.stack([u, v], dim=1)[off_diagonal]
        block = cells[lo:hi].view(-1, width)
        block[off_diagonal] = cells_of(edges, held[off_diagonal])
    return cells


def adjacency_bce_backward(
    rows: Float[Tensor, "N H"],
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    query_edge: tuple[Float[Tensor, "N N W"], Float[Tensor, " W"], Float[Tensor, ""]] | None,
) -> Float[Tensor, ""]:
    r"""Back-propagate the reconstruction loss of the adjacency a CSR holds from the
    vertices' rows $Z$ and, where ``query_edge`` gives the cells $c$ and the affine map
    $(a, a_0)$, the query edge's term; returns the loss, detached.

    Each block's gradient lands on detached copies of $Z$, $a$ and $a_0$, and the
    sums go back through what computed them once, so the encoder runs one forward and
    one backward an epoch, under one dropout draw, whatever the count of blocks.
    """
    n = rows.size(0)
    count = n * n if query_edge is None else n * (n - 1)
    z = rows.detach().requires_grad_()
    affine = (
        None
        if query_edge is None
        else (query_edge[1].detach().requires_grad_(), query_edge[2].detach().requires_grad_())
    )
    total = torch.zeros((), dtype=torch.float32, device=rows.device)
    for lo, hi in _row_blocks(n):
        scores = z[lo:hi] @ z.t()
        weight: Tensor | None = None
        if query_edge is not None:
            assert affine is not None
            scores = scores + query_edge[0][lo:hi] @ affine[0] + affine[1]
            weight = torch.ones_like(scores)
            weight.diagonal(offset=lo).zero_()
        target = adjacency_rows(crow, col, lo, hi)
        loss = (
            F.binary_cross_entropy(torch.sigmoid(scores), target, weight=weight, reduction="sum")
            / count
        )
        loss.backward()
        total += loss.detach()
    assert z.grad is not None
    if query_edge is None:
        rows.backward(z.grad)
        return total
    assert affine is not None and affine[0].grad is not None and affine[1].grad is not None
    torch.autograd.backward(
        [rows, query_edge[1], query_edge[2]], [z.grad, affine[0].grad, affine[1].grad]
    )
    return total
