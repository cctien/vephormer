"""On-graph propagation: endpoint-power tensors and global signal vectors.

Produces the two cache families the factored kernels consume, both computed on
the *base* graph once and shared across queries:

- ``*_endpoint_powers_on_g`` / ``*_endpoint_M`` -- per-query endpoint readings
  of ``M^k`` (or ``T_k``), chunked over source nodes.
- ``*_power_*`` -- global filtered-signal vectors ``p_k(M) psi`` for a signal
  that does not depend on the query.

The per-query canonical correction is applied afterwards, in `.corrections`.
"""

import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import final

import torch
from jaxtyping import Float, Int
from loguru import logger
from torch import Tensor

from vephormer.link_prediction.features.basis import (
    _chebyshev_rescale,
)
from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _compute_device,
    _matmul_rA,
    _spectral_operator,
    _SpectralOperator,
)
from vephormer.link_prediction.features.spec import _VECTOR_SLUG
from vephormer.link_prediction.sparse.csr import expand_csr_rows

_Iterate = Callable[[Tensor, Tensor], Iterator[Tensor]]
"""``iterate(nodes, r0_base)`` -> the iterates ``r_1, r_2, ...``.

``nodes`` is the chunk's seed vertices and ``r0_base`` is the matching
block of ``base`` rows, both supplied by `_endpoint_powers_on_g`.
"""

_MakeIterate = Callable[[torch.device], tuple[Tensor, _Iterate]]
"""``make_iterate(device)`` -> ``(base, iterate)``, where ``base`` is the
matrix whose rows seed the recurrence (``A_G`` for the A / D+A / D-A
families, ``P_G`` for the P family)."""


def _base_rows(base: Tensor, nodes: Int[Tensor, " B"], n: int) -> Float[Tensor, "B n"]:
    """Dense ``(B, n)`` block holding ``base``'s rows at ``nodes``.

    This is exactly what ``_matmul_rA(one_hot(nodes), base)`` computes, and
    what every operator's first iterate is built from. Reaching it by gather
    rather than by product removes one of the ``K`` propagation steps --
    ``1/K`` of the kernel, measured at 9.7% (K = 10) and 19.8% (K = 5) on a
    4090, on the dense and sparse-CSR paths alike, with bit-identical output
    under ``matmul_precision="highest"``. Under TF32 the gather is the more
    accurate of the two, since the product rounds ``base``'s entries to the
    TF32 mantissa on the way through.

    Post-conditions: dense (``torch.strided``), float32, on ``base``'s
    device, and freshly allocated -- callers own it and may mutate it
    (`_add_at_seed` does).
    """
    if base.layout == torch.strided:
        return base.index_select(0, nodes).contiguous()
    crow, col, val = base.crow_indices(), base.col_indices(), base.values()
    out = torch.zeros((nodes.size(0), n), dtype=torch.float32, device=base.device)
    row_of, flat = expand_csr_rows(crow, nodes)
    if flat.numel() == 0:
        return out
    out[row_of, col[flat].to(torch.long)] = val[flat].to(torch.float32)
    return out


def _add_at_seed(
    block: Float[Tensor, "B n"], nodes: Int[Tensor, " B"], values: Tensor | float
) -> Float[Tensor, "B n"]:
    """In-place ``block += values * one_hot(nodes)``; returns ``block``.

    The monomial D+A and D-A recurrences read the one-hot seed only as
    ``r0 * d``, a per-row scalar on the diagonal position. Writing that
    scalar directly saves materializing a second ``(B, n)`` block, which at
    OGB chunk sizes is gigabytes. ``block`` is mutated, so pass a buffer you
    own -- `_base_rows` always returns one.
    """
    block[torch.arange(nodes.size(0), device=nodes.device), nodes] += values
    return block


def _one_hot_rows(nodes: Int[Tensor, " B"], n: int) -> Float[Tensor, "B n"]:
    """The chunk's one-hot seed block, row i = ``e_{nodes[i]}``.

    Only the Chebyshev recurrences need it as a whole tensor: ``T_0`` is the
    ``r_prev`` their ``T_2`` step subtracts. The monomial families reach the
    same arithmetic through `_add_at_seed` and never allocate it.
    """
    out = torch.zeros((nodes.size(0), n), dtype=torch.float32, device=nodes.device)
    out[torch.arange(nodes.size(0), device=nodes.device), nodes] = 1.0
    return out


@final
@dataclass(frozen=True)
class _BoundOperator:
    """A `_SpectralOperator` with this call's graph tensors bound.

    Every producer below reaches its operator through one of these, so the
    arithmetic of a new operator is stated once -- in ``precompute._OPERATORS``
    -- rather than once per producer here, times two bases.
    """

    adj: Tensor
    deg: Float[Tensor, "1 n"]
    op: _SpectralOperator

    def step(self, r: Float[Tensor, "B n"]) -> Float[Tensor, "B n"]:
        """``r → r · M``."""
        return self.op.apply(r, _matmul_rA(r, self.adj), self.deg)

    def at_seed(
        self, t0: Float[Tensor, "B n"], base_rows: Float[Tensor, "B n"]
    ) -> Float[Tensor, "B n"]:
        """``M`` at the one-hot seed block, from `_base_rows`' gather
        rather than the product it would otherwise take."""
        return self.op.apply(t0, base_rows, self.deg)

    def rescaled(self, t: float, s: float) -> Callable[[Tensor], Tensor]:
        """``r → r · \\tilde M`` for ``\\tilde M = t · M − s · I``.

        ``s == 1`` -- the PSD convention -- takes a plain subtraction. The
        general form's ``s · r`` is a full ``(B, n)`` multiply per step, worth
        ~2% of a Chebyshev endpoint producer when it is not needed.
        """
        if s == 1.0:
            return lambda r: t * self.step(r) - r
        return lambda r: t * self.step(r) - s * r


def _bind(pre: FeaturePrecompute, device: torch.device, operator: str) -> _BoundOperator:
    """Bind ``operator``'s arithmetic to this graph, on ``device``."""
    return _BoundOperator(
        pre.adj_gpu(device),
        pre.deg.to(device).to(torch.float32).unsqueeze(0),
        _spectral_operator(operator),
    )


def _deg_pm_adj_iterate(pre: FeaturePrecompute, operator: str) -> _MakeIterate:
    """Monomial ``M^k`` iteration for an operator with a degree diagonal.

    Seeds at ``M e_w = adj_sign · A_G[w, :] + d(w) e_w`` through
    `_add_at_seed`, which is why this is not `_BoundOperator.at_seed`
    and why ``A`` does not come through here: the in-place diagonal write
    avoids the second ``(B, n)`` block that materializing ``e_w`` would cost,
    and only the Chebyshev sibling needs ``e_w`` whole regardless.
    """

    def make_iterate(device: torch.device) -> tuple[Tensor, _Iterate]:
        m = _bind(pre, device, operator)

        def iterate(nodes: Tensor, r: Tensor) -> Iterator[Tensor]:
            if m.op.adj_sign < 0:
                r.neg_()
            r = _add_at_seed(r, nodes, m.deg[0, nodes])
            while True:
                yield r
                r = m.step(r)

        return m.adj, iterate

    return make_iterate


def _psd_cheb_iterate(pre: FeaturePrecompute, operator: str, lambda_max: float) -> _MakeIterate:
    """Chebyshev ``T_k`` iteration for a PSD operator's rescale."""

    def make_iterate(device: torch.device) -> tuple[Tensor, _Iterate]:
        t = _psd_rescale(lambda_max)
        m = _bind(pre, device, operator)

        def iterate(nodes: Tensor, r0_A: Tensor) -> Iterator[Tensor]:
            t0 = _one_hot_rows(nodes, pre.num_nodes)
            yield from _chebyshev_t_iterate(t0, t * m.at_seed(t0, r0_A) - t0, m.rescaled(t, 1.0))

        return m.adj, iterate

    return make_iterate


def _chebyshev_t_iterate(
    t0: Tensor, t1: Tensor, rescaled_m: Callable[[Tensor], Tensor]
) -> Iterator[Tensor]:
    """The T-poly iterates ``T_1(\\tilde M) x, T_2(\\tilde M) x, ...``.

    Two-buffer form of ``T_{k+1} = 2 \\tilde M T_k − T_{k-1}``; the
    `.corrections` module header says why the T-basis is what makes the
    depth stack fp32-stable at all. The rescale rides inside ``rescaled_m``
    rather than arriving as a ``(t, s)`` pair, so each operator states its own
    shift once -- scaled on ``A``, a plain ``− I`` on the PSD families. ``t1``
    is passed in for the reason the seed rows are: at a one-hot block the
    endpoint producers reach ``\\tilde M`` by gather, not product.
    """
    r_prev, r_curr = t0, t1
    yield r_curr
    while True:
        r_next = 2.0 * rescaled_m(r_curr) - r_prev
        yield r_next
        r_prev, r_curr = r_curr, r_next


def _psd_rescale(lambda_max: float) -> float:
    """The ``t`` of ``\\tilde M = (2 / λ_max) M − I``, for a PSD ``M``.

    ``D+A`` and ``D-A`` are PSD, so ``λ_min = 0`` and only ``t`` varies; ``A``
    is not, and takes the two-sided `_chebyshev_rescale` instead.
    """
    if lambda_max <= 0:
        raise ValueError(f"lambda_max must be positive; got {lambda_max}")
    return 2.0 / lambda_max


_KERNEL_SECONDS: ContextVar[tuple[dict[str, float], str] | None] = ContextVar(
    "_KERNEL_SECONDS", default=None
)
"""Where a chunked kernel reports its wall time, and under which phase.

A ``ContextVar`` rather than an argument threaded through every kernel: the
kernels are called from the readouts, several layers below the driver that
wants the number, and none of the layers between has any use for it.
"""


@contextmanager
def collect_kernel_timings(into: dict[str, float], *, phase: str) -> Generator[None]:
    """Attribute the chunked propagation kernels called in this block to
    ``phase``, accumulating into the caller's dict.

    Keys are ``"{phase}/{kernel}"`` and repeated calls sum, so several
    disjoint blocks of one phase -- a draw per epoch, say -- add up into one
    entry, and two phases calling the same kernel stay apart. Keeping them
    apart is the point: the chunked endpoint kernels' cost is set by the
    vertex count they propagate over rather than by the queries riding
    along, so a second pass over a smaller edge set costs the same again,
    and summing the two into one number hides exactly that.

    The caller owns the dict so that its lifetime is the run's rather than
    the block's, and ``phase`` is spelled by whatever also names the phase
    to the run's timer -- a kernel total is a breakdown of a phase, and
    the two named apart cannot be added to each other.
    """
    token = _KERNEL_SECONDS.set((into, phase))
    try:
        yield
    finally:
        _KERNEL_SECONDS.reset(token)


@final
class _ChunkProgress:
    """Progress logger and wall-clock timer for the source-deduplicated
    propagation kernels. The log lines are optional -- emitted only when the
    outer chunk loop has enough chunks that the call is taking real
    wall-time, so small per-batch calls inside the seed/eval loop stay
    silent -- and are ~10 evenly-spaced ticks with elapsed + ETA from the
    measured chunk rate, plus a total at `done`. Cheap when inactive:
    one int compare per tick.

    The timing is not optional: `done` reports to whatever
    `collect_kernel_timings` block is open regardless of whether the
    call was chatty, so a pass made of many quiet calls still accounts for
    itself."""

    _MIN_CHUNKS_TO_LOG = 20  # PPA bundle has ~58–116 chunks; per-seed refresh much less

    def __init__(self, kernel_name: str, n_active: int, chunk_size: int, k_max: int, n_edges: int):
        self.kernel_name = kernel_name
        self.n_edges = n_edges
        self.n_chunks = (n_active + chunk_size - 1) // chunk_size
        self.active = self.n_chunks >= self._MIN_CHUNKS_TO_LOG
        self.log_every = max(1, self.n_chunks // 10)
        self.t_start = time.perf_counter()
        if not self.active:
            return
        logger.info(
            f"{kernel_name}: starting; n_active={n_active:,}, "
            f"chunks={self.n_chunks} (B={chunk_size}), k_max={k_max}, "
            f"n_edges={n_edges:,}"
        )

    def tick(self, chunk_idx: int) -> None:
        if not self.active:
            return
        done = chunk_idx + 1
        if done % self.log_every != 0 and done != self.n_chunks:
            return
        elapsed = time.perf_counter() - self.t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self.n_chunks - done) / rate if rate > 0 else 0.0
        logger.info(
            f"{self.kernel_name}: chunk {done}/{self.n_chunks} "
            f"({100.0 * done / self.n_chunks:.0f}%); "
            f"elapsed {elapsed:.1f}s, eta {eta:.1f}s"
        )

    def done(self) -> None:
        """Close the kernel out: record its total, and log it where the
        per-chunk ticks were logged.

        The last tick's ``elapsed`` is the same number, but nothing names it
        as the kernel's total, and a reader adding phases up needs it named.
        """
        elapsed = time.perf_counter() - self.t_start
        collector = _KERNEL_SECONDS.get()
        if collector is not None:
            seconds, phase = collector
            key = f"{phase}/{self.kernel_name}"
            seconds[key] = seconds.get(key, 0.0) + elapsed
        if not self.active:
            return
        logger.info(
            f"{self.kernel_name}: done in {elapsed:.1f}s "
            f"({self.n_edges:,} edges, {self.n_chunks} chunks)"
        )


def _extendable_power_cache(
    pre: FeaturePrecompute,
    name: str,
    k_max: int,
    *,
    init_r: Tensor,
    step: Callable[[Tensor], Tensor],
) -> Tensor:
    """Memoize iterated row-vector powers in ``pre.derived`` keyed only by
    the operator family (one entry, not parameterized by ``k_max``).

    Slice when a smaller ``k_max`` is requested; extend in place when a
    larger one is. ``init_r`` is the ``(1, n)`` seed; ``step`` advances
    ``r → r_next``. Cache stores the ``(K + 1, n)`` stack at the largest
    ``k_max`` ever requested. The key is suffixed with the seed's device so
    a device switch starts a fresh cache instead of extending a
    stale-device stack against the new device's ``step`` closure.
    """
    dev = init_r.device
    key = f"{name}/{dev.type}{'' if dev.index is None else dev.index}"
    cached: Tensor | None = pre.derived.get(key)
    if cached is not None:
        cached_k = cached.size(0) - 1
        if cached_k >= k_max:
            return cached[: k_max + 1]
        n = cached.size(1)
        device = cached.device
        out = torch.empty((k_max + 1, n), dtype=cached.dtype, device=device)
        out[: cached_k + 1] = cached
        r = cached[-1:].clone()
        for k in range(cached_k + 1, k_max + 1):
            r = step(r)
            out[k] = r.squeeze(0)
        pre.derived[key] = out
        return out
    n = init_r.size(1)
    device = init_r.device
    out = torch.empty((k_max + 1, n), dtype=torch.float32, device=device)
    r = init_r.clone()
    out[0] = r.squeeze(0)
    for k in range(1, k_max + 1):
        r = step(r)
        out[k] = r.squeeze(0)
    pre.derived[key] = out
    return out


def _endpoint_powers_on_g(
    kernel_name: str,
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int,
    make_iterate: _MakeIterate,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Shared driver for the source-deduplicated endpoint-power producers.

    Returns ``M`` of shape ``(n_edges, k_max + 1, 2, 2)`` with
    ``M[i, k, a, b] = p_k(M_G)_{p_a, p_b}`` where ``p_0 = edges[i, 0]``
    (u), ``p_1 = edges[i, 1]`` (v), and ``p_k`` is the k-th polynomial
    of the wrapper's operator (monomial power or Chebyshev T_k).
    ``k = 0`` is the identity for both bases, so only diagonal endpoint
    pairs are 1.

    All seven ``compute_*_endpoint_powers_on_g`` producers share this
    skeleton and differ only in the row-vector iteration:
    ``make_iterate(device)`` returns ``(base, iterate)``, where ``iterate(r0,
    r0_base)`` is a generator over the iterates ``r_1, r_2, ...`` from the
    one-hot seed rows ``r0`` (row i = ``e_{V_active[chunk_start + i]}``).
    Monomial operators yield ``r ← step(r)``; Chebyshev operators carry the
    two-buffer three-term recurrence ``T_{k+1} = 2 \\tilde M T_k − T_{k-1}``
    internally. After ``k`` yields, row i of the yielded tensor holds
    ``p_k(M_G)_{V_active[chunk_start + i], :}``.

    Every operator's first iterate is an affine combination of the one-hot
    seed block and ``base``'s rows at the seed vertices, so the driver hands
    down the vertices and those rows (`_base_rows`, a gather rather
    than a product through a one-hot). Each family adds whatever seed term
    it needs -- via `_add_at_seed` for the monomial recurrences,
    `_one_hot_rows` for the Chebyshev ones, which carry ``T_0``
    forward as a whole tensor.

    Source-dedup rationale: the on-G value ``p_k(M_G)_{p, q}`` depends
    only on ``(p, q, M_G)``, so queries sharing an endpoint share the
    propagation from it. The driver builds an inverted index over the
    unique endpoint nodes ``V_active = unique(edges.flatten())``,
    propagates from each unique source exactly once (an
    ``(|V_active|, n)`` workspace instead of ``(2 · n_edges, n)``), and
    scatters the four endpoint entries into every query slot that uses
    each source after each k step. Per-endpoint gather plans are
    precomputed once per chunk and reused across all K iterations.
    Chunks partition ``V_active``, so for any ``(query, endpoint)`` pair
    exactly one chunk writes to ``M[query, k, endpoint, :]`` — no races.

    Cost (FLOPs): ``O(K · |V_active| · nnz)``. The per-edge alternative
    — one propagation per query endpoint, ignoring sharing — costs
    ``O(K · 2 · n_edges · nnz)``, a factor of ``2 · n_edges / |V_active|``
    more (~340× on PubMed, ~150× on PPA — the difference between
    minutes and days at OGB scale).
    """
    device = _compute_device()
    n_edges = edges.size(0)
    if chunk_size < 1:
        # A non-positive step makes the chunk loop an empty range: the
        # tensor below would come back holding only its k=0 identity rows
        # — every readout zero, with nothing to raise downstream.
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    # M is built on the compute device throughout so the scattered per-k
    # writes are fast. Peak device memory is ``n_edges · (k_max + 1) · 16``
    # bytes, comfortable at OGB scale (PPA: ~4 GB at k_max=5).
    M = torch.zeros((n_edges, k_max + 1, 2, 2), dtype=torch.float32, device=device)
    M[:, 0, 0, 0] = 1.0
    M[:, 0, 1, 1] = 1.0

    if k_max == 0 or n_edges == 0:
        return M

    n = pre.num_nodes
    base, iterate = make_iterate(device)

    # Inverted index (built once per call): ``V_active`` holds the unique
    # endpoint nodes; ``edges_local[i, a]`` is the row of endpoint
    # ``edges[i, a]`` inside ``V_active``.
    edges_dev = edges.to(torch.long).to(device)
    V_active, inv = torch.unique(edges_dev.reshape(-1), return_inverse=True)
    edges_local = inv.view(n_edges, 2)
    n_active = V_active.size(0)

    progress = _ChunkProgress(kernel_name, n_active, chunk_size, k_max, n_edges)
    for chunk_idx, chunk_start in enumerate(range(0, n_active, chunk_size)):
        chunk_end = min(chunk_start + chunk_size, n_active)
        chunk_nodes = V_active[chunk_start:chunk_end]

        # Per-endpoint gather plans for this chunk: which queries have their
        # endpoint-``a`` in this chunk's V_active slice, what row of ``r``
        # to read for each, and the global column indices to gather at.
        plans: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for a in (0, 1):
            mask = (edges_local[:, a] >= chunk_start) & (edges_local[:, a] < chunk_end)
            q_idx = mask.nonzero(as_tuple=False).squeeze(1)
            r_row = edges_local[q_idx, a] - chunk_start
            plans.append((q_idx, r_row, edges_dev[q_idx, 0], edges_dev[q_idx, 1]))

        seed_rows = _base_rows(base, chunk_nodes, n)
        # ``iterate`` never stops; the range is what bounds the depth, so the
        # truncation is the point and ``strict`` would reject it.
        for k, r in zip(range(1, k_max + 1), iterate(chunk_nodes, seed_rows), strict=False):
            for a, (q_idx, r_row, col_b0, col_b1) in enumerate(plans):
                M[q_idx, k, a, 0] = r[r_row, col_b0]
                M[q_idx, k, a, 1] = r[r_row, col_b1]

        progress.tick(chunk_idx)

    progress.done()
    return M


def compute_a_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``A_G^k`` (unnormalized adjacency, on G).

    ``M[i, k, a, b] = (A_G^k)_{p_a, p_b}``. Iteration ``r ← r @ A_G``
    (using symmetry of A). See `_endpoint_powers_on_g` for the
    shared dedup mechanics and cost analysis.

    Single shared propagation reusable across u^T A^k v,
    (.)^T A^k 1 (V and E), the weighted signals w^T A^k 1/log(d) /
    w^T A^k 1/d (factored), and any
    other A-operator factored canonical-graph feature. Per-query
    Δ-corrections stay per-query and act on the gathered ``M``
    afterwards in the consuming kernel.

    Distinct from ``_endpoint_power_entries``: that one returns the
    *canonical-graph* RW-normalized entries ``(P^c_G^k)_{p_a, p_b}``;
    this one returns the *on-G* unnormalized entries ``(A_G^k)_{p_a, p_b}``,
    with the canonical-graph correction applied separately by consumers
    through the factored Δ-correction path.
    """

    def make_iterate(device: torch.device) -> tuple[Tensor, _Iterate]:
        m = _bind(pre, device, "A")

        def iterate(nodes: Tensor, r: Tensor) -> Iterator[Tensor]:
            while True:
                yield r
                r = m.step(r)

        return m.adj, iterate

    return _endpoint_powers_on_g(
        "compute_a_endpoint_powers_on_g", edges, pre, k_max, chunk_size, make_iterate
    )


def compute_p_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``P_G^k`` (RW-normalized adjacency, on G).

    ``M[i, k, a, b] = (P_G^k)_{p_a, p_b}``. Note: ``P_G = D^{-1} A_G``
    is **not symmetric** in general (``D^{-1}`` acts only on the left),
    so ``(P_G^k)_{u, v} ≠ (P_G^k)_{v, u}``; we must propagate from both
    endpoints. ``_matmul_rA`` handles the asymmetry via the transpose
    identity for sparse ``P_G`` (``R @ P = (P^T @ R^T)^T``); for dense
    ``P_G`` the matmul is direct.

    Used by `_endpoint_power_entries` to compute on-G entries
    before the rank-2 P-correction (`_rank2_p_correction`) lifts
    them to the canonical graph ``G^c``. The factored compute is bounded
    by ``O(K · |V_active| · nnz(P))`` regardless of fill-in.
    """

    def make_iterate(device: torch.device) -> tuple[Tensor, _Iterate]:
        p1 = pre.p1_gpu(device)

        def iterate(nodes: Tensor, r: Tensor) -> Iterator[Tensor]:
            while True:
                yield r
                r = _matmul_rA(r, p1)

        return p1, iterate

    return _endpoint_powers_on_g(
        "compute_p_endpoint_powers_on_g", edges, pre, k_max, chunk_size, make_iterate
    )


def compute_q_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``(D_G + A_G)^k`` on G.

    No canonical correction applied — consumers apply rank-1
    Δ-correction at readout time.
    ``M_Q[i, k, a, b] = ((D_G + A_G)^k)_{p_a, p_b}``. Iteration
    ``r ← r · A_G + r · d`` (matmul plus elementwise degree multiply,
    equivalent to ``r · (D_G + A_G)`` since ``D_G`` is diagonal).

    Single shared propagation reusable across the (D+A) self-walks
    (V, E), w^T (D+A)^k 1, (u+v)^T (D+A)^k d, and w^T (D+A)^k d.
    """
    return _endpoint_powers_on_g(
        "compute_q_endpoint_powers_on_g",
        edges,
        pre,
        k_max,
        chunk_size,
        _deg_pm_adj_iterate(pre, "D+A"),
    )


def compute_lap_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``(D_G − A_G)^k = L_G^k`` on G.

    No canonical correction applied — consumers apply rank-1
    Δ-correction at readout time using the *signed* signal
    ``q = e_u − e_v``.
    ``M_Qap[i, k, a, b] = (L_G^k)_{p_a, p_b}``. Iteration
    ``r ← r · D_G − r · A_G`` — differs from
    `compute_q_endpoint_powers_on_g` only in sign on the SpMV
    term. Single shared propagation reusable across the D-A self-walk
    cells (V, E) and any future signed-Levi-Gram feature.

    The on-G operator ``L = D − A`` is the combinatorial Laplacian
    (``pe_theory.typ``: ``L = B B^T`` with signed
    incidence ``B``). PSD with spectrum in ``[0, ≤ 2 d_max]``.
    """
    return _endpoint_powers_on_g(
        "compute_lap_endpoint_powers_on_g",
        edges,
        pre,
        k_max,
        chunk_size,
        _deg_pm_adj_iterate(pre, "D-A"),
    )


def compute_a_power_ones_on_g(
    pre: FeaturePrecompute,
    k_max: int,
) -> Float[Tensor, "k_plus_1 n"]:
    """Lazy-cached n-vectors ``A_G^k · 1`` for k in [0, k_max] on G.

    Returns a ``(k_max + 1, n)`` tensor where row k is ``(A_G^k · 1)``.
    Cached on ``pre`` for reuse across batches.

    Row 0 is ``A_G^0 · 1 = 1`` (all-ones).
    Row 1 is ``A_G · 1 = d`` (degree vector).
    Row k = ``A_G · (row k - 1)`` — one sparse matvec per power.

    Cost: K sparse matvecs of cost ``O(nnz(A_G))`` each, total
    ``O(K · nnz(A_G))``. Negligible vs per-batch costs.
    """
    n = pre.num_nodes
    device = _compute_device()
    adj = pre.adj_gpu(device)
    return _extendable_power_cache(
        pre,
        "a_power_ones",
        k_max,
        init_r=torch.ones((1, n), dtype=torch.float32, device=device),
        step=lambda r: _matmul_rA(r, adj),
    )


def compute_q_power_ones_on_g(
    pre: FeaturePrecompute,
    k_max: int,
) -> Float[Tensor, "k_plus_1 n"]:
    """Lazy-cached n-vectors ``(D_G + A_G)^k · 1`` for k in [0, k_max] on G.

    Returns a ``(k_max + 1, n)`` tensor where row k is ``(D+A)^k · 1``.
    Cached on ``pre`` for reuse across batches.

    Row 0: ``(D+A)^0 · 1 = 1`` (all-ones).
    Row 1: ``(D+A) · 1 = A·1 + d = 2d`` (twice the degree vector).
    Row k = ``(D+A) · (row k-1)``: one sparse matmul + element-wise
    degree multiply per power. Cost: ``O(K · nnz(A))``.
    """
    device = _compute_device()
    m = _bind(pre, device, "D+A")
    return _extendable_power_cache(
        pre,
        "q_power_ones",
        k_max,
        init_r=torch.ones((1, pre.num_nodes), dtype=torch.float32, device=device),
        step=m.step,
    )


def compute_q_power_deg_on_g(
    pre: FeaturePrecompute,
    k_max: int,
) -> Float[Tensor, "k_plus_1 n"]:
    """Lazy-cached n-vectors ``(D_G + A_G)^k · d_G`` for k in [0, k_max] on G.

    Returns ``(k_max + 1, n)`` tensor. Row 0: ``d_G``. Row k = (D+A)·row(k-1).

    Used as the base for ``(u+v)^T (D+A)^k d`` and
    ``w^T (D+A)^k d``, both of which iterate the
    canonical-graph-corrected operator on the canonical-graph-corrected
    degree vector ``d^c = d_G + δ · (e_u + e_v)``. The d_G portion is
    globally cacheable; the (e_u + e_v) portion contributes a per-query
    correction via M_Q endpoint entries.
    """
    m = _bind(pre, _compute_device(), "D+A")
    return _extendable_power_cache(
        pre,
        "q_power_deg",
        k_max,
        init_r=m.deg.clone(),  # r_0 = d_G
        step=m.step,
    )


def compute_a_power_weighted_on_g(
    pre: FeaturePrecompute,
    k_max: int,
    signal: str,
) -> Float[Tensor, "k_plus_1 n"]:
    """Lazy-cached n-vectors ``A_G^k · weight_G`` for k in [0, k_max] on G.

    ``signal`` is the spec's signal formula and selects ``weight_G``:

    - ``"1/log(d)"`` (AA): ``weight_G(y) = 1/log(d_G(y))`` for d_G(y) ≥ 2, else 0.
    - ``"1/d"``      (RA): ``weight_G(y) = 1/d_G(y)`` for d_G(y) ≥ 1, else 0.

    Same weight vectors as the fused stacks, via
    `FeaturePrecompute.signal_weights`. K matvecs total; cost
    ``O(K · nnz(A_G))``. Cached on ``pre``.
    """
    w = pre.signal_weights(signal)

    device = _compute_device()
    adj = pre.adj_gpu(device)
    return _extendable_power_cache(
        pre,
        f"a_power_{_VECTOR_SLUG[signal]}",
        k_max,
        init_r=w.to(device).unsqueeze(0).clone(),
        step=lambda r: _matmul_rA(r, adj),
    )


def compute_a_chebyshev_t_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    lambda_min: float,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``T_k(\\tilde A_G)`` for k in [0, k_max] via three-term recurrence.

    ``M[i, k, a, b] = T_k(\\tilde A_G)_{p_a, p_b}`` where
    ``\\tilde A_G = t · A_G − s · I`` with ``(t, s)`` from
    `_chebyshev_rescale`. Chebyshev sibling of
    `compute_a_endpoint_powers_on_g` on the shared
    source-deduplicated driver (`_endpoint_powers_on_g`); the
    iteration is `_chebyshev_t_iterate` on ``r ↦ r @ A_G``, seeded at
    ``A_G e_w`` -- the gathered rows, not the product through the one-hot.
    """

    def make_iterate(device: torch.device) -> tuple[Tensor, _Iterate]:
        t, s = _chebyshev_rescale(lambda_max, lambda_min)
        m = _bind(pre, device, "A")

        def iterate(nodes: Tensor, r0_A: Tensor) -> Iterator[Tensor]:
            t0 = _one_hot_rows(nodes, pre.num_nodes)
            yield from _chebyshev_t_iterate(t0, t * m.at_seed(t0, r0_A) - s * t0, m.rescaled(t, s))

        return m.adj, iterate

    return _endpoint_powers_on_g(
        "compute_a_chebyshev_t_endpoint_powers_on_g",
        edges,
        pre,
        k_max,
        chunk_size,
        make_iterate,
    )


def compute_q_chebyshev_t_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``T_k(\\widetilde{D_G + A_G})`` via three-term recurrence.

    Operator ``D + A`` is PSD; the PSD rescale convention
    ``λ_min = 0`` gives ``\\widetilde{D+A} = (2 / λ_max) (D + A) − I``.
    ``M_Q[i, k, a, b] = T_k(\\widetilde{D_G + A_G})_{p_a, p_b}``.
    """
    return _endpoint_powers_on_g(
        "compute_q_chebyshev_t_endpoint_powers_on_g",
        edges,
        pre,
        k_max,
        chunk_size,
        _psd_cheb_iterate(pre, "D+A", lambda_max),
    )


def compute_lap_chebyshev_t_endpoint_powers_on_g(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Endpoint entries of ``T_k(\\tilde L_G)`` via three-term recurrence.

    Operator ``L = D − A`` is PSD; the PSD rescale convention
    ``λ_min = 0`` gives ``\\tilde L = (2 / λ_max) L − I``.
    ``M_Qap[i, k, a, b] = T_k(\\tilde L_G)_{p_a, p_b}``.
    """
    return _endpoint_powers_on_g(
        "compute_lap_chebyshev_t_endpoint_powers_on_g",
        edges,
        pre,
        k_max,
        chunk_size,
        _psd_cheb_iterate(pre, "D-A", lambda_max),
    )


def _chebyshev_t_power_vec(
    k_max: int,
    init_v: Float[Tensor, "1 n"],
    rescaled_m: Callable[[Tensor], Tensor],
) -> Float[Tensor, "k_plus_1 n"]:
    """Stack ``T_k(\\tilde M) v0`` for ``k in [0, k_max]``, one row per k.

    The global-signal counterpart of `_endpoint_powers_on_g`: same
    recurrence (`_chebyshev_t_iterate`), run once on a ``(1, n)`` vector
    instead of per chunk of seed vertices. Here ``T_1 = \\tilde M v0`` is the
    ordinary product -- there is no one-hot to gather through.
    """
    out = torch.empty((k_max + 1, init_v.size(1)), dtype=torch.float32, device=init_v.device)
    out[0] = init_v.squeeze(0)
    if k_max == 0:
        return out
    # Bounded by the range, not by the generator, which does not stop.
    for k, r in zip(
        range(1, k_max + 1),
        _chebyshev_t_iterate(init_v, rescaled_m(init_v), rescaled_m),
        strict=False,
    ):
        out[k] = r.squeeze(0)
    return out


def _chebyshev_t_power_vec_a(
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    lambda_min: float,
    init_v: Tensor,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\tilde A_G) · v0`` for ``k in [0, k_max]``.

    Same operator and rescale convention as
    `compute_a_chebyshev_t_endpoint_powers_on_g`.
    """
    m = _bind(pre, init_v.device, "A")
    t, s = _chebyshev_rescale(lambda_max, lambda_min)
    return _chebyshev_t_power_vec(k_max, init_v, m.rescaled(t, s))


def _chebyshev_t_power_vec_q(
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    init_v: Tensor,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\widetilde{D_G + A_G}) · v0`` for ``k in [0, k_max]``.

    Same rescale convention as
    `compute_q_chebyshev_t_endpoint_powers_on_g`: PSD rescale
    ``\\widetilde{D+A} = (2/λ_max) (D + A) − I``.
    """
    m = _bind(pre, init_v.device, "D+A")
    return _chebyshev_t_power_vec(k_max, init_v, m.rescaled(_psd_rescale(lambda_max), 1.0))


def compute_a_chebyshev_t_power_ones_on_g(
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
    lambda_min: float,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\tilde A_G) · 𝟙`` n-vectors for k in [0, k_max] (Chebyshev analogue
    of `compute_a_power_ones_on_g`).

    Used as the on-G base for w^T A^k 1/e Chebyshev kernels:
    signal ``v0 = 𝟙``, output is ``T_k(\\tilde A^c_G) · 𝟙`` after a
    rank-2 Chebyshev canonical-graph correction.
    """
    device = _compute_device()
    init = torch.ones((1, pre.num_nodes), dtype=torch.float32, device=device)
    return _chebyshev_t_power_vec_a(pre, k_max, lambda_max, lambda_min, init)


def compute_q_chebyshev_t_power_ones_on_g(
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\widetilde{D_G + A_G}) · 𝟙`` n-vectors for k in [0, k_max]
    (Chebyshev analogue of `compute_q_power_ones_on_g`).

    Used as the on-G base for w^T (D+A)^k 1 Chebyshev kernel.
    """
    device = _compute_device()
    init = torch.ones((1, pre.num_nodes), dtype=torch.float32, device=device)
    return _chebyshev_t_power_vec_q(pre, k_max, lambda_max, init)


def compute_a_chebyshev_t_power_weighted_on_g(
    pre: FeaturePrecompute,
    k_max: int,
    signal: str,
    lambda_max: float,
    lambda_min: float,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\tilde A_G) · w`` n-vectors for k in [0, k_max], with ``w`` the
    AA (``1/log(d)``) or RA (``1/d``) per-vertex weight vector (Chebyshev
    analogue of `compute_a_power_weighted_on_g`).

    Used as the on-G base for the w^T A^k 1/log(d) and w^T A^k 1/d
    Chebyshev kernels. Cacheable per ``(signal, k_max)`` exactly like
    the monomial stack — the vector depends only on the training graph
    and the rescale, not on the query batch.
    """
    device = _compute_device()
    init = pre.signal_weights(signal).to(device).to(torch.float32).unsqueeze(0)
    return _chebyshev_t_power_vec_a(pre, k_max, lambda_max, lambda_min, init)


def compute_q_chebyshev_t_power_deg_on_g(
    pre: FeaturePrecompute,
    k_max: int,
    lambda_max: float,
) -> Float[Tensor, "k_plus_1 n"]:
    """``T_k(\\widetilde{D_G + A_G}) · d_G`` n-vectors for k in [0, k_max]
    (Chebyshev analogue of `compute_q_power_deg_on_g`).

    Used as the on-G base for (u+v)^T (D+A)^k d and
    w^T (D+A)^k d Chebyshev kernels (signal is the canonical-graph
    degree, which decomposes into ``d_G`` plus a per-query
    ``δ · (e_u + e_v)`` correction handled by `_base_dcanonical`).
    """
    device = _compute_device()
    init = pre.deg.to(device).to(torch.float32).unsqueeze(0)
    return _chebyshev_t_power_vec_q(pre, k_max, lambda_max, init)
