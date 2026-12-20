"""Fused walk-count kernels (per-query iteration path).

Owns the fused walk-count kernels, named by their cell slugs: the pair
walks ``compute_walk_adj_v_u`` (``u^T A^k v``), the endpoint-read A row-sums
``compute_walk_adj_ones_{w,esum,ediff}`` (the SIGN-shaped
cache plus its readouts, after the precomputation architecture of
Frasca et al. 2020), and the D+A cells
``compute_walk_q_{w_w,esum_esum,ones_w,deg_esum,deg_w}``. Also owns
the weighted-signal propagation helper ``_walk_adj_weighted_cache`` (and
its depth-0 companion ``_weighted_k0_at_w``) that backs the AA/RA
stacks exposed via `.heuristics`.

All compute paths use the per-query iteration form on the canonical
graph: a single sparse base propagation on ``A_G`` (via
``_matmul_rA``) plus the signed rank-2 (on A) or rank-1 (on D+A)
Δ-correction at the endpoint rows ``u, v``. The signed indicator
comes from `_canonical_delta` and lets one kernel handle both
PLUS and MINUS canonicals. Every fused kernel runs through the shared
chunked driver `_propagate_readout`; the per-feature functions
only supply the initial vector, the operator family, and the per-step
readout.

Every kernel here has a factored twin of the same name plus ``_factored``
in `.factored`, and the twin owns the cell: what it computes, its
classification, its algebraic identities, its siblings. The docstrings
below carry only what is true of *this* path -- the iteration form, its
cost, what it does to precision -- because a cell described in both places
is a cell whose two descriptions can drift.
"""

from collections.abc import Callable
from typing import Literal, assert_never

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.features.canonical import (
    Canonical,
    _canonical_delta,
    _endpoint_degrees,
)
from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _compute_device,
    _matmul_rA,
    _signal_weight_fn,
)

# ---------------------------------------------------------------------------
# Shared chunked-propagation driver
# ---------------------------------------------------------------------------

# Per-chunk initial-vector builder: (idx_slice, B, rows, u_idx, v_idx,
# delta_chunk) -> dense (B, n) r_0 on the compute device.
_InitFn = Callable[[slice, int, Tensor, Tensor, Tensor, Tensor], Tensor]
# Per-step readout: (r, rows, u_idx, v_idx) -> (B,) or (B, 2) values.
_ReadoutFn = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]
_StepFn = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


def _step_a_rank2(
    r: Float[Tensor, "B n"],
    adj: Tensor,
    rows: Int[Tensor, " B"],
    u_idx: Int[Tensor, " B"],
    v_idx: Int[Tensor, " B"],
    delta_chunk: Float[Tensor, " B"],
) -> Float[Tensor, "B n"]:
    """One A-operator step ``r ← r · A^c_G`` with the signed rank-2 correction.

    Base propagation on ``A_G`` plus the endpoint-row edit::

        A^c_G[u, :] = A_G[u, :] + δ · e_v^T  (and symmetric for v)
        r · A^c_G  = r · A_G + δ · (r_u · e_v^T + r_v · e_u^T)

    where ``δ ∈ {-1, 0, +1}`` is the signed canonical-graph indicator.
    """
    r_new = _matmul_rA(r, adj)
    r_u = r[rows, u_idx]
    r_v = r[rows, v_idx]
    r_new[rows, v_idx] = r_new[rows, v_idx] + r_u * delta_chunk
    r_new[rows, u_idx] = r_new[rows, u_idx] + r_v * delta_chunk
    return r_new


def _step_q_rank1(
    r: Float[Tensor, "B n"],
    adj: Tensor,
    deg_dev: Float[Tensor, " n"],
    rows: Int[Tensor, " B"],
    u_idx: Int[Tensor, " B"],
    v_idx: Int[Tensor, " B"],
    delta_chunk: Float[Tensor, " B"],
) -> Float[Tensor, "B n"]:
    """One D+A step ``r ← (D + A)^c r`` with the signed rank-1 correction.

    Base propagation on ``D_G + A_G`` plus the rank-1 edit
    ``δ · q q^T`` with ``q = e_u + e_v``::

        (D + A)^c = (D_G + A_G) + δ · (e_u + e_v)(e_u + e_v)^T

    The single signed rank-1 term covers both the off-diagonal
    A-correction (``e_u e_v^T + e_v e_u^T``) and the diagonal
    D-correction (``e_u e_u^T + e_v e_v^T``).
    """
    r_new = _matmul_rA(r, adj) + deg_dev.unsqueeze(0) * r
    s_before = (r[rows, u_idx] + r[rows, v_idx]) * delta_chunk
    r_new[rows, u_idx] = r_new[rows, u_idx] + s_before
    r_new[rows, v_idx] = r_new[rows, v_idx] + s_before
    return r_new


def _propagate_readout(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    *,
    width: int,
    chunk_size: int,
    canonical: Canonical,
    family: Literal["A", "D+A"],
    r0: _InitFn,
    readout: _ReadoutFn,
    pair: bool = False,
    read_k0: bool = False,
    delta: Tensor | None = None,
    compress: bool = True,
) -> Tensor:
    """Chunked per-query propagate-and-read scaffold shared by every fused
    walk kernel in this module.

    Picks the compute device, chunks the query batch, moves ``u, v, δ``
    per chunk, builds ``r_0`` via ``r0``, runs family steps
    (``family="A"``: `_step_a_rank2` on ``A^c_G``;
    ``family="D+A"``: `_step_q_rank1` on ``(D + A)^c``), reads one
    value per step via ``readout`` (an endpoint pair when ``pair=True``),
    copies GPU→CPU once per chunk, and posts with
    ``log1p(clamp_min(0))`` — walk counts are non-negative on ``G^c``
    (the MINUS subtraction only removes walks through the candidate
    edge); the defensive clamp guards float32 underflow artifacts.

    ``width`` is the count of readings, not a degree: without ``read_k0``
    the output covers degrees ``[1, width]``; with it, dim 0 holds
    ``readout(r_0)`` (no matmul) and ``width - 1`` steps fill dims
    ``[1, width)`` — the depth-0 reading of the L-odd / L-even-e kernels.
    ``delta``, when given, overrides the `_canonical_delta`
    indicator (the weighted kernels derive it jointly with degrees via
    `_endpoint_degrees`). ``compress=False`` returns the readings raw, for a
    caller that combines them before the post.
    """
    n_edges = edges.size(0)
    if chunk_size < 1:
        # A non-positive step empties the chunk loop; the zeros below would
        # be returned as-is — every fused readout log1p(0), nothing raised.
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    tail = (2,) if pair else ()
    out = torch.zeros((n_edges, width, *tail), dtype=torch.float32)
    if n_edges == 0 or width == 0:
        return out

    src = edges[:, 0]
    dst = edges[:, 1]
    if delta is None:
        delta = _canonical_delta(pre, edges, canonical)
    device = _compute_device()
    adj = pre.adj_gpu(device)  # dense or sparse CSR on device, cached
    # Binding the step once, rather than branching per (chunk, k), is also
    # what keeps the A branch from having to carry a degree vector it never
    # reads: only D+A materializes one.
    step: _StepFn
    match family:
        case "A":

            def step(r, rows, u_idx, v_idx, delta_chunk):
                return _step_a_rank2(r, adj, rows, u_idx, v_idx, delta_chunk)

        case "D+A":
            deg_dev = pre.deg.to(device).to(torch.float32)

            def step(r, rows, u_idx, v_idx, delta_chunk):
                return _step_q_rank1(r, adj, deg_dev, rows, u_idx, v_idx, delta_chunk)

        case unreachable:
            assert_never(unreachable)

    for chunk_start in range(0, n_edges, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_edges)
        idx_slice = slice(chunk_start, chunk_end)
        B = chunk_end - chunk_start

        u_idx = src[idx_slice].to(torch.long).to(device)
        v_idx = dst[idx_slice].to(torch.long).to(device)
        delta_chunk = delta[idx_slice].to(torch.float32).to(device)
        rows = torch.arange(B, device=device)

        r = r0(idx_slice, B, rows, u_idx, v_idx, delta_chunk)
        chunk_out = torch.empty((B, width, *tail), dtype=torch.float32, device=device)
        k_start = 0
        if read_k0:
            chunk_out[:, 0] = readout(r, rows, u_idx, v_idx)
            k_start = 1
        for k_out in range(k_start, width):
            r = step(r, rows, u_idx, v_idx, delta_chunk)
            chunk_out[:, k_out] = readout(r, rows, u_idx, v_idx)

        out[idx_slice] = chunk_out.cpu()

    return torch.log1p(out.clamp_min(0.0)) if compress else out


# --- shared readouts -------------------------------------------------------


def _read_pair(r: Tensor, rows: Tensor, u_idx: Tensor, v_idx: Tensor) -> Tensor:
    """Endpoint-pair readout ``(r_u, r_v)`` for the SIGN-shaped caches."""
    return torch.stack([r[rows, u_idx], r[rows, v_idx]], dim=1)


def _read_endpoint_sum(r: Tensor, rows: Tensor, u_idx: Tensor, v_idx: Tensor) -> Tensor:
    """Endpoint-sum readout ``(e_u + e_v)^T r``."""
    return r[rows, u_idx] + r[rows, v_idx]


def _read_endpoint(endpoint: int) -> _ReadoutFn:
    """Single-endpoint readout ``r_w`` at the V-token w (0 = u, 1 = v)."""
    assert endpoint in (0, 1)
    return lambda r, rows, u_idx, v_idx: r[rows, (u_idx, v_idx)[endpoint]]


# --- shared initial vectors ------------------------------------------------


def _indicator_r0(pre: FeaturePrecompute, at_u: bool, at_v: bool) -> _InitFn:
    """Endpoint-indicator initial vector: ``e_u``, ``e_v``, or ``e_u + e_v``.

    ``u != v`` for any legitimate query, so the two writes never collide.
    """
    n, device = pre.num_nodes, _compute_device()

    def r0(
        idx_slice: slice, B: int, rows: Tensor, u_idx: Tensor, v_idx: Tensor, dc: Tensor
    ) -> Tensor:
        r = torch.zeros((B, n), dtype=torch.float32, device=device)
        if at_u:
            r[rows, u_idx] = 1.0
        if at_v:
            r[rows, v_idx] = 1.0
        return r

    return r0


def _ones_r0(pre: FeaturePrecompute) -> _InitFn:
    """All-ones initial vector ``r_0 = 𝟙`` (the row-sum signal)."""
    n, device = pre.num_nodes, _compute_device()
    return lambda s, B, rows, u, v, dc: torch.ones((B, n), dtype=torch.float32, device=device)


def _canonical_degree_r0(pre: FeaturePrecompute) -> _InitFn:
    """Canonical-degree initial vector ``r_0 = d^c``: broadcast G-degree,
    then +δ at u, v for queries where the canonical graph differs from G
    (PLUS non-edge: +1; MINUS edge: -1; otherwise 0)."""
    n, device = pre.num_nodes, _compute_device()
    deg_dev = pre.deg.to(device).to(torch.float32)

    def r0(
        idx_slice: slice, B: int, rows: Tensor, u_idx: Tensor, v_idx: Tensor, dc: Tensor
    ) -> Tensor:
        r = deg_dev.unsqueeze(0).expand(B, n).clone()
        r[rows, u_idx] = r[rows, u_idx] + dc
        r[rows, v_idx] = r[rows, v_idx] + dc
        return r

    return r0


# ---------------------------------------------------------------------------
# walk_adj_v_u: pure-A multi-hop walk counts ((A^c_G)^k)_{u,v}
# ---------------------------------------------------------------------------


def compute_walk_adj_v_u(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused u^T A^k v; `.factored.compute_walk_adj_v_u_factored` owns the cell.

    Per-query iteration on ``A_G`` from ``r_0 = e_u``, with the rank-2
    correction ``A^c_G = A_G + δ (e_u e_v^T + e_v e_u^T)`` applied at every
    step. Under PLUS the edit reaches only non-edge queries (``δ = +1``),
    under MINUS only edge queries (``δ = -1``); at ``δ = 0`` the update
    vanishes because ``A^c`` already equals ``A_G``.
    """
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="A",
        r0=_indicator_r0(pre, at_u=True, at_v=False),
        readout=_read_endpoint(1),
    )


def compute_walk_adj_w_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    k_max: int = 5,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused w^T A^k w; `.factored.compute_walk_adj_w_w_factored` owns the cell.

    The signal is the endpoint's own indicator, so the two endpoints cannot
    share an iteration: two propagations per batch against the factored
    path's one shared endpoint tensor, as for the ``D+A`` return.
    """
    assert endpoint in (0, 1)
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="A",
        r0=_indicator_r0(pre, at_u=endpoint == 0, at_v=endpoint == 1),
        readout=_read_endpoint(endpoint),
    )


def compute_a_endpoint_entries(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Fused ``((A^c)^k)_{p_a, p_b}``, raw;
    `.factored.compute_a_endpoint_entries_corrected` owns the tensor. One
    iteration per signal endpoint ``b``, each read at both endpoints."""
    return torch.stack(
        [
            _propagate_readout(
                edges,
                pre,
                width=k_max + 1,
                chunk_size=chunk_size,
                canonical=canonical,
                family="A",
                r0=_indicator_r0(pre, at_u=b == 0, at_v=b == 1),
                readout=_read_pair,
                pair=True,
                read_k0=True,
                compress=False,
            )
            for b in (0, 1)
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# walk_adj_ones_*: canonical-graph-corrected SIGN-style endpoint walk row-sums
# ---------------------------------------------------------------------------


def compute_walk_adj_ones_cache(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 16_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Filtered-signal evaluation cache* (row-sum, ψ = 𝟙) on A^c_G.

    Canonical-graph SIGN-style walk counts at endpoints u and v. Returns
    ``(num_edges, k_max, 2)`` where ``out[i, k-1, a]`` is
    ``log1p((A^c_G^k 1)_{p_a})`` with ``p_0 = edges[i,0]`` (u) and
    ``p_1 = edges[i,1]`` (v). The cache stores ``log1p`` values;
    consumers that need raw counts reconstruct ``a_k = expm1(·)`` and
    re-compress with ``log1p`` after aggregating.

    Fused-path implementation: for each query, maintain a per-query
    vector ``r ∈ R^n`` initialized to all-ones, iterate
    ``r ← A^c_G · r`` (sparse matmul) with the same signed rank-2
    correction used in `compute_walk_adj_v_u`, and read off
    ``r[u]`` and ``r[v]`` at each step. Output transferred GPU→CPU
    once per chunk.
    """
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="A",
        r0=_ones_r0(pre),
        readout=_read_pair,
        pair=True,
    )


def _endpoint_counts(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int,
    adj_ones_cache: Float[Tensor, "num_edges k_max 2"] | None,
    canonical: Canonical,
) -> tuple[Float[Tensor, "num_edges k_max"], Float[Tensor, "num_edges k_max"]]:
    """Raw endpoint row-sums ``(a_k(u), a_k(v))``, computing the cache if absent.

    `compute_walk_adj_ones_cache` stores ``log1p`` values, so the
    readouts that pool the endpoints in linear space have to undo it first.
    """
    if adj_ones_cache is None:
        adj_ones_cache = compute_walk_adj_ones_cache(edges, pre, k_max=k_max, canonical=canonical)
    return torch.expm1(adj_ones_cache[:, :, 0]), torch.expm1(adj_ones_cache[:, :, 1])


def compute_walk_adj_ones_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    k_max: int = 5,
    adj_ones_cache: Float[Tensor, "num_edges k_max 2"] | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused w^T A^k 1; `.factored.compute_walk_adj_ones_w_factored` owns the cell.

    ``endpoint = 0`` returns the u-endpoint stack, ``endpoint = 1`` the v-endpoint.
    Pass ``adj_ones_cache`` to share one iteration across all three tokens.
    """
    assert endpoint in (0, 1)
    if adj_ones_cache is None:
        adj_ones_cache = compute_walk_adj_ones_cache(edges, pre, k_max=k_max, canonical=canonical)
    return adj_ones_cache[:, :, endpoint].contiguous()


def compute_walk_adj_ones_esum(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    adj_ones_cache: Float[Tensor, "num_edges k_max 2"] | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused (u+v)^T A^k 1; `.factored.compute_walk_adj_ones_esum_factored` owns the cell.

    Pools in linear walk-count space, so the cache's ``log1p`` is undone and
    reapplied around the sum.
    """
    a_u, a_v = _endpoint_counts(edges, pre, k_max, adj_ones_cache, canonical)
    return torch.log1p(a_u + a_v)


def compute_walk_adj_ones_ediff(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    adj_ones_cache: Float[Tensor, "num_edges k_max 2"] | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused (u-v)^T A^k 1; `.factored.compute_walk_adj_ones_ediff_factored` owns the cell.

    Subtracts in linear walk-count space, so the cache's ``log1p`` is undone
    first. That round-trip costs a few ULPs the factored path does not pay;
    the float32 cancellation when ``a_u ≈ a_v`` at large magnitude is
    inherent to the readout and neither path avoids it.
    """
    a_u, a_v = _endpoint_counts(edges, pre, k_max, adj_ones_cache, canonical)
    return torch.log1p(torch.abs(a_u - a_v))


# ---------------------------------------------------------------------------
# walk_q_w_w / walk_q_esum_esum: closed walks on the Levi graph at V- and E-tokens
# ---------------------------------------------------------------------------


def compute_walk_q_w_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    k_max: int = 5,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused w^T (D+A)^k w; `.factored.compute_walk_q_w_w_factored` owns the cell.

    The signal is the endpoint's own indicator, so the two endpoints cannot share
    an iteration: two propagations per batch, against the factored path's
    one shared endpoint tensor.
    """
    assert endpoint in (0, 1)
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="D+A",
        r0=_indicator_r0(pre, at_u=endpoint == 0, at_v=endpoint == 1),
        readout=_read_endpoint(endpoint),
    )


def compute_walk_q_esum_esum(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused (u+v)^T (D+A)^k u+v; `.factored.compute_walk_q_esum_esum_factored` owns the cell.

    Iterates ``(D+A)^c`` per query from ``r_0 = e_u + e_v``, applying the
    rank-1 edit ``δ (e_u + e_v)(e_u + e_v)^T`` at every step.
    """
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="D+A",
        r0=_indicator_r0(pre, at_u=True, at_v=True),
        readout=_read_endpoint_sum,
    )


# ---------------------------------------------------------------------------
# walk_q_ones_w / walk_q_deg_esum / walk_q_deg_w: Levi row-sums read at the V- and E-tokens
# ---------------------------------------------------------------------------


def compute_walk_q_ones_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    k_max: int = 5,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """Fused w^T (D+A)^k 1; `.factored.compute_walk_q_ones_w_factored` owns the cell.

    Two propagations per query, one per V-token, like
    `compute_walk_q_w_w`.
    """
    assert endpoint in (0, 1)
    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="D+A",
        r0=_ones_r0(pre),
        readout=_read_endpoint(endpoint),
    )


def compute_walk_q_deg_esum(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    k_min: int = 1,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """Fused (u+v)^T (D+A)^k d; `.factored.compute_walk_q_deg_esum_factored` owns the cell.

    Seeds the iteration at ``r_0 = d^c`` and reads before the first matmul,
    so output dim ``k`` is the reading after ``k`` steps.
    """
    return _propagate_readout(
        edges,
        pre,
        width=k_max - k_min + 1,
        chunk_size=chunk_size,
        canonical=canonical,
        family="D+A",
        r0=_canonical_degree_r0(pre),
        readout=_read_endpoint_sum,
        read_k0=k_min == 0,
    )


def compute_walk_q_deg_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    k_max: int = 5,
    k_min: int = 1,
    chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """Fused w^T (D+A)^k d; `.factored.compute_walk_q_deg_w_factored` owns the cell.

    Shares the ``r_0 = d^c`` seed with `compute_walk_q_deg_esum` and
    differs only in the readout, at the V-token rather than the
    endpoint-sum pool.
    """
    assert endpoint in (0, 1)
    return _propagate_readout(
        edges,
        pre,
        width=k_max - k_min + 1,
        chunk_size=chunk_size,
        canonical=canonical,
        family="D+A",
        r0=_canonical_degree_r0(pre),
        readout=_read_endpoint(endpoint),
        read_k0=k_min == 0,
    )


# ---------------------------------------------------------------------------
# Weighted-signal walks: shared backend for the AA/RA stacks (heuristics.py)
# ---------------------------------------------------------------------------


def _walk_adj_weighted_cache(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    weight_G: Tensor,
    signal: str,
    k_max: int = 5,
    chunk_size: int = 16_000,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """Per-query SIGN-style propagation with a vertex-weight initialization.

    Computes ``r_k[w] = (A^c_G^k weight^c)[w]`` and reads at w ∈ {u, v}
    for each query, where ``weight^c`` matches ``weight_G`` on G with
    canonical-graph-adjusted values at the endpoints u, v under the
    canonical degree. ``signal`` is the spec's signal formula:

        signal="1/log(d)" (AA): weight^c(x) = 1/log(d^c(x))  for d^c(x) ≥ 2
        signal="1/d"      (RA): weight^c(x) = 1/d^c(x)       for d^c(x) ≥ 1

    Iteration uses ``A^c_G`` (unnormalized adjacency on the canonical
    graph). The signed rank-2 correction at u and v matches
    `compute_walk_adj_ones_cache`.

    Output: ``log1p(r_k[u])``, ``log1p(r_k[v])`` for k in [1, k_max]
    (plain log1p compression; the quantity is non-negative).
    """
    d_u, d_v, delta = _endpoint_degrees(pre, edges, canonical)  # d^c at u, v
    w_fn = _signal_weight_fn(signal)
    w_u_canon = w_fn(d_u)
    w_v_canon = w_fn(d_v)

    n, device = pre.num_nodes, _compute_device()
    weight_G_dev = weight_G.to(device)

    def r0(
        idx_slice: slice, B: int, rows: Tensor, u_idx: Tensor, v_idx: Tensor, dc: Tensor
    ) -> Tensor:
        # r_0[w] = weight^c(w): broadcast weight_G, then override at u, v.
        r = weight_G_dev.unsqueeze(0).expand(B, n).contiguous()
        r[rows, u_idx] = w_u_canon[idx_slice].to(device)
        r[rows, v_idx] = w_v_canon[idx_slice].to(device)
        return r

    return _propagate_readout(
        edges,
        pre,
        width=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        family="A",
        r0=r0,
        readout=_read_pair,
        pair=True,
        delta=delta,
    )


def _weighted_k0_at_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    signal: str,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, " num_edges"]:
    """k=0 value of the AA/RA family at the token's vertex w:
    ``weight^c(w)``.

    Returns ``1/log(d^c(w))`` (signal="1/log(d)", zero when d^c(w) < 2)
    or ``1/d^c(w)`` (signal="1/d", zero when d^c(w) < 1). Canonical-
    graph-corrected via `_endpoint_degrees`. Used to construct
    the depth-0 entry of the AA/RA stack — the principled subsumption
    of the degree block's reciprocal column.
    """
    assert endpoint in (0, 1)
    d_u, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    return _signal_weight_fn(signal)((d_u, d_v)[endpoint])
