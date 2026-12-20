"""Witness-set aggregations, degree-based features, and clustering coefficient.

Owns the intrinsic-TEI heuristic family (witness-set features on
``N(u) ∩ N(v)``: CN count, AA, RA, degree summaries) plus the
canonical-graph-corrected degree features (``compute_deg_v``,
``compute_deg_e``), the V-token AA/RA stack
(``_walk_adj_weighted_w``, one body taking the signal formula), and the
V-token local clustering coefficient (``compute_local_cc_v``).

The witness-set helpers (``compute_heur``,
``_compute_cn_counts``) consume `adjoverlap` from
``vephormer.link_prediction.sparse.overlap`` to materialize the
common-neighbor sparse mask. The AA/RA stack delegates the
propagation kernel to `_walk_adj_weighted_cache` in `.walks`
and the per-vertex weight vectors to
`FeaturePrecompute.signal_weights`; this module supplies the
depth-0 prepend. It has a factored twin,
`.factored.compute_walk_adj_weighted_w_factored`, which owns the cell.
Both take the signal formula as an argument rather than resolving it to a
per-signal entry point, so a signal added to the schema reaches the same
body instead of whichever one a fallback would name.

The per-vertex triangle count is built lazily into ``pre.derived`` (one
entry per compute device) and amortized across every call that shares a
precompute: first call builds it, later calls read it. See
`_get_triangle_count`.
"""

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.features.canonical import (
    Canonical,
    _endpoint_degrees,
)
from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _compute_device,
    _safe_inv,
)
from vephormer.link_prediction.features.walks import (
    _walk_adj_weighted_cache,
    _weighted_k0_at_w,
)
from vephormer.link_prediction.sparse.csr import csr_row_ids
from vephormer.link_prediction.sparse.overlap import adjoverlap

# ---------------------------------------------------------------------------
# Witness-set aggregations over N(u) ∩ N(v)
# ---------------------------------------------------------------------------


def compute_heur(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    batch_size: int = 50_000,
) -> Float[Tensor, "num_edges 7"]:
    """*Heuristic feature — witness-set aggregations over N(u) ∩ N(v), auto-TEI.* Heur.

    7 features per edge (CN count + 4 CN-degree summaries + 2 classical
    inverse-weighted heuristics):
        0: CN(u, v) = |N(u) ∩ N(v)|              — count
        1: sum_{w ∈ CN} d(w)                     — sum of CN degrees
        2: max_{w ∈ CN} d(w)  (0 if no CN)       — max CN degree
        3: min_{w ∈ CN} d(w)  (0 if no CN)       — min CN degree
        4: mean_{w ∈ CN} d(w) (0 if no CN)       — mean CN degree
        5: AA(u, v) = Σ_{w ∈ CN} 1/log(d(w))     — Adamic-Adar
        6: RA(u, v) = Σ_{w ∈ CN} 1/d(w)          — resource allocation

    All TEI by construction: identical on G and G ⊖ (u, v) because the
    witness set and witness degrees are independent of (u, v)'s status.

    Runs on CUDA when available. The adjacency CSR and degree/weight
    vectors come from ``pre.witness_inputs`` (device-cached — this kernel
    runs once per training batch, and re-uploading the full CSR per call
    dominated its cost at OGB scale); only ``edges`` moves per call. The
    per-batch sparse intersection and matmul stay on GPU. Output tensor
    is on the compute device; caller's ``.to(target)`` cast finalizes
    placement.
    """
    device = _compute_device()
    n_edges = edges.size(0)
    edges_dev = edges.to(device)
    adj_csr_dev, deg_dev, inv_deg_dev, inv_log_deg_dev = pre.witness_inputs(device)

    cn_count = torch.zeros(n_edges, dtype=torch.float32, device=device)
    deg_sum = torch.zeros(n_edges, dtype=torch.float32, device=device)
    deg_max = torch.zeros(n_edges, dtype=torch.float32, device=device)
    deg_min = torch.zeros(n_edges, dtype=torch.float32, device=device)
    aa_score = torch.zeros(n_edges, dtype=torch.float32, device=device)
    ra_score = torch.zeros(n_edges, dtype=torch.float32, device=device)
    for start in range(0, n_edges, batch_size):
        end = min(start + batch_size, n_edges)
        batch = edges_dev[start:end].t().contiguous()
        overlap = adjoverlap(adj_csr_dev, batch)
        overlap_csr = overlap.to_sparse_csr()
        cn_count[start:end] = (
            torch.sparse.sum(overlap, dim=1).to_dense().squeeze(-1).to(torch.float32)
        )
        deg_sum[start:end] = (
            torch.sparse.mm(overlap_csr, deg_dev.unsqueeze(-1)).squeeze(-1).to(torch.float32)
        )
        ra_score[start:end] = (
            torch.sparse.mm(overlap_csr, inv_deg_dev.unsqueeze(-1)).squeeze(-1).to(torch.float32)
        )
        aa_score[start:end] = (
            torch.sparse.mm(overlap_csr, inv_log_deg_dev.unsqueeze(-1))
            .squeeze(-1)
            .to(torch.float32)
        )
        # Vectorized per-row max/min over witness-set degrees. The CSR
        # storage gives all witness cols as a flat array; scattering them
        # into per-row slots with amax/amin reductions is what replaces a
        # per-row loop. ``include_self=False`` leaves a row with no common
        # neighbour at its initial 0, which is the documented value.
        crow = overlap_csr.crow_indices()
        col = overlap_csr.col_indices()
        b_local = end - start
        flat_degs = deg_dev[col.to(torch.long)]
        row_idx = csr_row_ids(crow)
        chunk_max = torch.zeros(b_local, dtype=torch.float32, device=crow.device)
        chunk_min = torch.zeros(b_local, dtype=torch.float32, device=crow.device)
        chunk_max.scatter_reduce_(0, row_idx, flat_degs, reduce="amax", include_self=False)
        chunk_min.scatter_reduce_(0, row_idx, flat_degs, reduce="amin", include_self=False)
        deg_max[start:end] = chunk_max
        deg_min[start:end] = chunk_min

    deg_mean = torch.where(
        cn_count > 0, deg_sum / cn_count.clamp_min(1.0), torch.zeros_like(cn_count)
    )
    return torch.stack([cn_count, deg_sum, deg_max, deg_min, deg_mean, aa_score, ra_score], dim=1)


# ---------------------------------------------------------------------------
# w^T A^k 1/log(d) and w^T A^k 1/d: degree-weighted row-sums at w
# ---------------------------------------------------------------------------


def _walk_adj_weighted_w(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    signal: str,
    k_max: int,
    k_min: int,
    cache: Float[Tensor, "num_edges k_max 2"] | None,
    canonical: Canonical,
) -> Float[Tensor, "num_edges k_out"]:
    """Shared body of the weighted-signal V-class stacks (AA/RA): build
    (or reuse) the weighted-propagation cache, slice the endpoint column,
    optionally prepend the depth-0 entry ``log1p(weight^c(w))``."""
    assert endpoint in (0, 1)
    if cache is None:
        cache = _walk_adj_weighted_cache(
            edges, pre, pre.signal_weights(signal), signal, k_max=k_max, canonical=canonical
        )
    out = cache[:, :, endpoint].contiguous()
    if k_min == 0:
        w0 = _weighted_k0_at_w(edges, pre, endpoint, signal, canonical=canonical)
        out = torch.cat([torch.log1p(w0).unsqueeze(1), out], dim=1)
    return out


# ---------------------------------------------------------------------------
# Deg per token class
# ---------------------------------------------------------------------------


def compute_deg_v(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges 2"]:
    """*Heuristic feature — per-V-token degree, outside bilinear class.* Deg_v.

    V-token Deg: {d^c(w), 1/d^c(w)} for w = u or v.
    """
    assert endpoint in (0, 1)
    d_u, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    d = (d_u, d_v)[endpoint]
    return torch.stack([d, _safe_inv(d)], dim=1)


def compute_deg_e(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges 2"]:
    """*Heuristic feature — E-token degree, outside bilinear class.* Deg_e.

    E-token Deg: {d^c(u)+d^c(v), |d^c(u)-d^c(v)|}. Swap-symmetric.
    """
    d_u, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    return torch.stack([d_u + d_v, (d_u - d_v).abs()], dim=1)


# ---------------------------------------------------------------------------
# LocalCC: V-token local clustering coefficient on G^c
# ---------------------------------------------------------------------------


def _get_triangle_count(pre: FeaturePrecompute, batch_size: int = 50_000) -> Tensor:
    """Lazy-cache per-vertex triangle count ``T_G(w) = (1/2)(A^3)_{ww}``.

    Sparse implementation: ``T(i) = (1/2) · Σ_{j ∈ N(i)} |N(i) ∩ N(j)|``.
    Each triangle ``{i, j, k}`` contributes 2 to the sum at vertex ``i``
    (once from ``j`` ∈ N(i), once from ``k`` ∈ N(i)); the ``/2`` recovers
    the triangle count. Computed by iterating every directed edge of A
    once, batching ``adjoverlap`` queries for the common-neighbor count,
    and scatter-adding into per-vertex bins.

    Cost: ``O(nnz(A) · avg_deg)`` — empirically 10×–600× faster than the
    naive dense ``diag(A^3)`` even at Planetoid scale (PubMed: 17.7s →
    28ms). Scales to OGBL without modification.

    Cached in ``pre.derived`` so subsequent LocalCC calls skip the
    recompute. Keyed by device — a cache built on one device would
    return a stale-device tensor if later consulted from another.
    """
    adj = pre.adj_csr
    n = pre.num_nodes
    crow = adj.crow_indices()
    cols = adj.col_indices()
    device = crow.device
    cache_key = f"triangle_count/{device.type}{'' if device.index is None else device.index}"
    cached = pre.derived.get(cache_key)
    if cached is not None:
        return cached
    nnz = cols.size(0)

    # Reconstruct the (src, dst) edge list from CSR storage.
    src = csr_row_ids(crow)
    dst = cols.to(torch.long)

    # Per-edge common-neighbor count, chunked.
    cn_per_edge = torch.zeros(nnz, dtype=torch.float32, device=device)
    for s in range(0, nnz, batch_size):
        e = min(s + batch_size, nnz)
        batch = torch.stack([src[s:e], dst[s:e]], dim=0).contiguous()
        overlap = adjoverlap(adj, batch)
        cn_per_edge[s:e] = torch.sparse.sum(overlap, dim=1).to_dense().squeeze(-1).to(torch.float32)

    tri = torch.zeros(n, dtype=torch.float32, device=device)
    tri.scatter_add_(0, src, cn_per_edge)
    result = tri / 2.0
    pre.derived[cache_key] = result
    return result


def _compute_cn_counts(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    batch_size: int = 50_000,
) -> Tensor:
    """Common-neighbor count ``|N_G(u) ∩ N_G(v)|`` per query.

    Used by ``compute_local_cc_v`` to apply the canonical-graph triangle-count
    correction. Wraps ``adjoverlap`` (the same kernel ``compute_heur``
    uses, just sum-without-degrees), chunked at ``batch_size`` so
    HeaRT-scale eval (500 negatives per positive) doesn't materialize
    one global ``adjoverlap`` output.

    Runs on ``pre.adj_csr``'s device (CPU in the training pipeline),
    deliberate and measured: the searchsorted intersection is
    memory-bound and CPU/GPU run at parity (0.11 s vs 0.107 s per 50k
    queries at 576k nodes / 29M nnz), and the CPU path transfers
    nothing. ``compute_heur`` differs because its degree-weighted spmv
    reductions DO run on GPU, so it caches the adjacency there via
    ``pre.witness_inputs``.
    """
    n_edges = edges.size(0)
    if n_edges == 0:
        return torch.zeros(0, dtype=torch.float32)
    out = torch.zeros(n_edges, dtype=torch.float32)
    for s in range(0, n_edges, batch_size):
        e = min(s + batch_size, n_edges)
        batch = edges[s:e].t().contiguous()
        overlap = adjoverlap(pre.adj_csr, batch)
        out[s:e] = torch.sparse.sum(overlap, dim=1).to_dense().squeeze(-1).to(torch.float32)
    return out


def compute_local_cc_v(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    endpoint: int,
    cn_cache: Tensor | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges 1"]:
    """*Boundary class, Prop 5(2) — branching tensor contraction.* LocalCC_v.

    Outside the bilinear-form class: triangle counting at w sums
    ``Σ_a A_{w,a} · g((A w)_a)``, a "tree" branch in the tensor diagram.
    Not subsumed by Option-A/B/C basis swaps.

    V-token local clustering coefficient on the canonical graph ``G^c(u, v)``.

    For endpoint w ∈ {u, v}:
        T^c(w) = T_G(w) + δ · CN_G(u, v)
        LocalCC^c(w) = 2 · T^c(w) / (d^c(w) · (d^c(w) - 1))   if d^c(w) ≥ 2 else 0

    ``δ · CN_G(u, v)`` is the triangle delta at both endpoints — adding
    or removing the candidate edge changes each endpoint's triangle
    count by one per common neighbor.

    Output: 1 dim per V-token, bounded in [0, 1], hence ``standardize:
    identity``. V-class because the feature names only w's identity on the
    shared canonical-graph state.

    ``cn_cache``: optional precomputed CN counts to share across the
    two V-token calls (one CN compute per batch instead of two).
    """
    assert endpoint in (0, 1)
    if cn_cache is None:
        cn_cache = _compute_cn_counts(edges, pre)
    t_g = _get_triangle_count(pre)
    src = edges[:, 0]
    dst = edges[:, 1]
    d_u, d_v, delta = _endpoint_degrees(pre, edges, canonical)

    endpoint_idx = (src, dst)[endpoint].to(torch.long)
    # Triangle count clamped to be non-negative; a CN > T_G(w) case
    # under MINUS is mathematically impossible but defensively guarded.
    t_endpoint = (t_g[endpoint_idx] + delta * cn_cache).clamp_min(0.0)  # (B,)

    d_endpoint = (d_u, d_v)[endpoint]

    # Standard CC formula; 0 when d < 2 (degenerate denominator).
    denom = (d_endpoint * (d_endpoint - 1.0)).clamp_min(1e-6)
    cc = torch.where(
        d_endpoint >= 2.0,
        2.0 * t_endpoint / denom,
        torch.zeros_like(t_endpoint),
    )
    return cc.unsqueeze(1)
