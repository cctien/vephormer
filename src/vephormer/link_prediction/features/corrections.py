"""Per-query canonical corrections: the Duhamel recursions.

Given a base-graph propagation from `.propagation`, these turn readings
on ``G`` into readings on the canonical graph ``G^c`` -- rank-2 for the
A-operator edit, rank-1 for the D+A / D-A edits, in both the monomial and
Chebyshev bases. Pure tensor algebra: no propagation, no per-query state
beyond the arguments. Every correction here is O(B·K²) total, dominated
by the upstream propagation.

The contrast: the *fused* path (e.g. ``compute_walk_adj_v_u`` in
`.walks`) iterates the modified operator $A^c_G$ per query,
applying the rank-low Δ-correction inside each step of the loop.
The *factored* path (this module) separates them — base propagation
on $A_G$ happens once (per batch or globally, shared across
features), and the per-query Δ-contribution is computed as an
algebraic polynomial in cached endpoint scalars via the Duhamel
recursion.

Math (rank-2 case: the A-operator edit). For each query, the canonical-graph operator
is ``A^c_G = A_G + δ · K`` with ``K = e_u e_v^T + e_v e_u^T`` and
``δ ∈ {-1, 0, +1}`` the signed canonical indicator from
``_canonical_delta``. For any initial vector ``v_0`` and
``v_k = (A_G + δ K)^k v_0``:

    (v_k)_w = (A_G^k v_0)_w
              + δ · Σ_{j=0}^{k-1}
                  [(A_G^{k-1-j})_{w, u} · (v_j)_v
                   + (A_G^{k-1-j})_{w, v} · (v_j)_u]

Each correction step contributes one factor of δ; higher-order
``δ^m`` terms compose automatically through the feedback in ``v_j``.

Math (rank-1 case: the D+A / D-A edits; the D-A instance uses the
signed signal ``q = e_u - e_v``). With ``A^c_G + D^c_G = (D_G + A_G) + δ · q q^T``
where ``q = e_u + e_v``. For ``v_k = ((D_G + A_G) + δ q q^T)^k v_0``:

    (v_k)_w = ((D_G + A_G)^k v_0)_w
              + δ · Σ_{j=0}^{k-1}
                  ((D_G + A_G)^{k-1-j})_{w, u} · ((v_j)_u + (v_j)_v)
                + δ · Σ_{j=0}^{k-1}
                  ((D_G + A_G)^{k-1-j})_{w, v} · ((v_j)_u + (v_j)_v)

For w ∈ {u, v}, both computable in O(K^2) per query using cached:
- Endpoint power entries M[j, a, b] = (A_G^j)_{p_a, p_b} or
  ((D+A)^j)_{p_a, p_b} for a, b ∈ {0, 1}.
- Initial-vector readings (A_G^j v_0)_{p_a} or ((D+A)^j v_0)_{p_a}.

The endpoint entries are computed via a single shared per-batch
propagation per operator (A, or D+A); the initial-vector readings are
either query-dependent (u^T A^k v: v_0 = e_v, readings come from the
endpoint cache itself; (u+v)^T (D+A)^k d: v_0 = d^c, query-dependent) or
globally precomputable ((.)^T A^k 1: v_0 = 1; w^T (D+A)^k 1: v_0 = 1;
the (D+A) self-walks: v_0 = e_w — endpoint-cache only). All caches are computed on G; the canonical-graph correction
is applied entirely through the signed Δ-recursions.
"""

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.features.basis import (
    _chebyshev_rescale,
)
from vephormer.link_prediction.features.canonical import (
    Canonical,
    _endpoint_degrees,
)
from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _signal_weight_fn,
)
from vephormer.link_prediction.features.propagation import (
    compute_p_endpoint_powers_on_g,
)

# ---------------------------------------------------------------------------
# Monomial-basis rank-1 / rank-2 Duhamel correction primitives
# ---------------------------------------------------------------------------


def _rank2_correction(
    endpoint_powers: Float[Tensor, "num_edges k_plus_1 2 2"],
    base_at_uv: Float[Tensor, "num_edges k_plus_1 2"],
    delta: Tensor,
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """Apply the rank-2 factored canonical-graph correction at the query's endpoints.

    Given the base values ``(A_G^k v_0)_{p_a}`` for a ∈ {0, 1} (the
    readings on G without any correction), the on-G endpoint-power
    tensor ``endpoint_powers`` (shape ``(B, K+1, 2, 2)``, entries
    ``(A_G^k)_{p_a, p_b}``), and the signed canonical-graph indicator
    ``delta``, compute the canonical-graph-corrected values
    ``((A_G + δ · K)^k v_0)_{p_a}`` via the Duhamel recursion:

        w[i, k, a] = base_at_uv[i, k, a]
                    + δ_i · Σ_{j=0}^{k-1}
                        [endpoint_powers[i, k-1-j, a, 0] · w[i, j, 1]
                         + endpoint_powers[i, k-1-j, a, 1] · w[i, j, 0]]

    Each correction step picks up one factor of ``δ``; higher-order
    ``δ^m`` terms accumulate through the feedback in ``w[i, j, ·]``.

    The recursion
    is causally sequential in ``k`` (``w[k]`` depends on ``w[j < k]``),
    so it cannot collapse to a single global einsum; one einsum per
    ``k`` drops the kernel-launch count from ``K (K + 1) / 2`` (inner
    ``j`` loop) to ``K``, which is what dominates wall time at small B.

    For queries with ``δ_i = 0`` (canonical graph equals G), the
    correction is zero, so ``w[i, ...] = base_at_uv[i, ...]`` directly.
    """
    _, k_plus_1, _ = base_at_uv.shape
    k_max = k_plus_1 - 1

    delta_f = delta.to(base_at_uv.device, dtype=torch.float32)
    w = torch.zeros_like(base_at_uv)
    w[:, 0, :] = base_at_uv[:, 0, :]

    # Σ over (j in [0, k-1], c in [0, 1]) of endpoint_powers[k-1-j, a, c] · w[j, 1-c].
    #
    # Both index reversals are folded into one hoisted flip of the *read-only*
    # endpoint tensor: dim 1 reverses the j-axis, dim 3 the c-axis. Substituting
    # c' = 1-c turns the w-side swap into an ordinary w[:, :k] read, so the loop
    # body allocates nothing (torch.flip always copies, and the endpoint tensor
    # reaches several GiB at ogbl-ppa scale).
    #
    # With ``rev[:, m] = endpoint_powers[:, k_max - m]``, the slice giving
    # ``rev_slice[j] = endpoint_powers[k-1-j]`` is ``rev[:, k_max + 1 - k :]``.
    rev = endpoint_powers.flip(dims=[1, 3])
    for k in range(1, k_max + 1):
        contrib = torch.einsum("bjac,bjc->ba", rev[:, k_max + 1 - k :], w[:, :k])
        w[:, k] = base_at_uv[:, k] + delta_f[:, None] * contrib

    return w


def _rank2_p_correction(
    M_P_onG: Float[Tensor, "num_edges k_plus_1 2 2"],
    delta: Tensor,
    d_u_c: Tensor,
    d_v_c: Tensor,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Lift on-G endpoint powers to canonical-G via the rank-2 P-correction.

    Given the on-G endpoint power tensor ``M_P_onG`` produced by
    `compute_p_endpoint_powers_on_g` (so ``M_P_onG[i, k, a, b] =
    (P_G^k)_{p_a, p_b}``), the signed canonical-graph indicator
    ``delta``, and the canonical-graph degrees at the two endpoints
    ``d_u_c, d_v_c``, returns ``M_canon`` of the same shape with entries
    ``(P^c_G^k)_{p_a, p_b}``.

    Math. The canonical operator is ``P^c_G = P_G + δ · Δ_P`` where
    ``Δ_P`` is rank-2, supported only on rows ``u`` and ``v``. Unifying
    the non-isolated case (PLUS always; MINUS with ``d_G(w) ≥ 2``) and
    the MINUS-isolated case (``d_G(w) = 1`` so removing edge ``(u, v)``
    leaves ``d^c(w) = 0``):

        Δ_P_{u, y} = (non_iso_u · 1_{y = v} - (2 · non_iso_u - 1) · (P_G)_{u, y})
                     / max(d^c(u), 1)

    where ``non_iso_u = 1`` for non-isolated u and ``0`` for the
    MINUS-isolated case (and symmetrically for v). Both branches reduce
    to the same numerator/denominator form modulo the ``non_iso``
    indicator — no per-query case split. The ``(2 · non_iso - 1)``
    factor flips the sign of the ``P_G`` term in the isolated case:
    there ``P^c`` has an all-zero row at ``u``, so ``δ · Δ_P_u = -P_u``
    and with ``δ = -1`` the update is ``Δ_P_u = +P_u``, not ``-P_u``.

    Duhamel expansion of ``(P_G + δ · Δ_P)^k``:

        M_canon[k, a, b] = M_onG[k, a, b]
          + δ · Σ_{j=0}^{k-1}
            [ M_canon[j, a, 0]
                · (non_iso_u · M_onG[k-1-j, 1, b]
                   - (2 · non_iso_u - 1) · M_onG[k-j, 0, b])
                / max(d^c(u), 1)
            + M_canon[j, a, 1]
                · (non_iso_v · M_onG[k-1-j, 0, b]
                   - (2 · non_iso_v - 1) · M_onG[k-j, 1, b])
                / max(d^c(v), 1) ]

    Causally sequential in ``k`` (``M_canon[k]`` depends on
    ``M_canon[j < k]``); the inner ``j`` sum at each ``k`` collapses to
    a single einsum. Queries with ``δ_i = 0`` (canonical equals G) get
    contribution zero, so ``M_canon[i] = M_onG[i]`` directly.
    """
    _n_edges, k_plus_1, _, _ = M_P_onG.shape
    k_max = k_plus_1 - 1

    if k_max == 0:
        return M_P_onG.clone()

    device = M_P_onG.device
    delta_f = delta.to(device, dtype=torch.float32)
    d_u_cf = d_u_c.to(device, dtype=torch.float32)
    d_v_cf = d_v_c.to(device, dtype=torch.float32)

    non_iso_u = (d_u_cf > 0).to(M_P_onG.dtype).view(-1, 1, 1)
    non_iso_v = (d_v_cf > 0).to(M_P_onG.dtype).view(-1, 1, 1)
    inv_d_u = (1.0 / d_u_cf.clamp_min(1.0)).view(-1, 1, 1)
    inv_d_v = (1.0 / d_v_cf.clamp_min(1.0)).view(-1, 1, 1)

    M = torch.zeros_like(M_P_onG)
    M[:, 0, :, :] = M_P_onG[:, 0, :, :]

    # j-axis indexes the Duhamel sum from j = 0 to k-1, reading the on-G
    # stack at (k - 1 - j) or (k - j). M_P_onG is read-only here, so the
    # reversal is hoisted: with ``rev[:, m] = M_P_onG[:, k_max - m]``, the
    # (k-1-j) family is ``rev[:, k_max + 1 - k :]`` and the (k-j) family is
    # ``rev[:, k_max - k : k_max]``.
    rev = M_P_onG.flip(dims=[1])
    for k in range(1, k_max + 1):
        G_vb_km1_j = rev[:, k_max + 1 - k :, 1, :]  # (n_edges, k, 2)
        G_ub_km1_j = rev[:, k_max + 1 - k :, 0, :]
        G_ub_k_j = rev[:, k_max - k : k_max, 0, :]
        G_vb_k_j = rev[:, k_max - k : k_max, 1, :]

        A_u = (non_iso_u * G_vb_km1_j - (2.0 * non_iso_u - 1.0) * G_ub_k_j) * inv_d_u
        A_v = (non_iso_v * G_ub_km1_j - (2.0 * non_iso_v - 1.0) * G_vb_k_j) * inv_d_v
        # A_u, A_v: (n_edges, k, 2) — j-axis × b-axis.

        C_u = M[:, :k, :, 0]  # (n_edges, k, 2) — M_canon[j, a, 0]
        C_v = M[:, :k, :, 1]

        # contrib[i, a, b] = Σ_j (C_u[i,j,a] · A_u[i,j,b] + C_v[i,j,a] · A_v[i,j,b])
        contrib = torch.einsum("ija,ijb->iab", C_u, A_u) + torch.einsum("ija,ijb->iab", C_v, A_v)

        M[:, k, :, :] = M_P_onG[:, k, :, :] + delta_f.view(-1, 1, 1) * contrib

    return M


def _endpoint_power_entries(
    pre: FeaturePrecompute,
    edges: Int[Tensor, "num_edges 2"],
    k_max: int,
    canonical: Canonical = Canonical.PLUS,
    chunk_size: int = 10_000,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """*Shared producer — canonical-graph endpoint-power tensor via two-stage factored compute.*

    The four endpoint-pair entries of ``(P^c_G)^k`` for ``k = 0, ..., k_max``.

    Returns ``M`` of shape ``(n_edges, k_max + 1, 2, 2)`` with
    ``M[i, k, a, b] = (P^c_G^k)_{p_a, p_b}`` where ``p_0 = u``, ``p_1 = v``.

    Two-stage factored compute:

    1. **On-G via source-deduplicated propagation** —
       `compute_p_endpoint_powers_on_g` propagates from each
       unique endpoint node exactly once and scatters the four endpoint
       entries into every query slot. Cost ``O(K · |V_active| · nnz(P))``.
    2. **Lift to canonical via rank-2 P-correction** —
       `_rank2_p_correction` applies the Duhamel polynomial to
       transform on-G entries into ``P^c_G`` entries.

    No branches: queries with ``δ = 0`` (canonical equals G) get zero
    contribution from step 2 and pass through unchanged; queries with
    ``δ ≠ 0`` get the full rank-2 correction. The path is per-query
    throughout: a ``δ = 0`` cache build OOMs at OGB scale on small-world
    graphs (PPA, DDI).
    """
    d_u, d_v, delta = _endpoint_degrees(pre, edges, canonical)
    M_onG = compute_p_endpoint_powers_on_g(edges, pre, k_max=k_max, chunk_size=chunk_size)
    return _rank2_p_correction(M_onG, delta, d_u, d_v)


def _rank1_correction(
    endpoint_powers: Float[Tensor, "num_edges k_plus_1 2 2"],
    base_at_uv: Float[Tensor, "num_edges k_plus_1 2"],
    delta: Tensor,
    q_sign: tuple[float, float] = (1.0, 1.0),
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """Apply the rank-1 factored canonical-graph correction at the query's endpoints.

    Rank-1 case with ``Δ = δ · q q^T`` and ``δ ∈ {-1, 0, +1}``, where
    ``q = s_u · e_u + s_v · e_v`` for sign ``(s_u, s_v) = q_sign``:

    - ``q_sign = (1, 1)`` (default): operator ``D+A``, unsigned
      signal ``q = e_u + e_v`` (signless-Levi Gram).
    - ``q_sign = (1, -1)``: operator ``D − A``, signed
      signal ``q = e_u − e_v`` (signed-Levi Gram, ``L = B B^T`` with
      signed ``B``; ``pe_theory.typ``).

    ``endpoint_powers`` is the on-G endpoint-power tensor for the
    corresponding operator (``(D+A)^k`` or ``L^k``). The Duhamel
    expansion is

        r_k = M^k v_0 + δ · Σ_{j=0}^{k-1} (M^{k-1-j} q) · (q^T r_j)

    Reading at endpoint ``a`` (so the row index is ``p_a``,
    ``p_0 = u, p_1 = v``), ``(M^{k-1-j} q)[p_a] = Σ_b s_b · ep[k-1-j, a, b]``
    and ``(q^T r_j) = Σ_b s_b · w[j, b]``::

        w[i, k, a] = base_at_uv[i, k, a]
                    + δ_i · Σ_{j=0}^{k-1}
                        (Σ_b s_b · endpoint_powers[i, k-1-j, a, b])
                        · (Σ_b s_b · w[i, j, b])

    Note the absence of an outer ``s_a`` on the output endpoint axis —
    the q-sign enters only inside the two contracted sums on the
    c-axis. Cleaner than the rank-2 case because ``Δ x = q (q^T x)``
    produces a scalar coefficient (``q^T r_j``) per query, so the
    update has one tensor structure per step instead of two.
    """
    n_edges, k_plus_1, _ = base_at_uv.shape
    k_max = k_plus_1 - 1

    delta_f = delta.to(base_at_uv.device, dtype=torch.float32)
    s_u, s_v = float(q_sign[0]), float(q_sign[1])
    s_vec = torch.tensor([s_u, s_v], dtype=base_at_uv.dtype, device=base_at_uv.device)

    w = torch.zeros_like(base_at_uv)
    w[:, 0, :] = base_at_uv[:, 0, :]

    # Signed pre-sum on the c-axis (b): pow_sum[k, a] =
    # Σ_b s_b · endpoint_powers[k, a, b] = (M^k q)[p_a]. For unsigned
    # q this reduces to the plain row-sum.
    pow_sum = (endpoint_powers * s_vec.view(1, 1, 1, 2)).sum(dim=-1)  # (B, K + 1, 2)
    w_sum = torch.zeros((n_edges, k_plus_1), dtype=base_at_uv.dtype, device=base_at_uv.device)
    w_sum[:, 0] = s_u * w[:, 0, 0] + s_v * w[:, 0, 1]

    # Σ over j in [0, k-1] of pow_sum[k-1-j, a] · w_sum[j]. The j-reversal is
    # hoisted out of the loop (see _rank2_correction): pow_sum is read-only,
    # so one flip serves every k, and rev[:, k_max + 1 - k :] is the slice
    # whose j-th entry is pow_sum[k-1-j]. w_sum is written each step and
    # stays as-is.
    rev = pow_sum.flip(dims=[1])
    for k in range(1, k_max + 1):
        contrib = torch.einsum("bja,bj->ba", rev[:, k_max + 1 - k :], w_sum[:, :k])
        w[:, k] = base_at_uv[:, k] + delta_f[:, None] * contrib
        w_sum[:, k] = s_u * w[:, k, 0] + s_v * w[:, k, 1]

    return w


def _aa_ra_delta_weights_at_uv(
    pre: FeaturePrecompute,
    edges: Int[Tensor, "num_edges 2"],
    delta: Tensor,
    signal: str,
) -> Float[Tensor, "num_edges 2"]:
    """Per-query endpoint weight difference ``δw = w^c - w_G`` at u, v.

    The AA/RA weight vector is itself canonical-graph-affected: ``w^c``
    differs from ``w_G`` only at the two endpoints u, v, and only when
    the canonical-graph degree differs from the on-G degree at those
    endpoints (PLUS non-edge: d^⊕ = d_G + 1; MINUS edge: d^⊖ = d_G - 1).
    This is the second source of Δ-correction beyond the operator-level
    rank-2 canonical correction.

    Returns ``(n_edges, 2)`` tensor with columns ``[δw_u, δw_v]``. For
    queries where the canonical graph equals G (δ = 0), both are 0
    (since w^c = w_G everywhere).
    """
    src = edges[:, 0]
    dst = edges[:, 1]
    d_u_g = pre.deg[src].to(torch.float32)
    d_v_g = pre.deg[dst].to(torch.float32)
    delta_f = delta.to(d_u_g.device, dtype=torch.float32)
    d_u_c = (d_u_g + delta_f).clamp_min(0.0)
    d_v_c = (d_v_g + delta_f).clamp_min(0.0)

    w_fn = _signal_weight_fn(signal)
    w_u_g = w_fn(d_u_g)
    w_v_g = w_fn(d_v_g)
    w_u_c = w_fn(d_u_c)
    w_v_c = w_fn(d_v_c)

    return torch.stack([w_u_c - w_u_g, w_v_c - w_v_g], dim=-1)


# =============================================================================
# Chebyshev (Option A) corrections for the A and D+A / D-A operator families.
# pe_theory.typ.
#
# Each Chebyshev kernel mirrors a monomial sibling. The math swap is:
#
#     monomial:  ((A_G^c)^k v_0)_{p_a}
#     Chebyshev: (T_k(2 (A_G^c) / λ - I) v_0)_{p_a}    (rescaled)
#
# The on-G T-poly tensors come from the ``compute_*_chebyshev_t_*``
# producers in `.propagation`, which run the three-term recurrence
# directly on the rescaled operator (iterates bounded in operator norm by
# 1 when σ(\tilde M) ⊆ [-1, 1], so fp32-stable at any K — no monomial-power
# overflow and no basis-change cancellation on |C[K, m]| ~ 2^(K-1)
# coefficients). The lambda_max enters only through the rescale constants
# — no change to the canonical-graph correction structure.
#
# Canonical-graph lifting. The on-G T-recurrence is followed by a
# Chebyshev-space rank-2 (resp. rank-1) canonical correction
# (`_rank2_chebyshev_correction` for A, `_rank1_chebyshev_correction`
# for D+A / D-A). The correction uses the U-polynomial of the second kind
# as the Green's function for the recurrence:
#
#     Δ_k(p_a) = Σ_{j=0}^{k-1} c_j Σ_{q ∈ {u, v}} U_{k-1-j}(\tilde M_G)_{p_a, q} · g_j(q)
#
# with c_0 = 1, c_{j ≥ 1} = 2, where g_j is the rescaled rank-2 (resp.
# rank-1) perturbation acting on the current canonical solution h^c_j.
# ``_chebyshev_u_endpoint_powers_from_t`` derives the U-endpoint values
# from the T-endpoint values via the identity U_k = U_{k-2} + 2 T_k, so a
# single T-propagation suffices — no extra SpMV cost.
#
# Output transform: signed-log1p (Chebyshev T_k oscillates in [-1, 1]; the
# log1p compression used by the monomial kernels for non-negative walk
# counts would NaN on negative values).
#
# P-family. The lazy-walk Chebyshev kernels still use the canonical-graph
# monomial P-endpoint values + fp64 basis change (see
# ``p_family.compute_walk_lazyp_w_w_cheb_from_p``). The P-canonical correction in Chebyshev
# space would require an implicit fixed point at each k step (because
# ∆_P involves P-action on the canonical state) and is significantly
# more complex; the monomial P-canonical computation is well-conditioned
# in fp32 since (P^c)^k entries are bounded in [0, 1].
# =============================================================================


def _chebyshev_u_endpoint_powers_from_t(
    t_endpoint_powers: Float[Tensor, "num_edges k_plus_1 2 2"],
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """Derive ``U_k(\\tilde M_G)_{p_a, p_b}`` from ``T_k`` endpoint entries.

    Identity (Chebyshev polynomials of first and second kind):
    ``U_0 = 1, U_1 = 2 x = 2 T_1, U_k = U_{k-2} + 2 T_k`` for ``k ≥ 2``.

    The accumulation has bounded coefficients ({0, 1, 2}) so no
    cancellation precision is consumed — the U-endpoint values inherit
    the precision of the T-propagation.

    The U-poly endpoint values are the Green's function of the
    Chebyshev three-term recurrence, used by
    `_rank2_chebyshev_correction` and
    `_rank1_chebyshev_correction` to lift on-G T-poly endpoint
    values to canonical-graph T-poly endpoint values without an
    additional SpMV propagation.
    """
    _B, K_plus_1, _, _ = t_endpoint_powers.shape
    U = torch.zeros_like(t_endpoint_powers)
    if K_plus_1 >= 1:
        # U_0 = I → diagonal endpoint entries are 1.
        U[:, 0, 0, 0] = 1.0
        U[:, 0, 1, 1] = 1.0
    if K_plus_1 >= 2:
        # U_1 = 2 T_1 (since U_1(x) = 2x = 2 T_1(x)).
        U[:, 1, :, :] = 2.0 * t_endpoint_powers[:, 1, :, :]
    for k in range(2, K_plus_1):
        U[:, k, :, :] = U[:, k - 2, :, :] + 2.0 * t_endpoint_powers[:, k, :, :]
    return U


def _rank2_chebyshev_correction(
    u_endpoint_powers: Float[Tensor, "num_edges k_plus_1 2 2"],
    base_at_uv: Float[Tensor, "num_edges k_plus_1 2"],
    delta: Tensor,
    lambda_max: float,
    lambda_min: float,
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """Apply the rank-2 Chebyshev-space canonical correction (operator A).

    Given the on-G T-poly values ``base_at_uv[i, k, a] = T_k(\\tilde A_G) v_0)_{p_a}``,
    the U-poly endpoint tensor ``u_endpoint_powers[i, k, a, b] = U_k(\\tilde A_G)_{p_a, p_b}``,
    and the signed canonical-graph indicator ``delta``, compute
    ``w[i, k, a] = T_k(\\tilde A^c_G) v_0)_{p_a}`` via the Chebyshev
    Duhamel recursion:

        w[i, k, a] = base_at_uv[i, k, a]
                    + Σ_{j = 0}^{k-1} c_j ·
                        [ u_endpoint_powers[i, k-1-j, a, 0] · g_j(0)
                        + u_endpoint_powers[i, k-1-j, a, 1] · g_j(1) ]

    where ``c_0 = 1, c_{j ≥ 1} = 2``, and the rank-2 forcing is
    ``g_j(0) = δ_i · t · w[i, j, 1]``, ``g_j(1) = δ_i · t · w[i, j, 0]``
    (cross-term: the rescaled perturbation ``\\tilde K_e = t (e_u e_v^T + e_v e_u^T)``
    swaps the endpoint axis).

    ``t = 2 / (λ_max − λ_min)`` matches the rescale factor used in
    `propagation.compute_a_chebyshev_t_endpoint_powers_on_g`.

    Causally sequential in ``k`` (``w[i, k]`` depends on ``w[i, j < k]``);
    the inner ``j``-sum at each ``k`` is one einsum over the j-axis.
    """
    _n_edges, k_plus_1, _ = base_at_uv.shape
    k_max = k_plus_1 - 1

    delta_f = delta.to(base_at_uv.device, dtype=base_at_uv.dtype)
    t, _ = _chebyshev_rescale(lambda_max, lambda_min)
    c_force = delta_f * t  # (B,) — scalar per edge

    w = base_at_uv.clone()
    if k_max == 0:
        return w

    # Everything read-only is hoisted (see _rank2_correction). dim 1 reverses
    # the j-axis so slice position j reads U_{k-1-j}; dim 3 reverses the
    # q-axis, which absorbs the w-side endpoint swap via q' = 1-q and so removes
    # the second per-k copy. c_coef is indexed by slice position, not by U
    # index, so one full-length vector sliced to [:k] serves every step.
    rev_u = u_endpoint_powers.flip(dims=[1, 3])
    c_coef = torch.full((k_max,), 2.0, device=w.device, dtype=w.dtype)
    c_coef[0] = 1.0

    # The forcing term is accumulated rather than rebuilt: row j of ``g`` is a
    # function of ``w[:, j]`` alone, which is final once step j has written it,
    # so recomputing the whole prefix each step is K-fold redundant work and a
    # fresh (B, k, 2) allocation per step. Same structure as the monomial
    # sibling's ``w_sum`` (`_rank1_correction`), and elementwise, so each
    # entry is the value the prefix form produced.
    g = torch.empty_like(w)
    g[:, 0, :] = c_force.view(-1, 1) * w[:, 0, :]
    for k in range(1, k_max + 1):
        # Δ[i, p_a] = Σ_{j, q} c_j · rev_u[i, j, p_a, q] · g[i, j, q]
        delta_k = torch.einsum(
            "j, ijaq, ijq -> ia", c_coef[:k], rev_u[:, k_max + 1 - k :], g[:, :k, :]
        )  # (B, 2)
        w[:, k, :] = base_at_uv[:, k, :] + delta_k
        g[:, k, :] = c_force.view(-1, 1) * w[:, k, :]

    return w


def _rank1_chebyshev_correction(
    u_endpoint_powers: Float[Tensor, "num_edges k_plus_1 2 2"],
    base_at_uv: Float[Tensor, "num_edges k_plus_1 2"],
    delta: Tensor,
    lambda_max: float,
    q_sign: tuple[float, float] = (1.0, 1.0),
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """Apply the rank-1 Chebyshev-space canonical correction.

    Rank-1 perturbation ``K = q q^T`` with ``q = s_u · e_u + s_v · e_v``
    for sign ``(s_u, s_v) = q_sign``:

    - ``q_sign = (1, 1)`` (default): operator ``D+A``, unsigned signal.
    - ``q_sign = (1, -1)``: operator ``L = D − A``, signed signal.

    Rescaled perturbation ``\\tilde K = t · q q^T`` with ``t = 2 / λ_max``
    (PSD rescale ``λ_min = 0``). For any vector ``x``,
    ``\\tilde K x = t · (q^T x) · q``.

    Chebyshev Duhamel:

        w[i, k, a] = base_at_uv[i, k, a]
                    + Σ_{j = 0}^{k-1} c_j ·
                        (Σ_b s_b · u_endpoint_powers[i, k-1-j, a, b]) · g_j

    where ``g_j = δ_i · t · (Σ_b s_b · w[i, j, b])`` and ``c_0 = 1,
    c_{j ≥ 1} = 2``. No outer ``s_a`` on the output endpoint axis — the
    q-sign enters only inside the two c-axis sums.
    """
    n_edges, k_plus_1, _ = base_at_uv.shape
    k_max = k_plus_1 - 1

    delta_f = delta.to(base_at_uv.device, dtype=base_at_uv.dtype)
    if lambda_max <= 0:
        raise ValueError(f"lambda_max must be positive; got {lambda_max}")
    t = 2.0 / lambda_max
    c_force = delta_f * t  # (B,)

    s_u, s_v = float(q_sign[0]), float(q_sign[1])
    s_vec = torch.tensor([s_u, s_v], dtype=base_at_uv.dtype, device=base_at_uv.device)

    w = base_at_uv.clone()
    if k_max == 0:
        return w

    # The signed q-contraction and the j-reversal both act only on the
    # read-only endpoint tensor, so both leave the loop. c_coef is indexed
    # by slice position, so one full-length vector sliced to [:k] serves
    # every step.
    rev_u_row_sum = (u_endpoint_powers * s_vec.view(1, 1, 1, 2)).sum(dim=-1).flip(dims=[1])
    c_coef = torch.full((k_max,), 2.0, device=w.device, dtype=w.dtype)
    c_coef[0] = 1.0

    # g_j (one scalar per edge per j): c_force · (s_u · w[j, 0] + s_v · w[j, 1]).
    # Accumulated as w is filled rather than rebuilt over the whole prefix each
    # step -- row j is a function of ``w[:, j]`` alone and is final once step j
    # has written it. This is the monomial sibling's ``w_sum`` structure
    # (`_rank1_correction`); each row is the same contraction of the same
    # two values, so the entries match the prefix form.
    g_scalar = torch.empty((n_edges, k_plus_1), dtype=base_at_uv.dtype, device=base_at_uv.device)
    g_scalar[:, 0] = c_force * (s_u * w[:, 0, 0] + s_v * w[:, 0, 1])
    for k in range(1, k_max + 1):
        # Δ[i, p_a] = Σ_j c_j · rev_u_row_sum[i, j, p_a] · g_scalar[i, j]
        delta_k = torch.einsum(
            "j, ija, ij -> ia", c_coef[:k], rev_u_row_sum[:, k_max + 1 - k :], g_scalar[:, :k]
        )  # (B, 2)
        w[:, k, :] = base_at_uv[:, k, :] + delta_k
        g_scalar[:, k] = c_force * (s_u * w[:, k, 0] + s_v * w[:, k, 1])

    return w
