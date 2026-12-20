"""Factored canonical-graph kernels: the feature readouts themselves.

The consumer layer. Each public ``compute_walk_*_factored`` binds a shared
propagation cache (`.propagation`) to a per-query correction
(`.corrections`) and reduces the result to one feature block.

``_factored_setup`` is where the two meet: it resolves the operator family and
basis, trims the shared caches to this call depth, and returns a context whose
``correct`` closure carries the right rank-1/rank-2 correction for the family.
Each consumer then runs the same three further stages: a base builder for the
on-G readings ``(p_k(M_G) v_0)_{p_a}`` (endpoint-tensor slices for signals
``v_0 ∈ {e_w, e_v, e_u ± e_v}``; global power-vector lookups via
`_base_from_vec` for ``v_0 ∈ {𝟙, 𝐝, w_G}``; the split signals
`_base_dcanonical` for ``v_0 = d^c`` and `_base_aa_ra` for
``v_0 = w^c``), then ``ctx.correct(base)``, then a readout reduction —
endpoint slice / endpoint sum / signed or absolute difference, compressed with
log1p (monomial: non-negative walk counts) or signed-log1p (Chebyshev:
T_k ∈ [-1, 1]).

V-class kernels return the both-endpoint ``(B, K_out, 2)`` array (readout at u
in ``[..., 0]``, at v in ``[..., 1]``); callers slice the endpoint they want,
so one correction serves both endpoints. The two self-walk diagonal readouts
are the exception where the signal itself is endpoint-dependent (``v_0 = e_w``),
so the both-endpoint result runs one rank-1 correction per signal.

Readout-type vocabulary used in this module:

- *matrix-entry readout* — both readout vectors live in the endpoint
  scope. Result is a sum of ≤4 entries of ``p(M)`` at the endpoint
  (diagonal entry, off-diagonal pair entry, endpoint-set quadratic
  form). Examples here: `compute_walk_adj_v_u_factored`,
  `compute_walk_q_w_w_factored`,
  `compute_walk_q_esum_esum_factored`.
- *filtered-signal evaluation* — left vector is endpoint-supported,
  right (signal) vector is global. Result is the filtered signal
  ``p(M) ψ`` evaluated at the endpoint. Examples:
  `compute_walk_adj_ones_w_factored`,
  `compute_walk_q_ones_w_factored`,
  `compute_walk_adj_weighted_w_factored`.
- *boundary class* (Proposition 5) — features outside the bilinear-
  form class (nonlinear post-aggregation, branching tensor contraction,
  pointwise nonlinearity of filtered signals). Example here:
  `compute_walk_adj_ones_ediff_factored`.

The depth axis carries three distinct annotation names (``k_plus_1``,
``kcache_plus_1``, ``signal_plus_1``) because at a kernel's boundary they are
not the same number; they are the depth asked for, the shared
cache's, and the shared signal stack's. A kernel taking both an endpoint cache and a signal stack must not bind
them to one axis name.
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal, assert_never, final

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.features.basis import (
    _basis_log1p,
    _resolve_lambda_range,
)
from vephormer.link_prediction.features.canonical import (
    Canonical,
    _canonical_delta,
)
from vephormer.link_prediction.features.corrections import (
    _aa_ra_delta_weights_at_uv,
    _chebyshev_u_endpoint_powers_from_t,
    _rank1_chebyshev_correction,
    _rank1_correction,
    _rank2_chebyshev_correction,
    _rank2_correction,
)
from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _signal_weight_fn,
)
from vephormer.link_prediction.features.propagation import (
    compute_a_chebyshev_t_endpoint_powers_on_g,
    compute_a_chebyshev_t_power_ones_on_g,
    compute_a_chebyshev_t_power_weighted_on_g,
    compute_a_endpoint_powers_on_g,
    compute_a_power_ones_on_g,
    compute_a_power_weighted_on_g,
    compute_lap_chebyshev_t_endpoint_powers_on_g,
    compute_lap_endpoint_powers_on_g,
    compute_q_chebyshev_t_endpoint_powers_on_g,
    compute_q_chebyshev_t_power_deg_on_g,
    compute_q_chebyshev_t_power_ones_on_g,
    compute_q_endpoint_powers_on_g,
    compute_q_power_deg_on_g,
    compute_q_power_ones_on_g,
)
from vephormer.link_prediction.features.spec import BasisName


@final
@dataclass(frozen=True)
class _Family:
    """One operator family of the factored consumer table.

    ``producer`` / ``cheb_producer`` build the shared on-G endpoint
    tensor (monomial powers / Chebyshev T-polys; uniform call signatures
    ``(edges, pre, k_max, chunk_size)`` / ``(…, lam_max, lam_min, chunk_size)``).
    ``rank`` selects the canonical correction: 2 for the rank-2 edit
    ``δ(e_u e_v^T + e_v e_u^T)`` on A; 1 for the D+A / D-A edit
    ``δ q q^T`` with signal sign ``q_sign`` (unsigned ``q = e_u + e_v``
    on D+A; signed ``q = e_u − e_v`` on L = D − A).
    ``lam_operator`` keys the λ_max power-iteration estimate for the
    Chebyshev rescale (`_resolve_lambda_range`).
    """

    lam_operator: str
    producer: Callable[..., Tensor]
    cheb_producer: Callable[..., Tensor]
    rank: Literal[1, 2]
    q_sign: tuple[float, float]


_FAMILIES: dict[str, _Family] = {
    "A": _Family(
        lam_operator="A",
        producer=lambda edges, pre, k, cs: compute_a_endpoint_powers_on_g(
            edges, pre, k, chunk_size=cs
        ),
        cheb_producer=lambda edges, pre, k, lmax, lmin, cs: (
            compute_a_chebyshev_t_endpoint_powers_on_g(edges, pre, k, lmax, lmin, chunk_size=cs)
        ),
        rank=2,
        q_sign=(1.0, 1.0),
    ),
    "D+A": _Family(
        lam_operator="D+A",
        producer=lambda edges, pre, k, cs: compute_q_endpoint_powers_on_g(
            edges, pre, k, chunk_size=cs
        ),
        cheb_producer=lambda edges, pre, k, lmax, lmin, cs: (
            compute_q_chebyshev_t_endpoint_powers_on_g(edges, pre, k, lmax, chunk_size=cs)
        ),
        rank=1,
        q_sign=(1.0, 1.0),
    ),
    "D-A": _Family(
        lam_operator="D-A",
        producer=lambda edges, pre, k, cs: compute_lap_endpoint_powers_on_g(
            edges, pre, k, chunk_size=cs
        ),
        cheb_producer=lambda edges, pre, k, lmax, lmin, cs: (
            compute_lap_chebyshev_t_endpoint_powers_on_g(edges, pre, k, lmax, chunk_size=cs)
        ),
        rank=1,
        q_sign=(1.0, -1.0),
    ),
}


def _family(operator: str) -> _Family:
    """Look up an operator's factored family, naming the implemented set when
    it is not one.

    A raising lookup rather than a bare subscript, for the reason
    ``precompute._spectral_operator`` and ``_signal_weight_fn`` are: this table
    is an open set that a new operator extends by one row, and the caller that
    misses it should be told what exists rather than handed a ``KeyError`` on a
    private dict.
    """
    fam = _FAMILIES.get(operator)
    if fam is None:
        raise ValueError(
            f"no factored family for operator {operator!r}; implemented: {sorted(_FAMILIES)}."
        )
    return fam


@final
@dataclass
class _FactoredCtx:
    """Resolved shared state for one factored consumer call.

    ``M`` is trimmed to this call's depth; ``lam_max``/``lam_min`` are
    None for the monomial basis.
    """

    delta: Tensor
    M: Tensor
    correct: Callable[[Tensor], Tensor]
    lam_max: float | None = None
    lam_min: float | None = None


# U-tensor memo for shared endpoint caches, keyed by ``id()`` of the cache
# tensor. The U derivation allocates a tensor the same size as the endpoint
# cache (multi-GB at OGB scale) and every Chebyshev consumer needs it —
# without the memo it would be re-derived once per kernel call per assembly
# pass. A ``weakref.finalize`` on the cache tensor evicts its entry at
# collection, tying each U's lifetime to its source cache and keeping the
# id key from surviving into a future object that reuses the address.
# (Not a ``WeakKeyDictionary``: its weakref keys compare referents with
# ``==``, which is elementwise on tensors and raises on lookup.)
_U_FROM_SHARED_T: dict[int, Tensor] = {}


def _u_for_shared_cache(endpoint_M: Tensor) -> Tensor:
    """Full-depth ``U_k`` tensor for a shared T-endpoint cache, derived once."""
    key = id(endpoint_M)
    u = _U_FROM_SHARED_T.get(key)
    if u is None:
        u = _chebyshev_u_endpoint_powers_from_t(endpoint_M)
        _U_FROM_SHARED_T[key] = u
        weakref.finalize(endpoint_M, _U_FROM_SHARED_T.pop, key, None)
    return u


def _factored_setup(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    *,
    operator: str,
    basis: BasisName,
    k_max: int,
    chunk_size: int,
    canonical: Canonical,
    endpoint_M: Tensor | None,
    lambda_max: float | None = None,
    lambda_min: float | None = None,
) -> _FactoredCtx:
    """Stage 1 of the factored consumer pipeline (see the module docstring).

    ``endpoint_M`` is an optional pre-built shared cache — the shared
    cache is sized by the deepest same-family consumer, so it is
    trimmed here to this kernel's depth. Trimming is exact: the
    corrections only consume prefix slices of the endpoint tensor, and
    the U-poly derivation (``U_k = U_{k-2} + 2 T_k``) is prefix-stable
    (which also lets the U tensor be memoized at full depth per shared
    cache and prefix-sliced here).
    """
    delta = _canonical_delta(pre, edges, canonical)
    fam = _family(operator)
    if endpoint_M is not None and endpoint_M.size(1) < k_max + 1:
        # Slicing a too-shallow cache would silently return a NARROWER
        # feature block for the M-readout kernels (no shape error
        # downstream), corrupting the assembled layout. Fail loud.
        raise ValueError(
            f"shared endpoint cache too shallow for k_max={k_max}: cache depth "
            f"{endpoint_M.size(1)} < {k_max + 1}. Size shared caches by the "
            f"deepest same-family consumer (see tokenize._SharedCaches)."
        )
    if basis == "chebyshev":
        if endpoint_M is not None and (lambda_max is not None or lambda_min is not None):
            # A shared cache is propagated under the default resolved window
            # (tokenize._SharedCaches) and does not record it, so a correction
            # rescaled to a different window would silently mismatch the
            # cached T_k — a wrong feature, not a shape error.
            raise ValueError(
                "an explicit lambda_max/lambda_min cannot be combined with a "
                "pre-built shared endpoint cache. Pass endpoint_M=None to "
                "propagate under the explicit window, or drop the explicit "
                "window to use the cache's default resolved one."
            )
        lam_max, lam_min = _resolve_lambda_range(
            pre, fam.lam_operator, lambda_max=lambda_max, lambda_min=lambda_min
        )
        if endpoint_M is None:
            M = fam.cheb_producer(edges, pre, k_max, lam_max, lam_min, chunk_size)
            M_U = _chebyshev_u_endpoint_powers_from_t(M)
        else:
            M = endpoint_M[:, : k_max + 1]
            M_U = _u_for_shared_cache(endpoint_M)[:, : k_max + 1]
        match fam.rank:
            case 2:
                correct = partial(
                    _rank2_chebyshev_correction,
                    M_U,
                    delta=delta,
                    lambda_max=lam_max,
                    lambda_min=lam_min,
                )
            case 1:
                correct = partial(
                    _rank1_chebyshev_correction,
                    M_U,
                    delta=delta,
                    lambda_max=lam_max,
                    q_sign=fam.q_sign,
                )
            case unreachable:
                assert_never(unreachable)
        return _FactoredCtx(delta=delta, M=M, correct=correct, lam_max=lam_max, lam_min=lam_min)
    M = (
        fam.producer(edges, pre, k_max, chunk_size)
        if endpoint_M is None
        else endpoint_M[:, : k_max + 1]
    )
    match fam.rank:
        case 2:
            correct = partial(_rank2_correction, M, delta=delta)
        case 1:
            correct = partial(_rank1_correction, M, delta=delta, q_sign=fam.q_sign)
        case unreachable:
            assert_never(unreachable)
    return _FactoredCtx(delta=delta, M=M, correct=correct)


def _base_from_vec(
    edges: Int[Tensor, "num_edges 2"],
    vec: Float[Tensor, "k_plus_1 n"],
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """On-G base readings from a global filtered-signal stack:
    ``base[i, k, a] = vec[k, p_a]`` with ``p_0 = u``, ``p_1 = v``
    (globally precomputable signal ``v_0``: 𝟙, 𝐝_G, or an AA/RA weight
    vector; ``vec`` row k = ``p_k(M_G) v_0``). ``vec`` arrives trimmed to
    this call's depth -- `_resolve_signal_vec` is what trims it."""
    u_idx = edges[:, 0].to(torch.long)
    v_idx = edges[:, 1].to(torch.long)
    return torch.stack([vec[:, u_idx].t(), vec[:, v_idx].t()], dim=-1)


def _base_dcanonical(
    ctx: _FactoredCtx,
    edges: Int[Tensor, "num_edges 2"],
    vec: Float[Tensor, "k_plus_1 n"],
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """On-G base readings for the canonical-degree signal
    ``v_0 = d^c = d_G + δ · (e_u + e_v)``, which splits as a global
    part (d_G) plus a per-query rank-1 correction at u, v:

        (p_k(B_G) d^c)_w = (p_k(B_G) d_G)_w
            + δ · [p_k(B_G)_{w, u} + p_k(B_G)_{w, v}]

    — a global n-vector lookup (``vec``, from the ``*_power_deg``
    caches) plus a per-query sum of endpoint-tensor entries. Used by
    (u+v)^T (D+A)^k d and w^T (D+A)^k d (both bases).

    Depth comes from ``vec``, which both callers pass already trimmed, rather
    than from a separate count argument: two spellings of one number are two
    chances to disagree, and this one would disagree as a feature block of the
    wrong width. ``ctx.M`` is trimmed to the same depth by ``_factored_setup``.
    """
    depth = vec.size(0)
    base = _base_from_vec(edges, vec)
    corr = ctx.M[:, :depth, :, 0] + ctx.M[:, :depth, :, 1]
    delta_dev = ctx.delta.to(ctx.M.device, dtype=torch.float32)
    return base + delta_dev[:, None, None] * corr


def _resolve_signal_vec(
    passed: Float[Tensor, "signal_plus_1 n"] | None,
    basis: BasisName,
    build_cheb: Callable[[], Tensor],
    build_mono: Callable[[], Tensor],
    depth: int,
) -> Float[Tensor, "k_plus_1 n"]:
    """Resolve the global signal-vector stack for a factored consumer:
    the caller-passed cache when given, else the basis-matching producer
    (``build_cheb`` for Chebyshev, ``build_mono`` for monomial).

    ``depth`` is a count, ``k_max + 1``, and trimming to it is what turns a
    ``signal_plus_1`` stack into the ``k_plus_1`` one the base builders read —
    a shared cache may be sized by a deeper same-family consumer, and an
    untrimmed stack would silently WIDEN the feature block downstream (no
    shape error). A too-shallow stack would corrupt the layout the same way,
    so fail loud instead of padding.

    Caching scope, deliberate and measured: the monomial
    builders persist on ``pre`` via ``_extendable_power_cache``, while the
    Chebyshev builders are cached only per assembly pass (tokenize's
    ``_SharedCaches``). A ``pre``-side Chebyshev cache would need the
    λ-range in its key for ~0.2 s per assembly pass at ogbl-ppa scale
    (K = 10, 29M nnz) × the ~2–5 passes per run — not worth the state.
    """
    if passed is not None:
        vec = passed
    else:
        match basis:
            case BasisName.MONOMIAL:
                vec = build_mono()
            case BasisName.CHEBYSHEV:
                vec = build_cheb()
            case unreachable:
                assert_never(unreachable)
    if vec.size(0) < depth:
        raise ValueError(
            f"signal-vector stack too shallow: {vec.size(0)} rows < required {depth}. "
            "Size shared power-vector caches by the deepest same-family consumer "
            "(see tokenize._SharedCaches)."
        )
    return vec[:depth]


def _base_aa_ra(
    ctx: _FactoredCtx,
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    vec: Float[Tensor, "k_plus_1 n"],
    signal: str,
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """On-G base readings for the per-query weighted signal
    ``v_0 = w^c = w_G + δw_u e_u + δw_v e_v`` (the AA/RA weight vector
    on the canonical graph; ``δw = w^c − w_G`` at each endpoint from
    `_aa_ra_delta_weights_at_uv`):

        (p_k w^c)_w = (p_k w_G)_w + δw_u · M[k, a_w, 0] + δw_v · M[k, a_w, 1]

    The first term is a cached n-vector lookup at w; the correction is
    a sum of two scalars × endpoint-tensor entries. Together with the
    operator-level correction applied afterwards by ``ctx.correct``,
    both sources of Δ (operator edit and weight-vector difference) fold
    cleanly into the base + correction structure.
    """
    # delta_w is computed on the edges/deg device (CPU in the training
    # pipeline) while M lives on the compute device; harmonize like the
    # corrections do for delta.
    delta_w = _aa_ra_delta_weights_at_uv(pre, edges, ctx.delta, signal).to(ctx.M.device)
    dwu = delta_w[:, 0, None, None]
    dwv = delta_w[:, 1, None, None]
    return (_base_from_vec(edges, vec) + dwu * ctx.M[..., 0]) + dwv * ctx.M[..., 1]


def compute_walk_adj_v_u_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    a_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    lambda_min: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout (off-diagonal pair entry of A^c_G^k).* u^T A^k v.

    Bilinear form φ = e_u, M = A, ψ = e_v (``pe_theory.typ``
    §sec-bilinear). Returns ``log1p((A^c_G^k)_{u, v})`` for
    k in [1, k_max]. Signal ``v_0 = e_v``, so the base readings are
    endpoint-tensor slices ``(A^k e_v)_{p_a} = M[:, k, a, 1]``. Symmetric in
    (u, v) because A is; closes the L >= 3 Katz linear-span gap.

    Chebyshev basis (``basis="chebyshev"``): returns
    ``signed_log1p((T_k(Ã^c))_{u, v})`` for k in [1, k_max] via the direct
    three-term-recurrence path: on-G T-poly endpoint
    propagation, U-poly derivation, Chebyshev-space rank-2 canonical
    correction — bounded intermediates and fp32 stability at any K.
    ``lambda_max``/``lambda_min`` set the rescale window (resolved via
    `_resolve_lambda_range` when None); ignored for monomial.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=a_endpoint_M,
        lambda_max=lambda_max,
        lambda_min=lambda_min,
    )
    corrected = ctx.correct(ctx.M[:, :, :, 1])
    return _basis_log1p(basis)(corrected[:, 1:, 0])


def compute_walk_adj_w_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    a_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    lambda_min: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Matrix-entry readout -- diagonal entry of A^c_G^k at the V-token.* w^T A^k w.

    Bilinear form φ = ψ = e_w, M = A. Returns ``log1p((A^c_G^k)_{w, w})``
    for k in [1, k_max], both endpoints stacked: the closed walks of length
    k at w, the count twin of the return probability ``w^T P^k w``. Zero at
    k = 1, ``d^c(w)`` at k = 2 and twice the triangles at w at k = 3, so a
    window starts at 2. The signal is endpoint-dependent (``v_0 = e_w``, the
    w-column of the endpoint tensor), so one rank-2 correction runs per
    signal and the corrected diagonal is read at w.

    Chebyshev basis (``basis="chebyshev"``): the diagonal of ``T_k(Ã^c)``
    at the V-token through the three-term recurrence, signed-log1p readout;
    A is indefinite, so the rescale takes ``lambda_max`` and ``lambda_min``.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=a_endpoint_M,
        lambda_max=lambda_max,
        lambda_min=lambda_min,
    )
    out = torch.stack([ctx.correct(ctx.M[:, :, :, t])[:, 1:, t] for t in (0, 1)], dim=-1)
    return _basis_log1p(basis)(out)


def compute_a_endpoint_entries_corrected(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    *,
    k_max: int,
    chunk_size: int,
    a_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None,
    canonical: Canonical,
) -> Float[Tensor, "num_edges k_plus_1 2 2"]:
    """``E[i, k, a, b] = ((A^c)^k)_{p_a, p_b}`` for ``k`` in ``[0, k_max]``: the
    query's endpoint block of every power of the canonical adjacency, the
    ``A`` twin of the raw ``P^m`` tensor the P family reads
    (`corrections._endpoint_power_entries`).

    The monomial terms a recombined ``A`` cell contracts
    (`spec.term_coefficients`): ``w^T A^k w`` is the diagonal and ``u^T A^k v``
    the off-diagonal, each corrected before the contraction, so a weighted
    sum of the terms is the sum on the canonical graph.
    """
    ctx = _factored_setup(
        edges,
        pre,
        operator="A",
        basis=BasisName.MONOMIAL,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=a_endpoint_M,
    )
    return torch.stack([ctx.correct(ctx.M[:, :, :, b]) for b in (0, 1)], dim=-1)


def compute_a_ones_corrected(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    *,
    k_max: int,
    chunk_size: int,
    a_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None,
    a_power_ones: Float[Tensor, "signal_plus_1 n"] | None,
    basis: BasisName,
    lambda_max: float | None,
    lambda_min: float | None,
    canonical: Canonical,
) -> Float[Tensor, "num_edges k_plus_1 2"]:
    """Corrected walk tensor ``p_k(A^c_G) · 𝟙`` read at both endpoints.

    This is the kernel of the ``w^T A^k 1`` family. The four readouts below
    are reductions of its output over the ``(k, endpoint)`` axes and take that
    output directly, so one propagation and one correction serve all four --
    an assembly pass computes this once
    (``tokenize._SharedCaches.a_ones_corrected``) and reduces it four ways.

    Returned with the ``k = 0`` row still attached; every readout slices
    ``[:, 1:]``.
    """
    ctx = _factored_setup(
        edges,
        pre,
        operator="A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=a_endpoint_M,
        lambda_max=lambda_max,
        lambda_min=lambda_min,
    )
    a1 = _resolve_signal_vec(
        a_power_ones,
        basis,
        lambda: compute_a_chebyshev_t_power_ones_on_g(pre, k_max, ctx.lam_max, ctx.lam_min),
        lambda: compute_a_power_ones_on_g(pre, k_max),
        depth=k_max + 1,
    )
    return ctx.correct(_base_from_vec(edges, a1))


# The four ``w^T A^k 1`` readouts. Each is a reduction of
# `compute_a_ones_corrected`'s output over the ``(k, endpoint)`` axes,
# and takes that tensor rather than the arguments that build it: they differ
# in nothing else, so threading eleven setup parameters through each would
# state the same call four times to reach four one-line differences.


def compute_walk_adj_ones_w_factored(
    corrected: Float[Tensor, "num_edges k_plus_1 2"],
    basis: BasisName = BasisName.MONOMIAL,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Filtered-signal evaluation at the V-token (row-sum, ψ = 𝟙).* w^T A^k 1.

    Bilinear form φ = e_w, M = A, ψ = 𝟙. Returns
    ``log1p((A^c_G^k · 1)_w)`` for k in [1, k_max], both endpoints stacked
    (w = u in ``[..., 0]``, w = v in ``[..., 1]``). Chebyshev basis reads
    ``signed_log1p((T_k(Ã^c) · 𝟙)_w)`` off the same tensor.
    """
    return _basis_log1p(basis)(corrected[:, 1:, :])


def compute_walk_adj_ones_esum_factored(
    corrected: Float[Tensor, "num_edges k_plus_1 2"],
    basis: BasisName = BasisName.MONOMIAL,
) -> Float[Tensor, "num_edges k_max"]:
    """*Filtered-signal evaluation at the E-token (endpoint-sum, ψ = 𝟙).* (u+v)^T A^k 1.

    Bilinear form φ = e_u + e_v, M = A, ψ = 𝟙 (swap-symmetric pool of two
    row-sum filtered-signal evaluations): the same corrected readings as
    the V-token kernel, summed before the compression.
    """
    return _basis_log1p(basis)(corrected[:, 1:, 0] + corrected[:, 1:, 1])


def compute_walk_adj_ones_ediff_factored(
    corrected: Float[Tensor, "num_edges k_plus_1 2"],
    basis: BasisName = BasisName.MONOMIAL,
) -> Float[Tensor, "num_edges k_max"]:
    """*Boundary class, Prop 5(1) — nonlinear post-aggregation.* (u-v)^T A^k 1.

    Returns ``log1p(|(A^c_G^k · 1)_u - (A^c_G^k · 1)_v|)`` for
    k in [1, k_max]. Companion of `compute_walk_adj_ones_esum_factored`:
    the two span the swap-invariant subspace of (a_k(u), a_k(v)) via
    {sum, abs-diff}. Both are swap-invariant through the abs, and by the
    design principle that swap-invariant content lives at the E-token, both
    attach there; the order-asymmetric per-endpoint form is
    `compute_walk_adj_ones_w_factored` on the V-tokens. At k = 1 this is
    ``log1p(|d^c(u) - d^c(v)|)`` -- the abs-diff-of-degrees column of
    ``Deg_e``, lifted into the walks family.

    ``basis`` is accepted and unused: the abs makes the argument
    non-negative in either basis, so the compression is plain ``log1p``
    both ways. Subtracting in linear walk-count space shaves a few ULPs
    against the fused path, but the float32 cancellation when
    ``a_u ≈ a_v`` at large magnitude is inherent to the readout; a float64
    precompute is the clean OGB-scale fix.
    """
    return torch.log1p(torch.abs(corrected[:, 1:, 0] - corrected[:, 1:, 1]))


def compute_walk_adj_weighted_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    signal: str,
    k_max: int = 5,
    k_min: int = 1,
    chunk_size: int = 10_000,
    a_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    a_power_w: Float[Tensor, "signal_plus_1 n"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    lambda_min: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out 2"]:
    """*Filtered-signal evaluation at w (weighted, ψ = 𝟙/log𝐝 or ψ = 𝟙/𝐝).* ``w^T A^k 1/log(d)`` / ``w^T A^k 1/d``.

    Bilinear form φ = e_w, M = A, ψ ∈ {𝟙/log𝐝 (AA), 𝟙/𝐝 (RA)} on the
    canonical graph (``w^c(y) = 1/log(d^c(y))`` or ``1/d^c(y)``);
    ``signal`` is the spec's signal formula, ``"1/log(d)"`` or ``"1/d"``.
    Returns ``log1p((A^c_G^k · w^c)_w)``, both endpoints stacked. By
    default k in [1, k_max] (k_out = k_max); with ``k_min=0`` the
    k = 0 entry is prepended (k_out = k_max + 1), where
    ``(A^0 weight^c)_w = weight^c(w)`` — the principled "AA/RA family at depth 0"
    form that subsumes the degree block's reciprocal column.

    Two sources of Δ-correction handled (see `_base_aa_ra`):
    (i) the per-query operator edit, (ii) the per-query weight-vector
    difference at u, v. Both fold into the base + correction structure.

    Chebyshev basis (``basis="chebyshev"``): direct three-term-
    recurrence path with the Chebyshev T-power-weighted
    stack ``T_k(Ã_G) · w_G`` as the on-G base (from
    `compute_a_chebyshev_t_power_weighted_on_g`, cacheable per
    ``(signal, k)`` like the monomial stack; pass ``a_power_w`` to
    skip rebuilding the K full-graph SpMVs per call). Readout is
    signed-log1p.
    """
    _signal_weight_fn(signal)  # reject an unregistered signal here, not at the readout
    n_edges = edges.size(0)
    k_out = k_max - k_min + 1
    if n_edges == 0 or k_out == 0:
        return torch.zeros((n_edges, k_out, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=a_endpoint_M,
        lambda_max=lambda_max,
        lambda_min=lambda_min,
    )
    a_w = _resolve_signal_vec(
        a_power_w,
        basis,
        lambda: compute_a_chebyshev_t_power_weighted_on_g(
            pre, k_max, signal, ctx.lam_max, ctx.lam_min
        ),
        lambda: compute_a_power_weighted_on_g(pre, k_max, signal),
        depth=k_max + 1,
    )
    corrected = ctx.correct(_base_aa_ra(ctx, edges, pre, a_w, signal))
    start = k_min
    return _basis_log1p(basis)(corrected[:, start:, :])


def compute_walk_q_w_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    q_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Matrix-entry readout — diagonal entry of (D+A)^k at the V-token.* w^T (D+A)^k w.

    Bilinear form φ = ψ = e_w, M = D+A (``pe_theory.typ``).
    Returns ``log1p((A_L^{2k})_{w, w}) = log1p(((A^c+D^c)^k)_{w, w})``
    for k in [1, k_max], both endpoints stacked. The signal is
    endpoint-dependent (``v_0 = e_w``, base = the w-column of the
    endpoint tensor, ``M_Q[:, :, :, w]``), so one rank-1 correction
    runs per signal; the corrected diagonal is read at w.

    Closed-form derivation, from ``B B^T = D_G + A_G`` on the V-side basis
    (compare the e-side identity ``B^T B = L(G) + 2I``)::

        (A_L^{2k})_{w, w} = ((B B^T)^k)_{w, w} = ((A^c + D^c)^k)_{w, w}

    The trivial length-0 reading (= 1) is skipped, so dim 0 is
    ``log1p(d^c(w))`` -- redundant with the degree block's ``d^c(w)``
    column, kept so the model gets degree both as a heuristic shortcut and
    as the leading term of the closed-walk stack.

    Chebyshev basis (``basis="chebyshev"``): diagonal of
    ``T_k(rescaled (D+A)^c)`` at the V-token via the direct three-term-
    recurrence path, signed-log1p readout. The D+A operator
    is PSD, so the rescale takes ``lambda_max`` only (``λ_min = 0``).
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D+A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=q_endpoint_M,
        lambda_max=lambda_max,
    )
    out = torch.stack([ctx.correct(ctx.M[:, :, :, t])[:, 1:, t] for t in (0, 1)], dim=-1)
    return _basis_log1p(basis)(out)


def compute_walk_q_esum_esum_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    q_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — quadratic form on endpoint indicator e_u+e_v.* (u+v)^T (D+A)^k u+v.

    Bilinear form φ = ψ = e_u + e_v, M = D+A. Returns
    ``log1p((A_L^{2(k+1)})_{e_{uv}, e_{uv}})
    = log1p((e_u + e_v)^T (D+A)^c^k (e_u + e_v))`` for k in [1, k_max].
    Signal ``v_0 = e_u + e_v``: base is the endpoint-tensor row sum
    ``M_Q[k, a, 0] + M_Q[k, a, 1]``; readout sums the corrected
    readings at u and v.

    The trivial length-2 case (k=0 in the Levi formula) gives
    ``(e_u + e_v)^T (e_u + e_v) = 2`` constant and is skipped — dim 0
    corresponds to the k=1 reading (Levi-length 4). The quadratic form
    expands as ``(p(M))_{uu} + 2 (p(M))_{uv} + (p(M))_{vv}``.

    Closed-form derivation. The bipartite Levi adjacency is
    ``A_L = [[0, B], [B^T, 0]]`` with ``B`` the V-E incidence matrix, so
    from ``B^T B - 2I = L(G)``::

        (A_L^{2k})_{e_uv, e_uv} = ((B^T B)^k)_{e_uv, e_uv}
                                = (e_u + e_v)^T (A^c + D^c)^{k-1} (e_u + e_v)

    The canonical correction is rank-1 here rather than rank-2 as on A: the
    single term ``δ (e_u + e_v)(e_u + e_v)^T`` covers both the off-diagonal
    A-correction and the diagonal D-correction at d^c(u), d^c(v).

    Chebyshev basis (``basis="chebyshev"``): quadratic form
    ``(e_u + e_v)^T T_k(rescaled (D+A)^c) (e_u + e_v)`` via the direct
    three-term-recurrence path, signed-log1p readout. PSD
    operator — rescale takes ``lambda_max`` only.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D+A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=q_endpoint_M,
        lambda_max=lambda_max,
    )
    corrected = ctx.correct(ctx.M[:, :, :, 0] + ctx.M[:, :, :, 1])
    return _basis_log1p(basis)(corrected[:, 1:, 0] + corrected[:, 1:, 1])


def compute_walk_lap_w_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    lap_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Matrix-entry readout — diagonal entry of L^k at the V-token.* w^T (D-A)^k w.

    Bilinear form φ = ψ = e_w, operator ``L = D − A`` (combinatorial
    Laplacian = V-V block of squared signed-Levi adjacency;
    ``pe_theory.typ``). Rank-1 correction with
    signed signal ``q = e_u − e_v``. Returns ``log1p((L^c_G^k)_{w, w})``
    for k in [1, k_max], both endpoints stacked (endpoint-dependent signal; one
    correction per signal, like w^T (D+A)^k w). Diagonal entries of L^k
    on a PSD operator are non-negative; the clamp guards fp32 round-off.

    Chebyshev basis (``basis="chebyshev"``): diagonal of
    ``T_k(rescaled L^c)`` at the V-token via the three-term-recurrence
    path on the signed-Levi-Gram operator (PSD rescale
    ``\\tilde L = 2 L / λ_max − I``; ``lambda_max`` only), signed-log1p
    readout.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D-A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=lap_endpoint_M,
        lambda_max=lambda_max,
    )
    out = torch.stack([ctx.correct(ctx.M[:, :, :, t])[:, 1:, t] for t in (0, 1)], dim=-1)
    return _basis_log1p(basis)(out)


def compute_walk_lap_ediff_ediff_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    lap_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — signed quadratic form on (e_u − e_v).* (u-v)^T (D-A)^k u-v.

    Bilinear form φ = ψ = e_u − e_v, operator ``L = D − A``
    (``pe_theory.typ``).
    Returns ``log1p((e_u − e_v)^T (L^c_G)^k (e_u − e_v))`` for
    k in [1, k_max]. Signed-Levi analogue of (u+v)^T (D+A)^k u+v —
    swap-symmetric in ``(u, v) ↔ (v, u)`` (sign-square cancels) but
    distinct from the unsigned quadratic form because the cross-term
    ``(L^k)_{uv}`` enters with a flipped sign. Signal ``v_0 = e_u − e_v``:
    base is the signed endpoint-tensor row difference; readout is the
    signed difference of the corrected readings at u and v —
    non-negative because ``L^c_G`` is PSD.

    The trivial length-2 reading (``(e_u − e_v)^T (e_u − e_v) = 2``)
    is constant and skipped — dim 0 corresponds to the k=1 reading
    ``d^c(u) + d^c(v) − 2(L^c_G)_{uv} = d^c(u) + d^c(v) + 2 A^c_{uv}``
    (using ``L_{uv} = −A_{uv}`` for u ≠ v).

    Chebyshev basis (``basis="chebyshev"``): three-term-recurrence path
    on ``L = D − A``. The signed E-signal ``q = e_u − e_v`` carries
    through both the base (signed difference of M_T endpoint slices)
    and the rank-1 correction (``q_sign=(1, -1)``). Readout uses
    signed-log1p since Chebyshev T-poly values are signed even though
    the quadratic form is non-negative on the monomial side. PSD
    operator — rescale takes ``lambda_max`` only.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D-A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=lap_endpoint_M,
        lambda_max=lambda_max,
    )
    corrected = ctx.correct(ctx.M[:, :, :, 0] - ctx.M[:, :, :, 1])
    return _basis_log1p(basis)(corrected[:, 1:, 0] - corrected[:, 1:, 1])


def compute_walk_q_ones_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    chunk_size: int = 10_000,
    q_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    q_power_ones: Float[Tensor, "signal_plus_1 n"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_max 2"]:
    """*Filtered-signal evaluation at the V-token (row-sum, ψ = 𝟙).* w^T (D+A)^k 1.

    Bilinear form φ = e_w, M = D+A, ψ = 𝟙 (``pe_theory.typ``
    §sec-levi). Returns
    ``log1p((A_L^{2k} 1)_w) = log1p(((A^c + D^c)^k · 1)_w)`` for
    k in [1, k_max], both endpoints stacked, via the bipartite identity
    ``A_L^{2k}|_{V × V} = (A^c + D^c)^k``. Signal ``v_0 = 𝟙``; shares M_Q
    with the (D+A) self-walk cells.

    Chebyshev basis (``basis="chebyshev"``): filtered-signal evaluation
    ``signed_log1p((T_k(rescaled (D+A)^c) · 𝟙)_w)`` via the direct
    three-term-recurrence path, both endpoints stacked. PSD
    operator — rescale takes ``lambda_max`` only.
    """
    n_edges = edges.size(0)
    if n_edges == 0 or k_max == 0:
        return torch.zeros((n_edges, k_max, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D+A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=q_endpoint_M,
        lambda_max=lambda_max,
    )
    ad1 = _resolve_signal_vec(
        q_power_ones,
        basis,
        lambda: compute_q_chebyshev_t_power_ones_on_g(pre, k_max, ctx.lam_max),
        lambda: compute_q_power_ones_on_g(pre, k_max),
        depth=k_max + 1,
    )
    corrected = ctx.correct(_base_from_vec(edges, ad1))
    return _basis_log1p(basis)(corrected[:, 1:, :])


def compute_walk_q_deg_esum_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    k_min: int = 1,
    chunk_size: int = 10_000,
    q_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    q_power_deg: Float[Tensor, "signal_plus_1 n"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """*Filtered-signal evaluation at the E-token (endpoint-sum, ψ = 𝐝).* (u+v)^T (D+A)^k d.

    Bilinear form φ = e_u + e_v, M = D+A, ψ = 𝐝 (canonical degree vector).
    Returns ``log1p((e_u + e_v)^T (D+A)^c^k d^c)`` for k in [k_min, k_max]. The exponent is the one the spec asks
    for: k = 0 is ``d^c(u) + d^c(v)`` with no propagation.

    The Levi reading is that dim k is Levi power 2(k+1), because ``d = B 1_E``
    has already spent one Levi step::

        (A_L^{2(k+1)} 1)_{e_uv} = (e_u + e_v)^T (A^c + D^c)^k d^c

    That offset is a fact about the derivation, not about the config: dim k
    holds exponent k. Signal ``v_0 = d^c`` via `_base_dcanonical`.

    Chebyshev basis (``basis="chebyshev"``): direct three-term-
    recurrence path on rescaled (D+A); the signal
    ``v_0 = d^c`` decomposes as ``d_G + δ(e_u + e_v)`` exactly as in
    the monomial case (see `_base_dcanonical`), signed-log1p
    readout. PSD operator — rescale takes ``lambda_max`` only.
    """
    n_edges = edges.size(0)
    k_out = k_max - k_min + 1
    if n_edges == 0 or k_out == 0:
        return torch.zeros((n_edges, k_out), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D+A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=q_endpoint_M,
        lambda_max=lambda_max,
    )
    ad_d = _resolve_signal_vec(
        q_power_deg,
        basis,
        lambda: compute_q_chebyshev_t_power_deg_on_g(pre, k_max, ctx.lam_max),
        lambda: compute_q_power_deg_on_g(pre, k_max),
        depth=k_max + 1,
    )
    corrected = ctx.correct(_base_dcanonical(ctx, edges, ad_d))
    start = k_min
    return _basis_log1p(basis)(corrected[:, start:, 0] + corrected[:, start:, 1])


def compute_walk_q_deg_w_factored(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 5,
    k_min: int = 1,
    chunk_size: int = 10_000,
    q_endpoint_M: Float[Tensor, "num_edges kcache_plus_1 2 2"] | None = None,
    q_power_deg: Float[Tensor, "signal_plus_1 n"] | None = None,
    basis: BasisName = BasisName.MONOMIAL,
    lambda_max: float | None = None,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out 2"]:
    """*Filtered-signal evaluation at the V-token (weighted, ψ = 𝐝).* w^T (D+A)^k d.

    Bilinear form φ = e_w, M = D+A, ψ = 𝐝 (canonical degree vector).
    Returns ``log1p(((D+A)^c^k d^c)_w)`` for k in [k_min, k_max],
    both endpoints stacked. The exponent is the one the
    spec asks for: k = 0 is ``d^c(w)``, the degree itself.

    The Levi reading is that dim k is Levi power 2k+1: the V-row block of
    ``A_L^{2k+1}`` is ``(D+A)^k B`` and ``B 1_E = d^c``, a vertex's degree
    being its incident-edge count on ``G^c``. That offset is a fact about the
    derivation, not about the config.

    The odd-power V-token values are a neighbour-aggregated function of the
    even-power E-token ones, so a model that routes through the E-token
    could in principle derive them; they are exposed directly for one that
    does not.

    Chebyshev basis (``basis="chebyshev"``): direct three-term-
    recurrence path on rescaled (D+A) with weighted signal
    ``ψ = 𝐝``, both endpoints stacked, signed-log1p readout. PSD
    operator — rescale takes ``lambda_max`` only.
    """
    n_edges = edges.size(0)
    k_out = k_max - k_min + 1
    if n_edges == 0 or k_out == 0:
        return torch.zeros((n_edges, k_out, 2), dtype=torch.float32)
    ctx = _factored_setup(
        edges,
        pre,
        operator="D+A",
        basis=basis,
        k_max=k_max,
        chunk_size=chunk_size,
        canonical=canonical,
        endpoint_M=q_endpoint_M,
        lambda_max=lambda_max,
    )
    ad_d = _resolve_signal_vec(
        q_power_deg,
        basis,
        lambda: compute_q_chebyshev_t_power_deg_on_g(pre, k_max, ctx.lam_max),
        lambda: compute_q_power_deg_on_g(pre, k_max),
        depth=k_max + 1,
    )
    corrected = ctx.correct(_base_dcanonical(ctx, edges, ad_d))
    start = k_min
    return _basis_log1p(basis)(corrected[:, start:, :])
