"""Feature-to-token assembly for Vephormer.

The transformer model consumes three per-edge tokens — u (V-class),
v (V-class), e (E-class) — each carrying a feature vector. This module
owns the spec-driven per-token feature assembly (the kernel bindings
for the cell registry in `vephormer.link_prediction.features.spec`),
the ``TokenFeatures`` container, and the streaming wrapper for
OGB-scale runs. All actual feature kernels live in
`vephormer.link_prediction.features`.

What each token carries — features, order, widths, standardization —
is declared by the run's `FeaturesConfig` (``model.
features`` in the YAML). There is no hardcoded layout in this module.
"""

from collections.abc import Callable, Collection
from typing import assert_never, final

import torch
from jaxtyping import Int
from torch import Tensor

# The lazy-walk readouts come as monomial/Chebyshev
# sibling functions, so ``_eval_spec`` picks per spec (``basis`` is a
# per-spec axis). (The factored walk kernels take ``basis=`` directly —
# no sibling pairs needed.)
from vephormer.link_prediction.features import (
    Canonical,
    FeaturePrecompute,
    _endpoint_power_entries,
    compute_a_chebyshev_t_power_ones_on_g,
    compute_a_chebyshev_t_power_weighted_on_g,
    compute_a_ones_corrected,
    compute_a_power_ones_on_g,
    compute_a_power_weighted_on_g,
    compute_deg_e,
    compute_deg_v,
    compute_heur,
    compute_local_cc_v,
    compute_q_chebyshev_t_power_deg_on_g,
    compute_q_chebyshev_t_power_ones_on_g,
    compute_q_power_deg_on_g,
    compute_q_power_ones_on_g,
    compute_walk_adj_ones_cache,
    compute_walk_adj_ones_ediff,
    compute_walk_adj_ones_ediff_factored,
    compute_walk_adj_ones_esum,
    compute_walk_adj_ones_esum_factored,
    compute_walk_adj_ones_w,
    compute_walk_adj_ones_w_factored,
    compute_walk_adj_v_u,
    compute_walk_adj_v_u_factored,
    compute_walk_adj_w_w,
    compute_walk_adj_w_w_factored,
    compute_walk_adj_weighted_w_factored,
    compute_walk_lap_ediff_ediff_factored,
    compute_walk_lap_w_w_factored,
    compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p,
    compute_walk_lazyp_esuminvdeg_esumhalf_from_p,
    compute_walk_lazyp_w_w_cheb_from_p,
    compute_walk_lazyp_w_w_from_p,
    compute_walk_p_esumhalf_esumhalf_from_p,
    compute_walk_p_vinvdeg_u_from_p,
    compute_walk_p_w_w_from_p,
    compute_walk_q_deg_esum,
    compute_walk_q_deg_esum_factored,
    compute_walk_q_deg_w,
    compute_walk_q_deg_w_factored,
    compute_walk_q_esum_esum,
    compute_walk_q_esum_esum_factored,
    compute_walk_q_ones_w,
    compute_walk_q_ones_w_factored,
    compute_walk_q_w_w,
    compute_walk_q_w_w_factored,
)
from vephormer.link_prediction.features.basis import _resolve_lambda_range, apply_post
from vephormer.link_prediction.features.canonical import _endpoint_degrees
from vephormer.link_prediction.features.factored import (
    _FAMILIES,
    compute_a_endpoint_entries_corrected,
)
from vephormer.link_prediction.features.heuristics import (
    _compute_cn_counts,
    _walk_adj_weighted_w,
)
from vephormer.link_prediction.features.precompute import _compute_device, _safe_inv
from vephormer.link_prediction.features.spec import (
    P_POWER_FAMILY,
    TOKEN_CLASSES,
    BasisName,
    DegreeSpec,
    FeatureComputePath,
    FeaturesConfig,
    FeatureSpec,
    HeuristicSpec,
    KatzCombine,
    LocalCCSpec,
    OperatorName,
    TokenClass,
    WalkCell,
    WalkSpec,
    check_fused_supported,
    resolve_spec,
    resolve_walk_cell,
    term_coefficients,
)
from vephormer.link_prediction.features.walks import (
    _walk_adj_weighted_cache,
    compute_a_endpoint_entries,
)


@final
class TokenFeatures:
    """Container for the three per-token feature tensors of a batch.

    ``edges`` carries the original ``(B, 2)`` long-tensor of endpoint
    node ids — used by the model's optional node-feature pathway to gather
    features from a static per-node buffer. Storing indices (not gathered
    features) avoids per-edge replication of high-dim node-feature
    vectors at OGB scale.
    """

    def __init__(
        self,
        phi_u: Tensor,
        phi_v: Tensor,
        phi_e: Tensor,
        edges: Tensor,
        is_edge: Tensor,
    ):
        assert phi_u.size(0) == phi_v.size(0) == phi_e.size(0) == edges.size(0)
        assert edges.dim() == 2 and edges.size(1) == 2
        assert is_edge.size(0) == edges.size(0) and is_edge.dtype == torch.bool
        self.phi_u = phi_u
        self.phi_v = phi_v
        self.phi_e = phi_e
        self.edges = edges
        self.is_edge = is_edge
        """``(u, v) in E_G`` per query: where the additive canonical edits
        nothing, and where the subtractive one edits.

        Carried beside ``edges`` rather than recomputed in the model, so the
        predicate has one owner (``FeaturePrecompute.is_edge``) -- the model
        holds no graph, and a second reading of "is this an edge?" is the
        shape of error that yields a registered feature under another one's
        label. One byte per query."""

    def to(self, device: torch.device) -> TokenFeatures:
        return TokenFeatures(
            self.phi_u.to(device),
            self.phi_v.to(device),
            self.phi_e.to(device),
            self.edges.to(device),
            self.is_edge.to(device),
        )

    def __getitem__(self, idx: slice | Tensor) -> TokenFeatures:
        """Slice or gather along the batch axis.

        Supports ``tf[start:end]`` (returns views into the underlying
        storage — cheap) and ``tf[index_tensor]`` (returns a gather copy).
        Used by the bundled feature-compute orchestration in
        ``train.py`` to split a union ``TokenFeatures``
        back into per-edge-set slices after a single deduplicated
        propagation pass.
        """
        return TokenFeatures(
            self.phi_u[idx],
            self.phi_v[idx],
            self.phi_e[idx],
            self.edges[idx],
            self.is_edge[idx],
        )

    @property
    def batch_size(self) -> int:
        return self.phi_u.size(0)


# ---------------------------------------------------------------------------
# Spec-driven assembly (declarative FeaturesConfig path)
# ---------------------------------------------------------------------------
# Binds the kernels in features to the cell registry in
# ``features.spec``; regression-pinned against golden fixtures in
# tests/test_spec_equivalence.py.


@final
class _SharedCaches:
    """Planner state for one spec-driven assembly pass.

    Groups the walk specs by (operator family, basis) and materializes
    each shared propagation cache once, sized to the max depth any
    consumer needs.
    Endpoint-power caches (``*_endpoint_M``) are max-K sized and sliced
    by consumers; global filtered-signal vectors (``*_power_*``) are
    cheap and keyed per exact depth so kernels always receive the
    length they were written for.
    """

    def __init__(
        self,
        edges: Int[Tensor, "num_edges 2"],
        pre: FeaturePrecompute,
        walk_specs: list[tuple[TokenClass, WalkSpec]],
        feature_compute_path: FeatureComputePath,
        kernel_chunk_size: int,
        canonical: Canonical,
    ):
        self.edges = edges
        self.pre = pre
        self.compute_path = feature_compute_path
        self.chunk_size = kernel_chunk_size
        self.canonical = canonical

        def _deepest_degree(operator: str, basis: str | None = None) -> int:
            return max(
                (
                    s.exponents.k_max
                    for _, s in walk_specs
                    if s.operator == operator and (basis is None or s.basis == basis)
                ),
                default=0,
            )

        # P family: the endpoint-power tensor holds raw P^m entries; every
        # operator in P_POWER_FAMILY and every basis reads it (the
        # operator/basis is applied at readout via coefficients).
        self.p_endpoint_powers: Tensor | None = None
        p_max_degree = max(_deepest_degree(op) for op in P_POWER_FAMILY)
        if p_max_degree > 0:
            self.p_endpoint_powers = _endpoint_power_entries(
                pre, edges, k_max=p_max_degree, canonical=canonical, chunk_size=kernel_chunk_size
            )

        # Endpoint-power caches per (operator family, basis) — factored path
        # only. Producers come from ``factored._FAMILIES``, the same table a
        # consumer kernel resolves its own uncached path through, so a cache
        # built here and a kernel that had to build its own cannot disagree on
        # the operator. λ-ranges likewise come from ``_resolve_lambda_range``,
        # the resolver the corrections use, so the shared T-caches and the
        # per-kernel corrections cannot diverge on the rescale convention.
        self._endpoint_M: dict[tuple[str, str], Tensor] = {}
        if feature_compute_path == "factored":
            for operator, fam in _FAMILIES.items():
                for basis in BasisName:
                    k_max = _deepest_degree(operator, basis)
                    if k_max == 0:
                        continue
                    match basis:
                        case BasisName.CHEBYSHEV:
                            lam_max, lam_min = _resolve_lambda_range(pre, fam.lam_operator)
                            built = fam.cheb_producer(
                                edges, pre, k_max, lam_max, lam_min, kernel_chunk_size
                            )
                        case BasisName.MONOMIAL:
                            built = fam.producer(edges, pre, k_max, kernel_chunk_size)
                        case unreachable:
                            assert_never(unreachable)
                    self._endpoint_M[operator, basis] = built

        # Lazy per-depth caches (global vectors / fused per-query caches).
        self._signal_vecs: dict[tuple[str, str, int], Tensor] = {}
        self._adj_ones_cache: dict[int, Tensor] = {}
        # Corrected w^T A^k 1 walk tensor, shared across *sibling specs*.
        # Distinct from _v_both, which shares one spec across its two endpoints.
        self._a_ones_corrected: dict[tuple[str, int], Tensor] = {}
        self._weighted_cache: dict[tuple[str, int], Tensor] = {}
        self._cn_cache: Tensor | None = None
        self._a_entries: dict[int, Tensor] = {}
        # Both-endpoint V-class memo: the factored V-class kernels return
        # the (B, K, 2) both-endpoint array; the u- and v-token assembly
        # calls share one kernel invocation and slice their endpoint.
        self._v_both: dict[tuple[int, str], Tensor] = {}

    def term_entries(self, operator: OperatorName, k_max: int) -> Tensor:
        """The corrected endpoint block of every power through ``k_max``,
        ``(B, k_max + 1, 2, 2)``, which a recombined cell contracts: the raw
        ``P^m`` tensor the P family shares, or its ``A`` twin, on the fused
        path by iteration."""
        match operator:
            case OperatorName.WALK:
                assert self.p_endpoint_powers is not None
                return self.p_endpoint_powers[:, : k_max + 1]
            case OperatorName.ADJACENCY:
                if k_max not in self._a_entries:
                    self._a_entries[k_max] = (
                        compute_a_endpoint_entries_corrected(
                            self.edges,
                            self.pre,
                            k_max=k_max,
                            chunk_size=self.chunk_size,
                            a_endpoint_M=self.endpoint_M("A", BasisName.MONOMIAL),
                            canonical=self.canonical,
                        )
                        if self.compute_path == "factored"
                        else compute_a_endpoint_entries(
                            self.edges, self.pre, k_max, self.chunk_size, self.canonical
                        )
                    )
                return self._a_entries[k_max]
        raise ValueError(f"no recombined cell reads {operator!r}; P and A are implemented.")

    def endpoint_M(self, operator: str, basis: str) -> Tensor:
        """The shared endpoint-power cache for one (operator, basis)."""
        return self._endpoint_M[operator, basis]

    def v_endpoint(
        self, spec_key: int, slug: str, endpoint: int, fn: Callable[[], Tensor]
    ) -> Tensor:
        """One endpoint's slice of a V-class factored kernel's both-endpoint
        ``(B, K, 2)`` result, computed on the endpoint-0 call and reused on the
        endpoint-1 call so one correction serves both.

        Keyed by the spec's position in the resolved inventory, not by
        ``id(spec)``: an identity key is only sound while every spec object
        stays alive for the pass, and CPython recycles ids the moment one does
        not. Two distinct specs could then collide on a stale entry and
        silently return the wrong feature block. The index is stable by
        construction and carries no such precondition.
        """
        key = (spec_key, slug)
        if key not in self._v_both:
            self._v_both[key] = fn()
        return self._v_both[key][..., endpoint]

    def _lam(self, operator: str) -> tuple[float, float]:
        """The Chebyshev rescale window, from the resolver the corrections use."""
        return _resolve_lambda_range(self.pre, operator)

    def _signal_vec(
        self,
        name: str,
        basis: BasisName,
        k_max: int,
        build_cheb: Callable[[], Tensor],
        build_mono: Callable[[], Tensor],
    ) -> Tensor:
        """Memoized global signal-vector stack ``p_k(M_G) psi``, k in [0, k_max].

        Cheap next to a propagation pass but not free -- each is K full-graph
        SpMVs, which without the memo every consuming kernel would redo.
        ``(name, basis, k_max)`` is a complete key within one pass: ``pre`` is
        fixed at construction and the λ-range derives from it.

        Keyed and built by degree, not by row count. The consumer side trims by
        a count (``factored._resolve_signal_vec``'s ``depth``), so an accessor
        that handed a count to a builder taking a degree would size the stack
        one row past what any consumer reads.
        """
        key = (name, basis, k_max)
        if key not in self._signal_vecs:
            match basis:
                case BasisName.MONOMIAL:
                    self._signal_vecs[key] = build_mono()
                case BasisName.CHEBYSHEV:
                    self._signal_vecs[key] = build_cheb()
                case unreachable:
                    assert_never(unreachable)
        return self._signal_vecs[key]

    def a_power_ones(self, basis: BasisName, k_max: int) -> Tensor:
        return self._signal_vec(
            "a_ones",
            basis,
            k_max,
            lambda: compute_a_chebyshev_t_power_ones_on_g(self.pre, k_max, *self._lam("A")),
            lambda: compute_a_power_ones_on_g(self.pre, k_max=k_max),
        )

    def a_power_w(self, basis: BasisName, signal: str, k_max: int) -> Tensor:
        """Weighted power-vector stack for the 1/log(d) and 1/d signals on A."""
        return self._signal_vec(
            f"a_w/{signal}",
            basis,
            k_max,
            lambda: compute_a_chebyshev_t_power_weighted_on_g(
                self.pre, k_max, signal, *self._lam("A")
            ),
            lambda: compute_a_power_weighted_on_g(self.pre, k_max, signal),
        )

    def q_power_ones(self, basis: BasisName, k_max: int) -> Tensor:
        return self._signal_vec(
            "q_ones",
            basis,
            k_max,
            lambda: compute_q_chebyshev_t_power_ones_on_g(self.pre, k_max, self._lam("D+A")[0]),
            lambda: compute_q_power_ones_on_g(self.pre, k_max=k_max),
        )

    def q_power_deg(self, basis: BasisName, k_max: int) -> Tensor:
        """Degree-signal stack for the D+A signal=d cells, degrees ``[0, k_max]``."""
        return self._signal_vec(
            "q_deg",
            basis,
            k_max,
            lambda: compute_q_chebyshev_t_power_deg_on_g(self.pre, k_max, self._lam("D+A")[0]),
            lambda: compute_q_power_deg_on_g(self.pre, k_max=k_max),
        )

    def a_ones_corrected(self, basis: BasisName, k_max: int) -> Tensor:
        """Memoized corrected ``p_k(A^c_G) · 𝟙`` read at both endpoints.

        The four ``w^T A^k 1`` readouts take this tensor and reduce it over
        the ``(k, endpoint)`` axes; the tensor is the same for all four. Every
        shipped recipe except CiteSeer enables two of them — the V-class
        ``w`` and the E-class ``u+v`` — at one depth, so without this the
        propagation-plus-correction runs twice per assembly pass for one
        result. Measured at 4M queries, K=10: the second sibling cost 26% of
        the pass.

        ``(basis, k_max)`` is a complete key *within one instance*: ``edges``,
        ``pre`` and ``canonical`` are fixed at construction, and the λ-range
        is derived from ``(pre, "A")``, so nothing else varies. Note this is
        the reason the memo lives here rather than in ``corrections`` — the
        kernels are stateless and never see the pass.
        """
        key = (basis, k_max)
        if key not in self._a_ones_corrected:
            self._a_ones_corrected[key] = compute_a_ones_corrected(
                self.edges,
                self.pre,
                k_max=k_max,
                chunk_size=self.chunk_size,
                a_endpoint_M=self.endpoint_M("A", basis),
                a_power_ones=self.a_power_ones(basis, k_max),
                basis=basis,
                lambda_max=None,
                lambda_min=None,
                canonical=self.canonical,
            )
        return self._a_ones_corrected[key]

    def adj_ones_cache(self, k_max: int) -> Tensor:
        if k_max not in self._adj_ones_cache:
            self._adj_ones_cache[k_max] = compute_walk_adj_ones_cache(
                self.edges,
                self.pre,
                k_max=k_max,
                chunk_size=self.chunk_size,
                canonical=self.canonical,
            )
        return self._adj_ones_cache[k_max]

    def weighted_cache(self, signal: str, k_max: int) -> Tensor:
        key = (signal, k_max)
        if key not in self._weighted_cache:
            self._weighted_cache[key] = _walk_adj_weighted_cache(
                self.edges,
                self.pre,
                self.pre.signal_weights(signal),
                signal,
                k_max=k_max,
                chunk_size=self.chunk_size,
                canonical=self.canonical,
            )
        return self._weighted_cache[key]

    def cn_cache(self) -> Tensor:
        if self._cn_cache is None:
            self._cn_cache = _compute_cn_counts(self.edges, self.pre)
        return self._cn_cache


KATZ_RADIUS_RTOL: float = 1e-4
"""How far a Katz combination's ``lambda_max`` may sit from the training
graph's radius, relatively: a config writes it to six figures."""


def check_katz_radius(features: FeaturesConfig, pre: FeaturePrecompute) -> list[str]:
    """Hold every Katz combination's ``lambda_max`` to the radius of the
    graph ``pre`` holds, the run's training graph, returning a line for the
    run log per combination.

    Raises:
        ValueError: a ``lambda_max`` more than `KATZ_RADIUS_RTOL` from the
            radius, so beta is not the fraction of it the config says.
    """
    lines = []
    for token_class, specs in features.per_class():
        for i, spec in enumerate(specs):
            if not isinstance(spec, WalkSpec) or not isinstance(spec.combine, KatzCombine):
                continue
            radius = pre.adjacency_spectral_radius()
            stated = spec.combine.lambda_max
            if abs(stated - radius) > KATZ_RADIUS_RTOL * radius:
                raise ValueError(
                    f"features.{token_class}[{i}]: combine.lambda_max={stated} but the training "
                    f"graph's lambda_max(A) is {radius:.6g}; beta = beta_lambda_max / lambda_max "
                    "would not be the fraction of the radius the config states."
                )
            lines.append(
                f"features.{token_class}[{i}]: Katz beta = {spec.combine.beta:.6g} = "
                f"{spec.combine.beta_lambda_max} / lambda_max(A), the graph's {radius:.6g}"
            )
    return lines


def _recombined_terms(
    cell: WalkCell, caches: _SharedCaches, entries: Tensor, endpoint: int | None
) -> Tensor:
    """A recombinable cell's monomial terms ``(B, k_max + 1)`` off the
    corrected endpoint block. A chain of ``if slug`` for the reason
    `_eval_spec` is one."""
    slug = cell.slug
    if slug in ("walk_p_w_w", "walk_adj_w_w"):
        if endpoint is None:
            raise ValueError(f"{cell.label} is a V cell and is read at one endpoint")
        return entries[:, :, endpoint, endpoint]
    if slug == "walk_p_esumhalf_esumhalf":
        return 0.25 * entries.sum(dim=(2, 3))
    if slug == "walk_p_vinvdeg_u":
        _, d_v, _ = _endpoint_degrees(caches.pre, caches.edges, caches.canonical)
        return entries[:, :, 0, 1] * _safe_inv(d_v).to(entries.device)[:, None]
    if slug == "walk_adj_v_u":
        return entries[:, :, 0, 1]
    raise AssertionError(f"recombinable cell {cell.label} ({slug}) has no recombined reading")


def _eval_recombined(
    spec: WalkSpec, cell: WalkCell, caches: _SharedCaches, endpoint: int | None
) -> Tensor:
    """A recombined cell (`WalkSpec.recombined`): its corrected monomial
    terms over ``[0, stop)`` contracted against `term_coefficients`, then the
    post, read as its odd extension in the Chebyshev basis."""
    entries = caches.term_entries(spec.operator, spec.exponents.k_max)
    terms = _recombined_terms(cell, caches, entries, endpoint)
    rows = torch.tensor(term_coefficients(spec), dtype=terms.dtype, device=terms.device)
    return apply_post(
        terms @ rows.t(), spec.post, caches.pre.num_nodes, signed=spec.basis == BasisName.CHEBYSHEV
    ).contiguous()


def _eval_spec(
    spec: FeatureSpec,
    cell: WalkCell | None,
    caches: _SharedCaches,
    endpoint: int | None,
    spec_key: int,
) -> Tensor:
    """Evaluate one resolved spec to its ``(B, width)`` block.

    ``cell`` is the resolved kernel cell for walk specs (None for the
    fixed blocks). Dispatch matches on ``cell.slug``, which is by
    construction also the kernel function's name — a branch and its
    kernel are one grep apart. ``endpoint`` is 0 (u) or 1 (v) for
    V-class specs and None for E-class.

    The call sites are pinned against golden fixtures in
    ``tests/test_spec_equivalence.py``; changing an argument here changes
    feature values, so it belongs in that test's terms.
    """
    edges, pre, canonical, path = caches.edges, caches.pre, caches.canonical, caches.compute_path

    if isinstance(spec, DegreeSpec):
        if endpoint is None:
            return compute_deg_e(edges, pre, canonical=canonical)
        return compute_deg_v(edges, pre, endpoint=endpoint, canonical=canonical)
    if isinstance(spec, HeuristicSpec):
        return compute_heur(edges, pre)
    if isinstance(spec, LocalCCSpec):
        return compute_local_cc_v(
            edges, pre, endpoint=endpoint, cn_cache=caches.cn_cache(), canonical=canonical
        )

    assert isinstance(spec, WalkSpec) and cell is not None
    if spec.recombined:
        return _eval_recombined(spec, cell, caches, endpoint)
    slug = cell.slug
    basis = spec.basis
    is_chebyshev = basis == "chebyshev"
    # The kernels speak degrees, the config a half-open interval; the crossing
    # is ``ExponentRange.k_min``/``k_max`` and is spelled nowhere else.
    k_max = spec.exponents.k_max
    factored = path == "factored"

    if slug in ("walk_lazyp_w_w", "walk_lazyp_esuminvdeg_esumhalf"):
        assert caches.p_endpoint_powers is not None
        if endpoint is not None:
            fn = (
                compute_walk_lazyp_w_w_cheb_from_p
                if is_chebyshev
                else compute_walk_lazyp_w_w_from_p
            )
            return fn(caches.p_endpoint_powers, endpoint=endpoint, k_max=k_max)
        e_fn = (
            compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p
            if is_chebyshev
            else compute_walk_lazyp_esuminvdeg_esumhalf_from_p
        )
        return e_fn(
            caches.p_endpoint_powers,
            edges,
            pre,
            k_max=k_max,
            k_min=spec.exponents.k_min,
            canonical=canonical,
        )

    if slug in ("walk_p_w_w", "walk_p_esumhalf_esumhalf"):
        # Same shared raw-P^m tensor the lazy cells read; these are the
        # readouts without the coefficient table (``p_family`` says which).
        assert caches.p_endpoint_powers is not None
        if endpoint is not None:
            return compute_walk_p_w_w_from_p(
                caches.p_endpoint_powers, endpoint=endpoint, k_max=k_max
            )
        return compute_walk_p_esumhalf_esumhalf_from_p(caches.p_endpoint_powers, k_max=k_max)

    if slug == "walk_p_vinvdeg_u":
        assert caches.p_endpoint_powers is not None
        return compute_walk_p_vinvdeg_u_from_p(
            caches.p_endpoint_powers,
            edges,
            pre,
            k_max=k_max,
            k_min=spec.exponents.k_min,
            canonical=canonical,
        )

    if slug in ("walk_adj_ones_w", "walk_adj_ones_esum"):
        if endpoint is not None:
            if factored:
                return caches.v_endpoint(
                    spec_key,
                    slug,
                    endpoint,
                    lambda: compute_walk_adj_ones_w_factored(
                        caches.a_ones_corrected(basis, k_max), basis
                    ),
                )
            return compute_walk_adj_ones_w(
                edges,
                pre,
                endpoint=endpoint,
                k_max=k_max,
                adj_ones_cache=caches.adj_ones_cache(k_max),
                canonical=canonical,
            )
        if factored:
            return compute_walk_adj_ones_esum_factored(caches.a_ones_corrected(basis, k_max), basis)
        return compute_walk_adj_ones_esum(
            edges,
            pre,
            k_max=k_max,
            adj_ones_cache=caches.adj_ones_cache(k_max),
            canonical=canonical,
        )

    if slug == "walk_adj_ones_ediff":
        if factored:
            return compute_walk_adj_ones_ediff_factored(
                caches.a_ones_corrected(basis, k_max), basis
            )
        return compute_walk_adj_ones_ediff(
            edges,
            pre,
            k_max=k_max,
            adj_ones_cache=caches.adj_ones_cache(k_max),
            canonical=canonical,
        )

    if slug == "walk_adj_w_w":
        if endpoint is None:
            raise ValueError("w^T A^k w is a V cell and is read at one endpoint")
        if factored:
            return caches.v_endpoint(
                spec_key,
                slug,
                endpoint,
                lambda: compute_walk_adj_w_w_factored(
                    edges,
                    pre,
                    k_max=k_max,
                    a_endpoint_M=caches.endpoint_M("A", basis),
                    basis=basis,
                    canonical=canonical,
                ),
            )
        return compute_walk_adj_w_w(edges, pre, endpoint=endpoint, k_max=k_max, canonical=canonical)

    if slug == "walk_adj_v_u":
        if factored:
            return compute_walk_adj_v_u_factored(
                edges,
                pre,
                k_max=k_max,
                a_endpoint_M=caches.endpoint_M("A", basis),
                basis=basis,
                canonical=canonical,
            )
        return compute_walk_adj_v_u(edges, pre, k_max=k_max, canonical=canonical)

    if slug in ("walk_adj_invlogdeg_w", "walk_adj_invdeg_w"):
        signal = spec.signal  # "1/log(d)" or "1/d" — flows through unchanged
        k_min = spec.exponents.k_min
        assert endpoint is not None
        if factored:
            return caches.v_endpoint(
                spec_key,
                slug,
                endpoint,
                lambda: compute_walk_adj_weighted_w_factored(
                    edges,
                    pre,
                    signal=signal,
                    k_max=k_max,
                    k_min=k_min,
                    a_endpoint_M=caches.endpoint_M("A", basis),
                    a_power_w=caches.a_power_w(basis, signal, k_max),
                    basis=basis,
                    canonical=canonical,
                ),
            )
        # ``signal`` is passed through, as on the factored branch above, rather
        # than selecting a signal-fixing entry point by slug: that would give a
        # third weighted signal whichever one the fallback names, on the fused
        # path only.
        return _walk_adj_weighted_w(
            edges,
            pre,
            endpoint,
            signal,
            k_max,
            k_min,
            caches.weighted_cache(signal, k_max),
            canonical,
        )

    if slug in ("walk_q_w_w", "walk_q_esum_esum"):
        if endpoint is not None:
            if factored:
                return caches.v_endpoint(
                    spec_key,
                    slug,
                    endpoint,
                    lambda: compute_walk_q_w_w_factored(
                        edges,
                        pre,
                        k_max=k_max,
                        q_endpoint_M=caches.endpoint_M("D+A", basis),
                        basis=basis,
                        canonical=canonical,
                    ),
                )
            return compute_walk_q_w_w(
                edges, pre, endpoint=endpoint, k_max=k_max, canonical=canonical
            )
        if factored:
            return compute_walk_q_esum_esum_factored(
                edges,
                pre,
                k_max=k_max,
                q_endpoint_M=caches.endpoint_M("D+A", basis),
                basis=basis,
                canonical=canonical,
            )
        return compute_walk_q_esum_esum(edges, pre, k_max=k_max, canonical=canonical)

    if slug == "walk_q_ones_w":
        assert endpoint is not None
        if factored:
            return caches.v_endpoint(
                spec_key,
                slug,
                endpoint,
                lambda: compute_walk_q_ones_w_factored(
                    edges,
                    pre,
                    k_max=k_max,
                    q_endpoint_M=caches.endpoint_M("D+A", basis),
                    q_power_ones=caches.q_power_ones(basis, k_max),
                    basis=basis,
                    canonical=canonical,
                ),
            )
        return compute_walk_q_ones_w(
            edges, pre, endpoint=endpoint, k_max=k_max, canonical=canonical
        )

    if slug == "walk_q_deg_esum":
        k_min = spec.exponents.k_min
        if factored:
            return compute_walk_q_deg_esum_factored(
                edges,
                pre,
                k_max=k_max,
                k_min=k_min,
                q_endpoint_M=caches.endpoint_M("D+A", basis),
                q_power_deg=caches.q_power_deg(basis, k_max),
                basis=basis,
                canonical=canonical,
            )
        return compute_walk_q_deg_esum(edges, pre, k_max=k_max, k_min=k_min, canonical=canonical)

    if slug == "walk_q_deg_w":
        assert endpoint is not None
        k_min = spec.exponents.k_min
        if factored:
            return caches.v_endpoint(
                spec_key,
                slug,
                endpoint,
                lambda: compute_walk_q_deg_w_factored(
                    edges,
                    pre,
                    k_max=k_max,
                    k_min=k_min,
                    q_endpoint_M=caches.endpoint_M("D+A", basis),
                    q_power_deg=caches.q_power_deg(basis, k_max),
                    basis=basis,
                    canonical=canonical,
                ),
            )
        return compute_walk_q_deg_w(
            edges, pre, endpoint=endpoint, k_max=k_max, k_min=k_min, canonical=canonical
        )

    if slug in ("walk_lap_w_w", "walk_lap_ediff_ediff"):
        if endpoint is not None:
            return caches.v_endpoint(
                spec_key,
                slug,
                endpoint,
                lambda: compute_walk_lap_w_w_factored(
                    edges,
                    pre,
                    k_max=k_max,
                    lap_endpoint_M=caches.endpoint_M("D-A", basis),
                    basis=basis,
                    canonical=canonical,
                ),
            )
        return compute_walk_lap_ediff_ediff_factored(
            edges,
            pre,
            k_max=k_max,
            lap_endpoint_M=caches.endpoint_M("D-A", basis),
            basis=basis,
            canonical=canonical,
        )

    raise AssertionError(
        f"unhandled cell {cell.label} ({slug}) — registry and dispatcher out of sync"
    )


def _compute_token_features_single(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    features: FeaturesConfig,
    feature_compute_path: FeatureComputePath = "factored",
    storage_device: torch.device | None = None,
    kernel_chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
    token_classes: Collection[TokenClass] = TOKEN_CLASSES,
) -> TokenFeatures:
    """Single-pass spec-driven assembly. See
    `compute_token_features`."""
    if feature_compute_path not in ("fused", "factored"):
        # A raise, not an assert: under -O any other string would fall
        # through to ``path == "factored"`` -> False and silently run the
        # fused kernels while skipping check_fused_supported.
        raise ValueError(
            f"feature_compute_path must be 'fused' or 'factored', got {feature_compute_path!r}"
        )

    resolved: list[tuple[TokenClass, FeatureSpec, WalkCell | None]] = []
    walk_specs: list[tuple[TokenClass, WalkSpec]] = []
    for token_class, specs in features.table_per_class():
        if token_class not in token_classes:
            continue
        for i, s in enumerate(specs):
            resolve_spec(s, token_class)  # fail loud on any invalid spec
            cell = resolve_walk_cell(s, token_class) if isinstance(s, WalkSpec) else None
            resolved.append((token_class, s, cell))
            if isinstance(s, WalkSpec):
                assert cell is not None
                if feature_compute_path == "fused":
                    check_fused_supported(s, cell, f"features.{token_class}[{i}]")
                walk_specs.append((token_class, s))

    caches = _SharedCaches(
        edges, pre, walk_specs, feature_compute_path, kernel_chunk_size, canonical
    )

    n_edges = edges.size(0)
    compute_dev = _compute_device()

    def _assemble(parts: list[Tensor]) -> Tensor:
        if not parts:
            return torch.zeros((n_edges, 0), dtype=torch.float32, device=compute_dev)
        # Fused kernels return CPU-resident parts, factored ones live on the
        # compute device. Concatenate where the parts already agree, so an
        # all-CPU set is not round-tripped through the GPU only to land back
        # on a CPU storage_device.
        if len({p.device for p in parts}) == 1:
            return torch.cat(parts, dim=1)
        parts = [p if p.device == compute_dev else p.to(compute_dev) for p in parts]
        return torch.cat(parts, dim=1)

    u_parts: list[Tensor] = []
    v_parts: list[Tensor] = []
    e_parts: list[Tensor] = []
    # ``spec_key`` is the spec's index in ``resolved`` — a stable identity
    # for the both-endpoint V-class memo, shared by the endpoint-0 and endpoint-1
    # calls of the same spec and distinct across every other spec.
    for spec_key, (token_class, s, cell) in enumerate(resolved):
        match token_class:
            case "v":
                u_parts.append(_eval_spec(s, cell, caches, endpoint=0, spec_key=spec_key))
                v_parts.append(_eval_spec(s, cell, caches, endpoint=1, spec_key=spec_key))
            case "e":
                e_parts.append(_eval_spec(s, cell, caches, endpoint=None, spec_key=spec_key))
            case unreachable:
                assert_never(unreachable)

    phi_u = _assemble(u_parts)
    phi_v = _assemble(v_parts)
    phi_e = _assemble(e_parts)
    target = storage_device if storage_device is not None else torch.device("cpu")
    return TokenFeatures(
        phi_u.to(target),
        phi_v.to(target),
        phi_e.to(target),
        edges.to(target),
        pre.is_edge(edges).to(target),
    )


def compute_token_features(
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    features: FeaturesConfig,
    *,
    feature_compute_path: FeatureComputePath = "factored",
    storage_device: torch.device | None = None,
    kernel_chunk_size: int = 10_000,
    canonical: Canonical = Canonical.PLUS,
    max_query_chunk: int | None = None,
    token_classes: Collection[TokenClass] = TOKEN_CLASSES,
) -> TokenFeatures:
    """Compute the three per-token feature tensors from a declarative
    `FeaturesConfig`.

    When ``max_query_chunk`` is set and exceeded, queries stream through the
    full pipeline in chunks of that size (per-chunk float32 reduction
    order may differ from single-pass by ~1 ulp). Compute-strategy knobs
    (``feature_compute_path``, ``canonical``, chunk sizes) remain
    arguments here rather than joining ``FeaturesConfig``: they are not
    feature identity.

    ``token_classes`` restricts the assembly to some classes, the others'
    tensors coming back zero-width: a table that wants one class's inventory
    over many queries otherwise pays the other class's readouts and holds its
    result, at the E width times every edge of the graph.
    """
    n_edges = edges.size(0)
    kwargs = {
        "feature_compute_path": feature_compute_path,
        "storage_device": storage_device,
        "kernel_chunk_size": kernel_chunk_size,
        "canonical": canonical,
        "token_classes": token_classes,
    }
    if max_query_chunk is None or n_edges <= max_query_chunk:
        return _compute_token_features_single(edges, pre, features, **kwargs)

    target = storage_device if storage_device is not None else torch.device("cpu")
    kwargs["storage_device"] = target
    phi_u_parts: list[Tensor] = []
    phi_v_parts: list[Tensor] = []
    phi_e_parts: list[Tensor] = []
    for start in range(0, n_edges, max_query_chunk):
        chunk_tf = _compute_token_features_single(
            edges[start : start + max_query_chunk], pre, features, **kwargs
        )
        phi_u_parts.append(chunk_tf.phi_u)
        phi_v_parts.append(chunk_tf.phi_v)
        phi_e_parts.append(chunk_tf.phi_e)
    return TokenFeatures(
        torch.cat(phi_u_parts, dim=0),
        torch.cat(phi_v_parts, dim=0),
        torch.cat(phi_e_parts, dim=0),
        edges.to(target),
        pre.is_edge(edges).to(target),
    )
