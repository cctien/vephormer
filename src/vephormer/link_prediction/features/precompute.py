"""Cached graph statistics and sparse-tensor primitives.

This module owns `FeaturePrecompute` — input validation, cached
degree statistics, and the lazy ``A_G`` / ``P_G`` GPU caches that the
factored on-G propagation kernels in `.propagation` consume.

Only ``P_G^1 = P_G`` is materialized (exposed via
`FeaturePrecompute.p1_gpu`); higher powers densify on small-world
graphs (``P^2`` on PPA is near-complete by 2-hop coverage), so they are
computed per-batch by the source-deduplicated kernels in
`.propagation`, bounded by ``O(K · |V_active| · nnz(P_G))``
regardless of fill-in.

The post-condition of every function in this module that returns a
sparse tensor is documented in its docstring. Read the docstrings before
adding new sparse code that consumes the returned tensors.
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, assert_never, final

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.sparse.csr import csr_row_ids

DensifyMode = Literal["auto", "dense", "sparse"]


def _safe_inv(x: Tensor) -> Tensor:
    """Elementwise ``1/x`` with 0 at non-positive entries.

    The shared safe-reciprocal idiom for degree-like (integer-valued,
    non-negative) tensors: ``clamp_min(1.0)`` keeps the discarded branch
    finite so ``torch.where`` never sees an inf.
    """
    return torch.where(x > 0, 1.0 / x.clamp_min(1.0), torch.zeros_like(x))


def _ra_weight(d: Tensor) -> Tensor:
    """RA weight ``1/d``, zero when ``d < 1``. Alias of `_safe_inv`
    (degrees are integer-valued, so ``> 0`` ⟺ ``≥ 1``)."""
    return _safe_inv(d)


def _aa_weight(d: Tensor) -> Tensor:
    """AA weight ``1/log(d)``, zero when ``d < 2`` (standard convention)."""
    return torch.where(d >= 2.0, 1.0 / torch.log(d.clamp_min(2.0)), torch.zeros_like(d))


_SIGNAL_WEIGHTS: dict[str, Callable[[Tensor], Tensor]] = {
    "1/d": _ra_weight,
    "1/log(d)": _aa_weight,
}
"""Weight-vector signals, by the formula a spec names them with.

The sole owner of "which function does this signal mean". Four call sites need
it and they must agree: `FeaturePrecompute.signal_weights` builds the on-G
vector, while the canonical corrections re-evaluate the same function at the
*edited* endpoint degrees (``corrections._aa_ra_delta_weights_at_uv``,
``walks._walk_adj_weighted_cache``, ``walks._weighted_k0_at_w``). Two of them
answering differently would subtract a weight the propagation never used --
a wrong feature, not a crash."""


def _signal_weight_fn(signal: str) -> Callable[[Tensor], Tensor]:
    """The weight function a signal names, as a function of degree.

    Raises rather than falling back, which is the point: the call sites this
    replaces each chose between the two with ``signal == "1/d" else AA``, so a
    signal added to the schema but not here would have been silently computed
    as Adamic-Adar -- a plausible number that no test would question.
    """
    fn = _SIGNAL_WEIGHTS.get(signal)
    if fn is None:
        raise ValueError(
            f"no weight vector for signal {signal!r}; implemented: {sorted(_SIGNAL_WEIGHTS)}."
        )
    return fn


def _compute_device() -> torch.device:
    """Compute device shared by the feature kernels: CUDA when available."""
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _matmul_rA(R: Tensor, A: Tensor) -> Tensor:
    """Compute ``R @ A`` for a dense ``(B, n)`` matrix ``R`` and a
    dense-or-sparse ``(n, n)`` matrix ``A``.

    Dispatches on ``A.layout``:

    - ``torch.strided`` (dense): direct ``R @ A`` via cuBLAS. Tensor
      cores fire (TF32 / fp32 mixed) and on small-but-dense graphs (DDI
      n=4267 density 11.7%, PubMed n=20k) this beats sparse-CSR by
      40×+ even with 8× more FLOPs.
    - ``torch.sparse_csr`` (sparse): uses the identity
      ``R @ A = (A^T @ R^T)^T``. Correct for both symmetric and
      asymmetric A — important since ``A_G`` is symmetric but
      ``P_G = D^{-1} A_G`` is generally not. Transposing a sparse CSR
      in PyTorch is O(1) (returns the equivalent CSC view).

      The dense operand is made contiguous before the product, and the
      copy is load-bearing: handed the strided ``R.t()`` view,
      ``torch.sparse.mm`` takes a path whose cost is flat in the chunk
      width and set by the nonzero count instead -- 2.6 s against 0.1 s
      at ogbl-ppa's 42M nonzeros and a 512-row chunk on an RTX 4090,
      33x at a 64-row chunk (2026-09-05).
      The contiguous form runs near memory bandwidth, and the two
      transposes around it move the chunk twice, which at a 5000-row
      chunk is tens of milliseconds against a product of hundreds.

    Which branch fires is decided once at ``FeaturePrecompute``
    construction by the ``densify_adj`` knob; this function only
    dispatches. At OGB scale (Collab / PPA / Citation2) the dense path
    is impossible and the constructor leaves A sparse-CSR.

    Post-condition: returned tensor is dense (``torch.strided``) and
    contiguous.
    """
    if A.layout == torch.strided:
        return (R @ A).contiguous()
    return torch.sparse.mm(A.t(), R.t().contiguous()).t().contiguous()


@final
@dataclass(frozen=True)
class _SpectralOperator:
    """A base-graph operator ``M``, as the facts every consumer needs of it.

    One entry per operator, read by the λ-max power iteration below, by the
    Chebyshev rescale window (``basis._resolve_lambda_range``), and by every
    propagation kernel (``propagation._BoundOperator``). Stating them here
    rather than in each is what keeps three readings of "what is D+A?" from
    disagreeing.

    ``apply(r, r_adj, deg)`` is ``r · M``, for a dense ``(B, n)`` block of row
    vectors ``r``, the adjacency product ``r_adj = r · A_G``, and the degree
    row ``deg``. ``r_adj`` arrives as an argument rather than being computed
    because the one place it is not a product is the one that matters: where
    ``r`` is a block of one-hot rows ``e_w``, ``r · A_G`` is rows of ``A_G``,
    which ``propagation._base_rows`` reaches by gather.

    ``psd`` picks the rescale window -- ``λ_min = 0`` for a PSD operator,
    ``−λ_max`` for a symmetric trace-zero one.

    ``adj_sign`` is the coefficient of ``A_G`` in ``M``, read only by the
    monomial recurrences: those build their first iterate ``e_w^T M`` by
    writing ``d(w)`` onto the gathered ``A_G`` rows in place rather than
    through `apply`, so they need the sign on its own
    (``propagation._add_at_seed``).

    Adding an operator means an entry here, producers in ``propagation``, and
    a ``factored._FAMILIES`` row for its canonical correction.
    """

    apply: Callable[[Tensor, Tensor, Float[Tensor, "1 n"]], Tensor]
    psd: bool
    adj_sign: float


def _apply_a(
    r: Float[Tensor, "B n"],
    r_adj: Float[Tensor, "B n"],
    deg: Float[Tensor, "1 n"],
) -> Float[Tensor, "B n"]:
    """``r · A_G`` — the unnormalized adjacency.

    The adjacency product is the whole operator, so ``r`` and ``deg`` go
    unread; the signature is uniform across the table, not per operator.
    """
    return r_adj


def _apply_q(
    r: Float[Tensor, "B n"],
    r_adj: Float[Tensor, "B n"],
    deg: Float[Tensor, "1 n"],
) -> Float[Tensor, "B n"]:
    """``r · (D_G + A_G)`` — the signless Laplacian ``Q = R R^T``, R the
    unsigned incidence, hence PSD.

    ``D_G`` is diagonal, so right-multiplying a row vector by it scales entry
    j by ``deg[j]``: an elementwise multiply, not a second product. The
    ``alpha=`` form keeps the whole step to that multiply plus one add.
    """
    return torch.add(r * deg, r_adj, alpha=1.0)


def _apply_lap(
    r: Float[Tensor, "B n"],
    r_adj: Float[Tensor, "B n"],
    deg: Float[Tensor, "1 n"],
) -> Float[Tensor, "B n"]:
    """``r · (D_G − A_G)`` — the combinatorial Laplacian ``L = B B^T``, B the
    signed incidence, hence PSD.

    Sign convention is ``D − A``: the adjacency term is subtracted, which is
    the only thing distinguishing this from `_apply_q`.
    """
    return torch.add(r * deg, r_adj, alpha=-1.0)


_OPERATORS: dict[str, _SpectralOperator] = {
    "A": _SpectralOperator(_apply_a, psd=False, adj_sign=1.0),
    "D+A": _SpectralOperator(_apply_q, psd=True, adj_sign=1.0),
    "D-A": _SpectralOperator(_apply_lap, psd=True, adj_sign=-1.0),
}
"""The operators the propagation and correction layers implement.

Not the same set as ``spec.OperatorName``, which also spells the P family --
those are coefficient tables over a shared ``P^m`` propagation rather than
operators iterated in their own right, so they have no entry here."""


def _spectral_operator(operator: str) -> _SpectralOperator:
    """Look up an operator, naming the implemented set when it is not one."""
    op = _OPERATORS.get(operator)
    if op is None:
        raise ValueError(f"unknown operator {operator!r}; implemented: {sorted(_OPERATORS)}.")
    return op


def _flat_csr_keys(adj_csr: Tensor) -> Tensor:
    """Flat ``row * n + col`` key array over all nnz of ``adj_csr``.

    Globally monotone given the within-row-sorted CSR invariant. O(nnz)
    time and memory — callers that query the same adjacency repeatedly
    should go through `FeaturePrecompute.csr_keys`, which caches
    the result per instance.
    """
    crow = adj_csr.crow_indices()
    cols = adj_csr.col_indices()
    n_nodes = crow.size(0) - 1
    return csr_row_ids(crow) * n_nodes + cols.to(torch.long)


def _is_edge_mask(
    adj_csr: Tensor,
    edges: Int[Tensor, "num_edges 2"],
    csr_keys: Tensor | None = None,
) -> Tensor:
    """Boolean mask: ``mask[i] = True`` iff ``(edges[i, 0], edges[i, 1]) ∈ E``.

    Vectorized via a flat (row × n + col) key + global searchsorted.
    Requires the within-row-sorted CSR invariant on ``adj_csr``; that
    invariant is enforced by `FeaturePrecompute` so any tensor
    produced through this codebase's sparse pipeline satisfies it.

    ``csr_keys``, if given, must be ``_flat_csr_keys(adj_csr)`` — pass
    `FeaturePrecompute.csr_keys` to avoid rebuilding the O(nnz)
    array on every call.

    Post-condition: returns a bool tensor of shape ``(num_edges,)`` on
    the device of ``adj_csr``'s indices.
    """
    crow = adj_csr.crow_indices()
    n_nodes = crow.size(0) - 1
    nnz = adj_csr.col_indices().size(0)
    if csr_keys is None:
        csr_keys = _flat_csr_keys(adj_csr)

    rows = edges[:, 0].to(torch.long).to(crow.device)
    targets = edges[:, 1].to(torch.long).to(crow.device)
    query_keys = rows * n_nodes + targets

    pos = torch.searchsorted(csr_keys, query_keys)
    in_range = pos < nnz
    mask = torch.zeros(edges.size(0), dtype=torch.bool, device=crow.device)
    if in_range.any():
        clamped_pos = pos.clamp_max(nnz - 1)
        mask[in_range] = csr_keys[clamped_pos[in_range]] == query_keys[in_range]
    return mask


def _csr_within_row_sorted_check(p_csr: Tensor) -> bool:
    """Return True iff every row of ``p_csr`` has ascending within-row cols.
    Used by ``FeaturePrecompute`` to fail loud on malformed adjacency inputs.

    The within-row-sorted invariant is required on the *input* adjacency
    ``adj_csr`` because `_is_edge_mask` (this module) flat-keys
    ``(row, col)`` and runs a single global ``searchsorted`` — that only
    returns correct answers when the key array is globally monotone, which
    requires sorted within-row cols. Standard
    ``adj.coalesce().to_sparse_csr()`` produces a sorted CSR.

    The check must cover every row: the documented producer of unsorted
    CSR (``torch.sparse.mm`` at k >= 2) scatters
    unsortedness anywhere, not in a prefix. O(nnz) elementwise work and
    one host sync, construction-time only.
    """
    crow = p_csr.crow_indices()
    cols = p_csr.col_indices()
    nnz = cols.size(0)
    if nnz < 2:
        return True
    # Each adjacent pair must ascend unless the second element starts a new
    # row. Offsets of empty trailing rows equal nnz and bound no pair.
    row_starts = crow[1:-1]
    row_starts = row_starts[row_starts < nnz]
    is_row_start = torch.zeros(nnz, dtype=torch.bool, device=cols.device)
    is_row_start[row_starts] = True
    return bool(torch.all((cols[1:] > cols[:-1]) | is_row_start[1:]).item())


@final
class FeaturePrecompute:
    """Cached graph statistics shared across all per-pair feature computations.

    Built once per epoch from the training adjacency. Subsequent per-pair
    feature computations look up cached values rather than recompute.

    Caches:
        - ``deg``, ``inv_deg``, ``inv_log_deg``: degrees and weights.
        - ``adj_csr``: CSR adjacency for witness-set lookups.
        - ``p1``: the row-stochastic random-walk matrix
          ``P_G = D^{-1} A_G``. Higher powers ``P_G^{k≥2}`` are computed
          on demand per-query via the source-deduplicated factored
          kernel in `.propagation`
          (``compute_p_endpoint_powers_on_g``).

    Lazy GPU caches (populated on first ``adj_gpu`` / ``p1_gpu`` call):
        - ``_adj_gpu``: sparse CSR-on-GPU copy of the training adjacency.
        - ``_p1_gpu``:  sparse CSR-on-GPU copy of ``P_G``.

    ``derived`` holds everything the modules *above* this one memoize per
    instance; see its comment in ``__init__``.

    Feature-compute paths dispatch on ``A.layout`` in
    `_matmul_rA`. By default ``adj_gpu`` and ``p1_gpu`` are
    densified at construction when ``n^2 * 4 < dense_threshold_bytes``
    (i.e., the dense ``(n, n)`` fp32 fits the budget). On small-dense
    graphs (DDI, PubMed) dense beats sparse-CSR by 40×+ via cuBLAS
    tensor cores. At OGB-Collab / -PPA / -Citation2 scale the dense
    representation is impossible; the sparse-CSR path is then used.

    ``densify_adj`` controls the choice:

    - ``"auto"`` (default): dense iff ``n^2 * 4 < dense_threshold_bytes``.
    - ``"dense"``: force dense (raises if dense doesn't fit the budget).
    - ``"sparse"``: force sparse-CSR.

    Input invariants (fail-loud at construction):
        - ``adj_csr`` is ``sparse_csr`` with within-row-sorted cols
          (required by `._is_edge_mask`'s flat-keyed searchsorted).
        - ``adj_csr.values()`` is float32 and elementwise 1.0 (unweighted).
        - No self-loops in ``cols[crow[i]:crow[i+1]]``.
        - ``crow.size(0) - 1 == num_nodes``.
    """

    def __init__(
        self,
        adj_csr: Tensor,
        num_nodes: int,
        densify_adj: DensifyMode = "auto",
        dense_threshold_bytes: int = 4_000_000_000,
    ):
        self._validate_adj_csr(adj_csr, num_nodes)
        self.adj_csr = adj_csr
        self.num_nodes = num_nodes
        self.densify_adj = densify_adj
        self.dense_threshold_bytes = dense_threshold_bytes
        # Resolve once at construction; downstream getters branch on this.
        self._densify = self._resolve_densify(num_nodes, densify_adj, dense_threshold_bytes)

        # Lazy GPU caches.
        self._adj_gpu: Tensor | None = None
        self._p1_gpu: Tensor | None = None
        self._witness_gpu: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self._cache_device: torch.device | None = None
        # Lazy flat-key cache for `_is_edge_mask` (adjacency is
        # immutable, so the keys never invalidate).
        self._csr_keys: Tensor | None = None
        # Single-entry memo for `is_edge`, see there.
        self._is_edge_memo: tuple[weakref.ref[Tensor], Tensor] | None = None
        # Quantities the modules above this one derive from the graph and
        # memoize per instance: ``propagation``'s iterated power stacks,
        # ``heuristics``' per-vertex triangle counts, and the λ-max estimates
        # below. Declared here rather than reached by ``setattr`` from those
        # modules, so the cache surface of a ``@final`` class is visible where
        # the class is. Each key carries whatever the entry depends on beyond
        # the graph -- compute device, signal, operator -- which is why the
        # device-change invalidation in ``_ensure_cache_device`` does not have
        # to touch this dict: a stale-device entry is unreachable by key.
        self.derived: dict[str, Any] = {}

        # Node degrees, and the two weight vectors derived from them. Built
        # through ``signal_weights`` so these attributes *are* its memo entries
        # rather than a second copy: the P matrix and the witness kernel want
        # them by name, every walk kernel wants them by signal formula, and the
        # two spellings must not be able to diverge.
        self.deg = self._compute_degrees(adj_csr, num_nodes)
        self.inv_deg = self.signal_weights("1/d")
        self.inv_log_deg = self.signal_weights("1/log(d)")

        # Build ``P_G`` only. Higher powers are computed on the fly
        # by the factored on-G kernels in `.propagation`.
        self.p1: Tensor = self._compute_p1(adj_csr, self.inv_deg, num_nodes)

    @staticmethod
    def _validate_adj_csr(adj_csr: Tensor, num_nodes: int) -> None:
        """Fail-loud guard on constructor inputs. See class docstring."""
        if adj_csr.layout != torch.sparse_csr:
            raise ValueError(
                f"adj_csr must be sparse_csr, got layout={adj_csr.layout}. "
                "Build via .to_sparse_csr() after .coalesce()."
            )
        crow = adj_csr.crow_indices()
        if crow.size(0) - 1 != num_nodes:
            raise ValueError(
                f"adj_csr has crow size {crow.size(0) - 1} but num_nodes={num_nodes}. "
                "These must match."
            )
        if not _csr_within_row_sorted_check(adj_csr):
            raise ValueError(
                "adj_csr violates the within-row-sorted CSR invariant. "
                "Restore by .coalesce() through COO before calling "
                ".to_sparse_csr()."
            )
        vals = adj_csr.values()
        if vals.dtype != torch.float32:
            raise ValueError(
                f"adj_csr.values() must be float32, got dtype={vals.dtype}. "
                "Cast with .to(torch.float32) before construction."
            )
        if vals.numel() > 0 and not bool(torch.all(vals == 1.0)):
            raise ValueError(
                "adj_csr.values() must be elementwise 1.0 (unweighted adjacency). "
                "A .coalesce() over duplicate edges sums values — deduplicate "
                "edges or rebuild values as torch.ones before .to_sparse_csr()."
            )
        cols = adj_csr.col_indices()
        rows = csr_row_ids(crow)
        if bool((rows == cols.to(torch.long)).any()):
            raise ValueError(
                "adj_csr contains self-loops (diagonal entries). The feature "
                "kernels assume a simple graph — strip the diagonal before "
                "construction."
            )

    def signal_weights(self, signal: str) -> Tensor:
        """Per-vertex on-G weight vector named by a spec's ``signal`` formula.

        ``"1/d"`` is the Resource-Allocation weight (zero at isolated
        vertices); ``"1/log(d)"`` the Adamic-Adar weight (zero below degree 2
        by the standard convention). `_SIGNAL_WEIGHTS` decides which, and
        the corrections re-evaluate that same function at the canonical-graph
        endpoint degrees.

        Memoized per signal: the vector is a function of the graph alone, and
        every kernel of the AA/RA family asks for it. Lives here rather than
        in ``heuristics`` so the correction kernels can reach it without a
        deferred import.
        """
        key = f"signal_weights/{signal}"
        cached = self.derived.get(key)
        if cached is None:
            cached = _signal_weight_fn(signal)(self.deg)
            self.derived[key] = cached
        return cached

    def csr_keys(self) -> Tensor:
        """Flat ``row * n + col`` keys of ``adj_csr`` for `_is_edge_mask`.

        Built once (O(nnz) time and memory, on ``adj_csr``'s device) and
        cached — `_canonical_delta` runs once per feature kernel per
        batch, and rebuilding the key array each time dominated its cost
        at OGB scale.
        """
        if self._csr_keys is None:
            self._csr_keys = _flat_csr_keys(self.adj_csr)
        return self._csr_keys

    def is_edge(self, edges: Int[Tensor, "num_edges 2"]) -> Tensor:
        """Memoized ``(edges[i, 0], edges[i, 1]) ∈ E_G`` mask.

        One feature-assembly pass evaluates this for the same ``edges``
        object once per kernel -- ten times over for every shipped recipe,
        since `.canonical._canonical_delta` is the entry point of both
        the factored correction setup and the endpoint-degree helper. The
        answer is a function of ``adj_csr`` (immutable by construction) and
        the query set, so the repeats are the identical searchsorted over
        the identical inputs.

        The memo holds one entry, which is what a pass needs: every kernel
        in it receives the same ``edges``, and a chunked pass replaces the
        entry per chunk rather than accumulating. Keyed by object identity
        through a ``weakref``, so a collected tensor whose address gets
        reused cannot match -- ``ref()`` returns ``None`` and the ``is``
        fails. The cached mask is one byte per query.

        Precondition, and the reason identity is a sound key here: the
        pipeline treats query tensors as immutable. Mutating ``edges`` in
        place between calls would be read as the same query set.
        """
        if self._is_edge_memo is not None:
            ref, mask = self._is_edge_memo
            if ref() is edges:
                return mask
        mask = _is_edge_mask(self.adj_csr, edges, csr_keys=self.csr_keys())
        self._is_edge_memo = (weakref.ref(edges), mask)
        return mask

    def adj_gpu(self, device: torch.device) -> Tensor:
        """Return the training adjacency on ``device``.

        Layout is dense (``torch.strided``) when ``self._densify`` is True
        and sparse-CSR otherwise; the choice is fixed at construction by
        the ``densify_adj`` knob. Consumers go through `_matmul_rA`
        which dispatches on layout. Lazily materialized and cached.

        Post-condition: float32, on ``device``, layout per ``self._densify``.
        """
        self._ensure_cache_device(device)
        if self._adj_gpu is None:
            adj = self.adj_csr.to(device).to(torch.float32)
            if self._densify:
                adj = adj.to_dense()
            self._adj_gpu = adj
        return self._adj_gpu

    def p1_gpu(self, device: torch.device) -> Tensor:
        """Return ``P_G = D^{-1} A_G`` on ``device``.

        Layout is dense or sparse-CSR per ``self._densify`` — same rule
        and rationale as `adj_gpu`.

        Post-condition: float32, on ``device``, layout per ``self._densify``.
        """
        self._ensure_cache_device(device)
        if self._p1_gpu is None:
            p1 = self.p1
            p1_csr = p1 if p1.is_sparse_csr else p1.to_sparse_csr()
            p1_gpu = p1_csr.to(device).to(torch.float32)
            if self._densify:
                p1_gpu = p1_gpu.to_dense()
            self._p1_gpu = p1_gpu
        return self._p1_gpu

    def witness_inputs(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """CSR adjacency plus fp32 ``(deg, inv_deg, inv_log_deg)`` on ``device``.

        The witness-set kernel (``heuristics.compute_heur``) runs once per
        training batch; without this cache it re-uploaded the full CSR
        (hundreds of MB at OGB scale) and three degree vectors per call.
        Kept CSR regardless of ``densify_adj`` — ``adjoverlap`` consumes
        CSR indices directly. Lazily cached, invalidated on device change
        alongside the other GPU caches.
        """
        self._ensure_cache_device(device)
        if self._witness_gpu is None:
            self._witness_gpu = (
                self.adj_csr.to(device),
                self.deg.to(device).to(torch.float32),
                self.inv_deg.to(device).to(torch.float32),
                self.inv_log_deg.to(device).to(torch.float32),
            )
        return self._witness_gpu

    def _ensure_cache_device(self, device: torch.device) -> None:
        """Invalidate GPU caches if a different device is requested.

        The requested device is index-normalized before comparison —
        ``torch.device('cuda')`` and ``torch.device('cuda:0')`` compare
        unequal as objects, and alternating callers would otherwise
        thrash-invalidate the caches on every call.
        """
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self._cache_device is None:
            self._cache_device = device
            return
        if self._cache_device != device:
            self._adj_gpu = None
            self._p1_gpu = None
            self._witness_gpu = None
            self._cache_device = device

    def adjacency_spectral_radius(self) -> float:
        r"""$\lambda_{\max}(A_G)$, the Perron root of the adjacency, which the
        Katz weights are spelled against (`spec.KatzCombine`).

        Lanczos in float64 from the all-ones start (scipy's ``eigsh``, largest
        algebraic), so every machine computes the same number to its
        tolerance; a graph too small for Lanczos takes the dense spectrum.
        Not `estimate_lambda_max`, whose power iteration is padded as a
        margin for a Chebyshev rescale and is no estimate of the radius
        itself. Memoized in `derived`.
        """
        cache_key = "adjacency_spectral_radius"
        cached = self.derived.get(cache_key)
        if cached is not None:
            return cached
        import numpy as np
        import scipy.sparse
        import scipy.sparse.linalg

        n = self.num_nodes
        csr = self.adj_csr
        matrix = scipy.sparse.csr_matrix(
            (
                np.ones(csr.col_indices().numel(), dtype=np.float64),
                csr.col_indices().cpu().numpy(),
                csr.crow_indices().cpu().numpy(),
            ),
            shape=(n, n),
        )
        radius = (
            float(np.linalg.eigvalsh(matrix.toarray())[-1])
            if n <= 64
            else float(
                scipy.sparse.linalg.eigsh(
                    matrix, k=1, which="LA", v0=np.ones(n), tol=1e-12, return_eigenvectors=False
                )[0]
            )
        )
        self.derived[cache_key] = radius
        return radius

    def estimate_lambda_max(
        self,
        operator: str,
        n_iter: int = 20,
        pad: float = 1.05,
    ) -> float:
        """Power-iteration estimate of the largest-magnitude eigenvalue.

        Needed for the Chebyshev basis swap (Option A in
        ``pe_theory.typ``). The downstream consumer
        chooses one of two rescale conventions depending on the
        operator's spectral structure:

        - **PSD operators** (``D+A`` is the signless Laplacian
          ``Q = R R^T``, R the unsigned incidence; ``D-A`` is the
          combinatorial Laplacian ``L = B B^T``, B the signed
          incidence — both always PSD): the rescale is
          ``\\tilde M = 2 M / λ_max − I`` mapping ``[0, λ_max] → [-1, 1]``.
          The Chebyshev recurrence ``T_{k+1}(\\tilde M) = 2 \\tilde M T_k − T_{k-1}``
          is bounded on the target interval.

        - **Symmetric trace-zero operators** (``A`` is the unnormalized
          adjacency, with ``σ(A) ⊆ [λ_min(A), λ_max(A)]`` where
          ``λ_min(A) ≤ 0``): the appropriate rescale is
          ``\\tilde A = A / λ_max`` (no shift), mapping
          ``[-λ_max, λ_max] → [-1, 1]`` (conservative for non-bipartite
          graphs; the actual ``λ_min(A)`` typically sits inside
          ``[-λ_max, 0]`` with slack).

        Both rescales are built from this single ``λ_max`` estimate plus
        a ``λ_min`` setting chosen at the consumer side — see
        `basis._resolve_lambda_range`. ``P`` is not exposed
        here because ``λ_max(P) = 1`` by Perron-Frobenius (free, no
        iteration needed).

        Chebyshev polynomials grow super-exponentially outside ``[-1, 1]``,
        so a tiny over-estimate (``pad``) is safer than a tight or
        under-estimate. The doc-recommended pad is ``1.05``. The
        per-query canonical-graph edit shifts ``λ_max`` by at most
        ``‖perturbation‖_op`` (Weyl): 1 for the rank-2 edit on ``A``,
        2 for the rank-1 edit on ``D+A`` (``q = e_u + e_v``,
        ``‖q‖² = 2``), and 2 for the rank-1 edit on ``D-A``
        (signed ``q = e_u − e_v``, also ``‖q‖² = 2``). For PubMed
        (``λ_max(A) ≈ 21``, ``λ_max(D+A) ≈ 147``) and OGB-scale graphs
        the 5% pad covers this with slack; at Planetoid
        scale (``λ_max ≲ 30``) the pad-margin can be tighter than the
        Weyl bound — bump ``pad`` to ``1.10`` or use the adaptive form
        ``pad = max(1.05, 1 + W/λ_max)`` if running at that scale with
        high K.

        Cached in `derived` per (operator, n_iter, pad) — subsequent
        calls with the same key return the cached value.
        """
        op = _spectral_operator(operator)
        cache_key = f"lambda_max/{operator}/n{n_iter}/p{pad}"
        cached = self.derived.get(cache_key)
        if cached is not None:
            return cached

        device = _compute_device()
        n = self.num_nodes
        adj = self.adj_gpu(device)
        deg = self.deg.to(device).to(torch.float32).unsqueeze(0)

        # Power iteration on a random unit vector. ``_matmul_rA(r, adj)``
        # expects a (B, n) row-vector; we use B = 1. A local generator keeps
        # the estimate deterministic without reseeding the global RNG stream.
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        r = torch.randn((1, n), dtype=torch.float32, device=device, generator=gen)
        r = r / r.norm().clamp_min(1e-8)
        last_norm = 0.0
        for _ in range(n_iter):
            r_next = op.apply(r, _matmul_rA(r, adj), deg)
            last_norm = float(r_next.norm().item())
            r = r_next / max(last_norm, 1e-8)
        lambda_max = last_norm * float(pad)
        self.derived[cache_key] = lambda_max
        return lambda_max

    @staticmethod
    def _resolve_densify(n: int, mode: DensifyMode, threshold_bytes: int) -> bool:
        """Decide whether the ``adj_gpu`` / ``p1_gpu`` caches densify.

        ``"auto"`` is dense iff ``n^2 * 4 < threshold_bytes`` (the dense
        ``(n, n)`` fp32 fits the budget). ``"dense"`` forces dense and
        raises if the budget is exceeded (sanity guard against silent
        OOM on graphs where dense would not fit). ``"sparse"`` forces
        sparse-CSR.
        """
        dense_bytes = n * n * 4
        match mode:
            case "sparse":
                return False
            case "dense":
                if dense_bytes > threshold_bytes:
                    raise ValueError(
                        f"densify_adj='dense' requested but dense (n, n) fp32 is "
                        f"{dense_bytes / 1024**3:.2f} GiB, exceeds threshold "
                        f"{threshold_bytes / 1024**3:.2f} GiB. Use 'auto' or 'sparse', "
                        f"or raise dense_threshold_bytes."
                    )
                return True
            case "auto":
                return dense_bytes < threshold_bytes
            case unreachable:
                assert_never(unreachable)

    @staticmethod
    def _compute_degrees(adj_csr: Tensor, num_nodes: int) -> Tensor:
        """Compute node degrees from the CSR adjacency."""
        row_ptr = adj_csr.crow_indices()
        deg = (row_ptr[1:] - row_ptr[:-1]).to(torch.float32)
        assert deg.size(0) == num_nodes, f"degree count {deg.size(0)} != num_nodes {num_nodes}"
        return deg

    @staticmethod
    def _compute_p1(
        adj_csr: Tensor,
        inv_deg: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Build ``P_G = D^{-1} A_G`` as a sparse-CSR tensor.

        ``P_G^k`` for ``k ≥ 2`` is not cached — kernels that need higher
        powers propagate per-query via the source-deduplicated factored
        path in `.propagation` (``compute_p_endpoint_powers_on_g``).
        See the module docstring for the motivation.
        """
        adj_coo = adj_csr.to_sparse_coo()
        idx = adj_coo.indices()
        vals = adj_coo.values()
        scaled_vals = vals * inv_deg[idx[0]]
        return (
            torch.sparse_coo_tensor(idx, scaled_vals.to(torch.float32), (num_nodes, num_nodes))
            .coalesce()
            .to_sparse_csr()
        )
