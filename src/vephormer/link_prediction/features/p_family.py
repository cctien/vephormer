"""The P-power-family kernels: lazy-walk and raw-P readouts off one shared tensor.

Owns the kernels of the operators in `spec.P_POWER_FAMILY` — coefficient
tables over the shared raw ``P^m`` endpoint-power tensor (returned by
`corrections._endpoint_power_entries`). For the lazy walk ``(I+P)/2``:
the Levi self-return readouts at the candidate edge-node
(``compute_walk_lazyp_esuminvdeg_esumhalf_from_p`` and its Chebyshev sibling
``compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p``) and at endpoint vertices
(``compute_walk_lazyp_w_w_from_p`` / ``compute_walk_lazyp_w_w_cheb_from_p``).
For raw ``P``: the self-return readouts (``compute_walk_p_w_w_from_p`` /
``compute_walk_p_esumhalf_esumhalf_from_p``) — classical RWPE on the canonical graph —
and the directed Levi walk's edge return (``compute_walk_p_vinvdeg_u_from_p``).
All of these are TEI by canonicalization to ``G^c`` (PLUS or MINUS) via the
helpers in `.canonical`; every kernel consumes the pre-built tensor, so
callers share one propagation across V- and E-token features in the same
batch.

Depth here is ``k``, the exponent of whichever operator the spec names, as
everywhere else in the kernels. One power of the lazy operator is two Levi
steps, so dim ``k`` reads Levi depth ``2k``; that conversion is the reader's,
and belongs to nothing in this module (see `spec.ExponentRange`).
The theory documents index the lazy stack with ``j`` where they set it beside
the raw-``P`` one -- there both stacks are live at once and the two letters are
the comparison; a kernel carries one operator and needs one letter.
"""

import torch
from vephormer_layers.polynomials import lazy_binomial_coeffs
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.features.basis import _chebyshev_coeffs_in_monomial
from vephormer.link_prediction.features.canonical import (
    Canonical,
    _endpoint_degrees,
)
from vephormer.link_prediction.features.precompute import FeaturePrecompute, _safe_inv


def _empty_or_checked(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"], width: int, needs: int
) -> Float[Tensor, "num_edges 0"] | None:
    """The disabled-block result when the readout emits no column, else ``None``.

    ``width`` is a column count and ``needs`` a polynomial degree. The two
    coincide on the V-token diagonals, which emit one column per degree they
    reach, and separate on the E-token quadratic forms, where the ``k_min``
    offset drops leading columns without lowering the degree the contraction
    reads. One name for both would let either be passed where the other was
    meant, and the ``needs`` end of that fails as a too-narrow feature block
    rather than as a shape error.
    """
    if width == 0:
        return torch.zeros(
            (p_endpoint_powers.size(0), 0), dtype=torch.float32, device=p_endpoint_powers.device
        )
    available = p_endpoint_powers.size(1) - 1
    assert available >= needs, (
        f"p_endpoint_powers too shallow: holds P^0 through P^{available} but this "
        f"{width}-column readout needs P^{needs}. Size the shared tensor by the "
        "deepest P-family consumer (tokenize does)."
    )
    return None


def compute_walk_lazyp_w_w_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    endpoint: int,
    k_max: int = 4,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — diagonal entry of (Levi-with-P V-block)^k at the V-token.* ``w^T ((I+P)/2)^k w``.

    The V-token lazy self-return, computed from a pre-computed
    P-endpoint-power tensor.

        (P_L^{2k})_{ww} = (1/2^k) Σ_{m=0}^{k} C(k, m) ((P^c_G)^m)_{ww}

    ``p_endpoint_powers[i, m, a, a]`` gives ``((P^c_G)^m)_{p_a, p_a}``.
    Returns ``k_max`` dims per edge. ``k_max = 0`` returns a 0-dim
    feature tensor (block fully disabled).
    """
    assert k_max >= 0
    assert endpoint in (0, 1)
    empty = _empty_or_checked(p_endpoint_powers, width=k_max, needs=k_max)
    if empty is not None:
        return empty
    device = p_endpoint_powers.device
    # One contraction against the binomial matrix rather than a term-by-term
    # accumulation per k -- the same structure the Chebyshev sibling
    # (`compute_walk_lazyp_w_w_cheb_from_p`) already uses for its basis
    # change. At the shipped PubMed depth (k_max = 10) that is 66 elementwise
    # passes over a (B,) column collapsed into one skinny GEMM: measured
    # 0.587 -> 0.022 ms at B = 200k on a 4090, with the matmul the *more*
    # accurate of the two (see `vephormer_layers.polynomials.lazy_binomial_coeffs`).
    coeffs = lazy_binomial_coeffs(k_max, device=device)
    return p_endpoint_powers[:, : k_max + 1, endpoint, endpoint] @ coeffs.t()


def compute_walk_p_w_w_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    endpoint: int,
    k_max: int = 4,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — diagonal entry of (P^c)^k at the V-token.* ``w^T P^k w``.

    Classical RWPE on the canonical graph: the return probabilities
    ``((P^c_G)^k)_{ww}`` for k in [1, k_max], read straight off the shared
    endpoint tensor.

    The same tensor its lazy sibling reads, minus the binomial contraction --
    `compute_walk_lazyp_w_w_from_p` is exactly this slice (with the
    ``k = 0`` column) times `lazy_binomial_coeffs`. That map is
    triangular with non-zero diagonal ``2^-k``, so the two stacks span the same
    space up to the constant ``(P^0)_{ww} = 1`` while being different features;
    which one a model does more with is the question the pair exists to ask.

    Entries are probabilities, so the block is bounded in ``[0, 1]`` and takes
    ``post="none"``.
    """
    assert k_max >= 0
    assert endpoint in (0, 1)
    empty = _empty_or_checked(p_endpoint_powers, width=k_max, needs=k_max)
    if empty is not None:
        return empty
    return p_endpoint_powers[:, 1 : k_max + 1, endpoint, endpoint].contiguous()


def compute_walk_p_esumhalf_esumhalf_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    k_max: int = 4,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — quadratic form on the endpoint mean.* ``((u+v)/2)^T P^k (u+v)/2``.

    ``((e_u + e_v)/2)^T (P^c_G)^k (e_u + e_v)/2``, the mean of the four
    endpoint entries of ``(P^c)^k``, for k in [1, k_max]. Summing over both
    orderings is what makes an asymmetric operator admissible here, where the
    ``u^T P^k v`` pair readout is not (``spec._check_vocabulary`` rejects it);
    the mean is the frame vocabulary's spelling of the edge token's own
    vector, the same one its sketched twin reads.

    The lazy E-token cell is a different bilinear readout: it uses the lazy
    operator and an inverse-degree-weighted endpoint signal. Its exponent
    ``k`` corresponds to Levi depth ``2(k+1)``. Both labels state the
    base-graph formula literally; neither kernel shifts the configured exponent.

    A mean of four entries of ``[0, 1]``, so bounded in ``[0, 1]`` and
    ``post="none"``.
    """
    assert k_max >= 0
    empty = _empty_or_checked(p_endpoint_powers, width=k_max, needs=k_max)
    if empty is not None:
        return empty
    return 0.25 * p_endpoint_powers[:, 1 : k_max + 1, :, :].sum(dim=(2, 3)).contiguous()


def compute_walk_p_vinvdeg_u_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 4,
    k_min: int = 1,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """*Matrix-entry readout — the directed Levi walk's edge self-return.* ``u^T P^k v/d_v``.

    ``((P^c)^k)_{uv} / d^c_v`` for k in [k_min, k_max]: the off-diagonal entry
    between the endpoints, weighted by the far endpoint's inverse degree on
    the canonical graph. It is the self-return of the oriented edge node
    ``u -> v`` on the directed Levi graph at Levi depth ``2(k+1)``, the walk
    from one endpoint to the other one step short, closed by re-choosing the
    edge; by reversibility of ``P^c`` it equals ``((P^c)^k)_{vu} / d^c_u``,
    so the undirected edge has one value. Where the quadratic form on the
    endpoint mean folds the two diagonals into the sum, this reads the one
    entry that is new at the edge. Zero at ``k = 0``.

    Through ``post="log1p_n"``, ``log(1 + n x)``: the entry is of order
    ``1/n`` on a graph of ``n`` vertices, as the endpoint entries are.
    """
    assert k_max >= 0
    k_out = k_max - k_min + 1
    empty = _empty_or_checked(p_endpoint_powers, width=k_out, needs=k_max)
    if empty is not None:
        return empty
    _, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    entries = p_endpoint_powers[:, k_min : k_max + 1, 0, 1]
    value = entries * _safe_inv(d_v).to(entries.device)[:, None]
    return torch.log1p(pre.num_nodes * value.clamp_min(0.0)).contiguous()


def compute_walk_lazyp_esuminvdeg_esumhalf_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 4,
    k_min: int = 1,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """*Matrix-entry readout — Levi e-node self-return, read off the shared P-powers.* ``((u+v)/2)^T ((I+P)/2)^k (u+v)/d``.

    The readout its label states, literally::

        s^T ((I+P)/2)^k (D^-1 s / 2)   for k in [k_min, k_max],  s = e_u + e_v

    which is the Levi edge-node self-return ``(P_L^{2(k+1)})_{e_uv, e_uv}``.
    The signal carries ``D^-1`` for the vertex-to-edge step; the sensor
    carries ``1/2`` for leaving the edge node. The commuted scalar in the
    implementation does not change those vector definitions. Exponent ``k``
    is the lazy operator's power, distinct from the derived Levi depth.

    ``p_endpoint_powers[i, m, a, b]`` gives ``((P^c_G)^m)_{p_a, p_b}``, so the
    binomial expansion of ``(I+P)^k`` over raw powers is a contraction; the
    ``2^-(k+1)`` scale is folded into the same coefficient matrix.
    """
    assert k_max >= 0
    k_out = k_max - k_min + 1
    empty = _empty_or_checked(p_endpoint_powers, width=k_out, needs=k_max)
    if empty is not None:
        return empty
    device = p_endpoint_powers.device
    d_u, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    inv_d = _safe_inv(torch.stack([d_u, d_v], dim=1).to(device))

    # Contract the two endpoint axes against 1/d^c first, then the depth axis
    # against the binomial matrix -- the degree weighting does not depend on
    # k, so doing it once collapses the readout into a (B, k) reduction plus
    # one skinny GEMM, and the widest temporary is (B, k, 2) rather than
    # (B, k, 2, 2). Row k of the matrix is ``C(k, m) / 2^(k+1)``, which is
    # ``((I+P)/2)^k / 2`` expanded over ``P^m`` -- the ``/2`` of the signal.
    coeffs = lazy_binomial_coeffs(k_max + 1, degree_shift=1, device=device)
    weighted = (p_endpoint_powers[:, : k_max + 1, :, :].sum(dim=2) * inv_d[:, None, :]).sum(dim=2)
    out = weighted @ coeffs.t()
    return out[:, k_min:].contiguous()


def compute_walk_lazyp_w_w_cheb_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    endpoint: int,
    k_max: int = 4,
) -> Float[Tensor, "num_edges k_max"]:
    """*Matrix-entry readout — diagonal entry of T_k(P) at the V-token.* ``w^T T_k(P) w`` (the lazy-walk cell, Chebyshev basis).

    Chebyshev-basis swap of `compute_walk_lazyp_w_w_from_p`. Per
    ``pe_theory.typ``, the natural Chebyshev
    operator on ½(I+P) ∈ [0,1] is P ∈ [-1,1] via the affine rescale
    ``2x − 1``. So the basis swap is
    ``((I+P)/2)^k_{ww} → T_k(P)_{ww}`` — same polynomial space, same
    canonical-graph TEI (P^c entries are already in
    ``p_endpoint_powers``), different basis. No rescale is needed since
    ``σ(P) ⊆ [-1, 1]`` exactly.

    Output: ``k_max`` dims per edge, with feature k giving
    ``T_k(P^c)_{ww}``. Values are bounded in ``[-1, 1]`` regardless of
    k (Chebyshev T_k is bounded on its principal interval). Signed-log1p
    in the consuming standardization layer absorbs the sign.
    """
    assert k_max >= 0
    assert endpoint in (0, 1)
    empty = _empty_or_checked(p_endpoint_powers, width=k_max, needs=k_max)
    if empty is not None:
        return empty
    device = p_endpoint_powers.device

    # (k_max + 1, k_max + 1) Chebyshev coefficient matrix kept in fp64.
    # The basis change C[k, m] has entries growing as 2^(k-1); the
    # sum cancels to |T_k| ≤ 1 and so eats ~0.3·k decimal digits of
    # precision. fp32 craters past k≈15; fp64 stays clean past k≈40.
    C = _chebyshev_coeffs_in_monomial(k_max, device=device)  # fp64 default

    # P^m endpoint diagonal at the chosen endpoint: (n_edges, k_max + 1).
    diag_endpoint = p_endpoint_powers[:, : k_max + 1, endpoint, endpoint]
    # T_k(P)_{ww} = Σ_m C[k, m] · (P^m)_{ww}. Shape: (n_edges, k_max + 1).
    cheb = (diag_endpoint.to(torch.float64) @ C.t()).to(torch.float32)
    return cheb[:, 1:].contiguous()


def compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p(
    p_endpoint_powers: Float[Tensor, "num_edges kcache_plus_1 2 2"],
    edges: Int[Tensor, "num_edges 2"],
    pre: FeaturePrecompute,
    k_max: int = 4,
    k_min: int = 1,
    canonical: Canonical = Canonical.PLUS,
) -> Float[Tensor, "num_edges k_out"]:
    """*Matrix-entry readout, Chebyshev basis.* ``((u+v)/2)^T T_k(P) (u+v)/d``.

    Chebyshev sibling of `compute_walk_lazyp_esuminvdeg_esumhalf_from_p`:
    same signal and sensor, ``M^k`` swapped for ``T_k`` of the rescaled operator.
    The exact rescale ``2x - 1`` carries ``(I+P)/2`` onto ``P``, so the
    polynomial is ``T_k(P^c)`` with no lambda-max estimate::

        s^T T_k(P^c) (D^-1 s / 2)   for k in [k_min, k_max]

    Values can be negative for k >= 2 (Chebyshev oscillates), so the consuming
    standardization uses signed-log1p.
    """
    assert k_max >= 0
    k_out = k_max - k_min + 1
    empty = _empty_or_checked(p_endpoint_powers, width=k_out, needs=k_max)
    if empty is not None:
        return empty
    device = p_endpoint_powers.device
    d_u, d_v, _ = _endpoint_degrees(pre, edges, canonical)
    inv_d = _safe_inv(torch.stack([d_u, d_v], dim=1).to(device))

    # fp64 for the basis change: |C[k, m]| grows like 2^(k-1) and cancels down
    # to |T_k| <= 1, eating ~0.3k decimal digits. fp32 craters past k ~ 15.
    C = _chebyshev_coeffs_in_monomial(k_max, device=device)
    pow_slice = p_endpoint_powers[:, : k_max + 1, :, :].to(torch.float64)
    t_cheb = torch.einsum("bmac,km->bkac", pow_slice, C).to(torch.float32)
    out = 0.5 * (t_cheb * inv_d[:, None, None, :]).sum(dim=(2, 3))
    return out[:, k_min:].contiguous()
