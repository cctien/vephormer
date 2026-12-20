"""Polynomial-basis scalars and the Chebyshev rescale window.

The leaf layer of the factored feature path: pure functions of numbers, with no
tensor propagation and no per-query state. Everything above imports downward
into here and nothing here imports back.
"""

from collections.abc import Callable
from typing import assert_never

import torch
from loguru import logger
from torch import Tensor

from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _spectral_operator,
)
from vephormer.link_prediction.features.spec import BasisName, PostName


def _chebyshev_coeffs_in_monomial(
    k_max: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Lower-triangular ``(K+1, K+1)`` matrix ``C`` such that
    ``T_k(x) = Σ_m C[k, m] x^m`` (Chebyshev T_k expanded in monomials).

    Built via the standard three-term recurrence in coefficient space:
    ``T_0 = [1]``, ``T_1 = [0, 1]``, ``T_{k+1} = 2 x T_k - T_{k-1}``.
    All entries are integers (signed); we return float64 to keep the
    downstream basis-change matmul exact up to fp64 precision.

    The recurrence runs on the host and the result moves once: it is
    ``O(k_max)`` dependent steps on a matrix small enough that each would
    otherwise be a device launch waiting on the one before it.
    """
    k_plus_1 = k_max + 1
    C = torch.zeros((k_plus_1, k_plus_1), dtype=dtype)
    if k_plus_1 >= 1:
        C[0, 0] = 1.0
    if k_plus_1 >= 2:
        C[1, 1] = 1.0
    for k in range(2, k_plus_1):
        # T_{k} = 2 * (shift-up of T_{k-1}) - T_{k-2}.
        C[k, 1:] = 2.0 * C[k - 1, :-1]
        C[k] = C[k] - C[k - 2]
    return C.to(device)


def _signed_log1p(x: Tensor) -> Tensor:
    """Signed log1p: ``sign(x) · log1p(|x|)``. Used by the Chebyshev
    feature kernels because Chebyshev moments can be negative
    (``T_k(λ) ∈ [-1, 1]``), unlike monomial walk counts."""
    return torch.sign(x) * torch.log1p(x.abs())


def _log1p_pos(x: Tensor) -> Tensor:
    """``log1p`` with a non-negativity clamp. Monomial walk counts are
    non-negative on the canonical graph, but float32 underflow at
    extreme MINUS edge queries (deg-1 endpoints) can produce tiny
    negative values; clamp before compressing."""
    return torch.log1p(x.clamp_min(0.0))


def _basis_log1p(basis: BasisName) -> Callable[[Tensor], Tensor]:
    """Per-basis readout compression for the factored consumer kernels.

    The two differ because ``log1p`` is undefined on the negative moments
    Chebyshev produces.
    """
    match basis:
        case BasisName.MONOMIAL:
            return _log1p_pos  # non-negative walk counts on the canonical graph
        case BasisName.CHEBYSHEV:
            return _signed_log1p  # T_k oscillates in [-1, 1]
        case unreachable:
            assert_never(unreachable)


def apply_post(x: Tensor, post: PostName, n: int, *, signed: bool) -> Tensor:
    """A column read through its ``post``, ``n`` the vertex count ``log1p_n``
    scales by.

    ``signed`` reads a log-compressing post as its odd extension
    ``sign(x) f(|x|)``, what a Chebyshev column takes since ``T_k`` oscillates,
    and which coincides with the post on non-negative ``x``. Unsigned, the
    argument is clamped at zero, since a walk entry is non-negative and only
    rounding takes it below.
    """
    match post:
        case PostName.NONE:
            return x
        case PostName.LOG1P:
            return _signed_log1p(x) if signed else torch.log1p(x.clamp_min(0.0))
        case PostName.LOG1P_N:
            return (
                torch.sign(x) * torch.log1p(n * x.abs())
                if signed
                else torch.log1p(n * x.clamp_min(0.0))
            )
        case PostName.LOG1P_ABS:
            return torch.log1p(x.abs())
        case unreachable:
            assert_never(unreachable)


def _chebyshev_rescale(lambda_max: float, lambda_min: float) -> tuple[float, float]:
    """Rescale constants ``(t, s)`` with ``t = 2 / (λ_max − λ_min)`` and
    ``s = (λ_max + λ_min) / (λ_max − λ_min)``, mapping
    ``σ(M) ⊆ [λ_min, λ_max]`` onto ``[-1, 1]`` via
    ``\\tilde M = t · M − s · I``. For the PSD convention
    ``λ_min = 0`` this reduces to ``t = 2/λ_max, s = 1``."""
    D = lambda_max - lambda_min
    if D <= 0:
        raise ValueError(
            f"lambda_max - lambda_min must be positive; got "
            f"lambda_max={lambda_max}, lambda_min={lambda_min}"
        )
    return 2.0 / D, (lambda_max + lambda_min) / D


def _resolve_lambda_range(
    pre: FeaturePrecompute,
    operator: str,
    lambda_max: float | None = None,
    lambda_min: float | None = None,
) -> tuple[float, float]:
    """Resolve ``(lambda_max, lambda_min)`` for an operator's Chebyshev rescale.

    ``lambda_max`` defaults to the power-iteration estimate of
    `FeaturePrecompute.estimate_lambda_max` — see its docstring
    for the operator taxonomy and the canonical-graph Weyl-bound
    caveat. ``lambda_min`` defaults off the operator's ``psd`` flag in
    ``precompute._OPERATORS``: ``0`` for a PSD operator, ``-lambda_max``
    for a symmetric trace-zero one. The user can override both with
    explicit values (e.g. estimate ``lambda_min`` via a deflated power
    iteration for tighter rescaling).
    """
    op = _spectral_operator(operator)
    if lambda_max is None:
        lambda_max = pre.estimate_lambda_max(operator)
    if lambda_min is None:
        lambda_min = 0.0 if op.psd else -float(lambda_max)
    # Sanity check on the non-PSD operators, whose spectrum extends below 0.
    # A user override of lambda_min ≥ 0 for one of them applies the PSD
    # rescale to a non-PSD operator, putting σ(\tilde M) outside [-1, 1] on
    # the negative end and causing T_k to grow exponentially. Warn loudly.
    if not op.psd and float(lambda_min) > -float(lambda_max) * 0.05:
        logger.warning(
            f"Chebyshev rescale on operator {operator!r} with "
            f"lambda_min={lambda_min:.3f} and lambda_max={lambda_max:.3f}: that "
            "operator is not PSD, so σ(M) typically extends to ~−lambda_max, not "
            "0. Using lambda_min close to 0 (or positive) will put part of σ(M) "
            "outside the rescaled [-1, 1] window, causing T_k to blow up "
            "exponentially. Recommended: pass lambda_min=-lambda_max (the "
            "function default if lambda_min is left None)."
        )
    return float(lambda_max), float(lambda_min)
