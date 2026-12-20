"""Polynomial coefficient tables, built on the host and moved once."""

import math

import torch
from torch import Tensor


def lazy_binomial_coeffs(
    k_max: int,
    degree_shift: int = 0,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Coefficients expanding the lazy operator's powers in raw ``P^m``:
    ``((I + P)/2)^k = Σ_m C(k, m) P^m / 2^k``.

    ``k`` is the lazy exponent the spec asks for and ``m`` the raw-``P``
    exponent it expands over.

    Returns the ``(k_max, k_max + 1 - degree_shift)`` matrix whose row
    ``k - 1`` holds ``C(k - degree_shift, m) / 2^k``, so a readout stack for
    ``k in [1, k_max]`` is one contraction against it. ``degree_shift`` is the
    only axis on which the two lazy-walk readouts differ: the V-token
    diagonal reads degree ``k`` (shift 0), while the E-token quadratic form
    reads degree ``k - 1`` (shift 1) with the ``2^-k`` scale unchanged.

    fp32, where a Chebyshev-in-monomial table would need fp64, and the difference is
    conditioning rather than oversight. Chebyshev's
    ``|C[k, m]|`` grows like ``2^(k-1)`` and cancels down to ``|T_k| <= 1``,
    eating ~0.3·k decimal digits. Here every coefficient is a dyadic
    rational in ``[0, 1]`` and every ``(P^c)^m`` entry is in ``[0, 1]``, so
    the readout is a convex combination -- no cancellation, and fp32 loses
    nothing. Measured against an fp64 reference at ``k_max = 10``: max
    relative error 3.2e-7 through the contraction against 3.6e-7 for a
    term-by-term accumulation, so the contraction is the more accurate of
    the two as well as the faster.

    Built on the host and moved once. Assigning the ``O(k_max^2)`` entries
    straight into a device tensor is a separate host-to-device copy each,
    which at ``k_max = 10`` costs more than the contraction it feeds.
    """
    coeffs = torch.zeros((k_max, k_max + 1 - degree_shift), dtype=torch.float32)
    for k in range(1, k_max + 1):
        for m in range(k + 1 - degree_shift):
            coeffs[k - 1, m] = math.comb(k - degree_shift, m) / 2.0**k
    return coeffs.to(device)
