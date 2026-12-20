"""Smoothing the dataset's vertex attributes over the graph.

The attribute pathway's half of the propagation story: where the walk
kernels iterate an operator to read a *scalar* per query, this iterates one
over the whole feature matrix to produce a *d-vector per vertex*, which is why
it is not a walk cell and lives here rather than in the cell registry
(``spec.AttributePropagation`` carries that argument).

One function, one stack. The result is query-independent, so it is built once
per run and gathered per batch by the model, exactly as the raw feature buffer
already is.
"""

from collections.abc import Callable
from typing import assert_never

import torch
from jaxtyping import Float
from torch import Tensor

from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
    _compute_device,
)
from vephormer.link_prediction.features.spec import AttributePropagationOperatorName

_Smoother = Callable[[Float[Tensor, "n d"]], Float[Tensor, "n d"]]
"""One step of a smoother, ``x -> M x``, closing over the graph it needs."""


def _adj_matmul(adj: Tensor, x: Float[Tensor, "n d"]) -> Float[Tensor, "n d"]:
    """``A @ x`` for a dense or sparse-CSR adjacency.

    The dense/sparse choice is ``FeaturePrecompute``'s, resolved once at its
    construction; this only dispatches on the layout it is handed.
    ``A_G`` is symmetric, so no transpose is needed on either branch.
    """
    if adj.layout == torch.strided:
        return adj @ x
    return torch.sparse.mm(adj, x)


def _smoother_step(
    operator: AttributePropagationOperatorName,
    adj: Tensor,
    deg: Float[Tensor, " n"],
) -> _Smoother:
    """The one-step map ``x -> M x`` for the named smoother.

    Both members carry a self-loop, so neither divides by zero at an isolated
    vertex: ``P``'s inverse-degree weight is defined as zero there, and the
    symmetric member's normalizer is ``deg + 1``.
    """
    match operator:
        case "(I+P)/2":
            inv_deg = torch.where(deg > 0, 1.0 / deg.clamp_min(1.0), torch.zeros_like(deg))

            def lazy(x: Float[Tensor, "n d"]) -> Float[Tensor, "n d"]:
                return 0.5 * (x + inv_deg.unsqueeze(1) * _adj_matmul(adj, x))

            return lazy
        case "D^-1/2(A+I)D^-1/2":
            inv_sqrt = torch.rsqrt(deg + 1.0).unsqueeze(1)

            def gcn(x: Float[Tensor, "n d"]) -> Float[Tensor, "n d"]:
                scaled = inv_sqrt * x
                # (A + I) x = A x + x, so the self-loop is an add rather than
                # a second matrix.
                return inv_sqrt * (_adj_matmul(adj, scaled) + scaled)

            return gcn
        case unreachable:
            assert_never(unreachable)


def compute_propagated_attributes(
    x: Float[Tensor, "n d"],
    pre: FeaturePrecompute,
    operator: AttributePropagationOperatorName,
    k_min: int,
    k_max: int,
) -> Float[Tensor, "n width"]:
    """The depths ``[k_min, k_max]`` of ``p_k(M) X``, concatenated per vertex.

    Width is ``(k_max - k_min + 1) * d``, with depth ``k``'s block at columns
    ``[(k - k_min) * d, (k - k_min + 1) * d)`` — ascending in ``k``, so the
    raw features are the first block whenever ``k_min == 0``.

    The recurrence runs from ``k = 0`` regardless of ``k_min``, since ``M^k X``
    has no shortcut past the depths below it; ``k_min`` selects what is kept.
    """
    if k_min < 0 or k_max < k_min:
        raise ValueError(f"need 0 <= k_min <= k_max, got k_min={k_min}, k_max={k_max}.")
    device = _compute_device()
    adj = pre.adj_gpu(device)
    deg = pre.deg.to(device).reshape(-1)
    step = _smoother_step(operator, adj, deg)

    current = x.to(device=device, dtype=torch.float32)
    kept: list[Tensor] = [current] if k_min == 0 else []
    for k in range(1, k_max + 1):
        current = step(current)
        if k >= k_min:
            kept.append(current)
    return torch.cat(kept, dim=1).to(x.device)
