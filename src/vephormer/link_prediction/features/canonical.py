"""Canonical-graph helpers for TEI-by-canonicalization features.

Every adjacency-derived feature in this codebase that depends on the
query-edge ``(u, v)`` must factor through a *canonical graph* whose
``A_{uv}`` entry is fixed regardless of whether ``(u, v) ∈ E_G``. This
module owns the two canonical choices (PLUS / MINUS), the signed
delta-indicator that drives every rank-low correction kernel, and the
endpoint-degree / endpoint-power-entry helpers that consume them.
"""

from enum import StrEnum
from typing import assert_never, final

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from vephormer.link_prediction.features.precompute import (
    FeaturePrecompute,
)


@final
class Canonical(StrEnum):
    """Which canonical graph to use for TEI-by-canonicalization features.

    - ``PLUS``  (additive canonical): ``G^⊕(u, v) = G ∪ {(u, v)}``.
      Per-query edit applied when ``(u, v) ∉ E_G``.
    - ``MINUS`` (subtractive canonical): ``G^⊖(u, v) = G \\ {(u, v)}``.
      Per-query edit applied when ``(u, v) ∈ E_G``.
    - ``NONE`` (no canonical edit; ablation knob): features are
      evaluated directly on ``G`` regardless of whether ``(u, v) ∈ E_G``.
      Breaks TEI for queries that lie on the train-graph edge set —
      ``s(u, v; G)`` depends on whether ``(u, v) ∈ E_G``. Useful as an
      ablation to measure the contribution of the canonical-graph
      correction itself, but not a valid production choice.

    PLUS and MINUS both yield TEI. The choice is global to a model — mixing
    canonicals across features is mathematically valid but defeats the
    empirical-comparison story, and mixing canonicals between training
    and eval is a distribution shift that has nothing to do with TEI.
    ``PLUS`` is the default, and what every shipped recipe carries.
    """

    PLUS = "plus"
    MINUS = "minus"
    NONE = "none"


def canonical_delta(
    is_edge: Bool[Tensor, " num_edges"], canonical: Canonical
) -> Float[Tensor, " num_edges"]:
    """The signed edit per query from its ``(u, v) in E_G`` bit: what
    `_canonical_delta` returns, for a caller that holds the bit and no graph
    -- the ball model, whose batch carries it."""
    match canonical:
        case Canonical.PLUS:
            return (~is_edge).to(torch.float32)
        case Canonical.MINUS:
            return -is_edge.to(torch.float32)
        case Canonical.NONE:
            return torch.zeros_like(is_edge, dtype=torch.float32)
        case unreachable:
            assert_never(unreachable)


def canonical_edge_present(
    is_edge: Bool[Tensor, " num_edges"], canonical: Canonical
) -> Bool[Tensor, " num_edges"]:
    """Whether the queried edge ``(u, v)`` is an edge of the canonical graph:
    ``is_edge + delta``, as a bit.

    Every query on the additive canonical, none on the subtractive one, and
    the query's own bit where the canonical is ``G``. What the model's token
    set spells as the query edge's adjacency to its endpoints -- the Levi
    incidences a propagation step or a masked layer reads -- follows this
    bit, so the operand and the corrected rows describe one graph."""
    match canonical:
        case Canonical.PLUS:
            return torch.ones_like(is_edge)
        case Canonical.MINUS:
            return torch.zeros_like(is_edge)
        case Canonical.NONE:
            return is_edge
        case unreachable:
            assert_never(unreachable)


def _canonical_delta(
    pre: FeaturePrecompute,
    edges: Int[Tensor, "num_edges 2"],
    canonical: Canonical = Canonical.PLUS,
) -> Tensor:
    """Signed per-query indicator for the canonical-graph edit.

    The raw adjacency mask it is derived from is
    `FeaturePrecompute.is_edge`, which every caller can reach
    directly and which memoizes; returning it alongside would only give
    the same tensor a second name. The signed indicator is:

    - PLUS:  ``delta = +1`` for non-edge queries, ``0`` for edge queries.
    - MINUS: ``delta = -1`` for edge queries, ``0`` for non-edge queries.
    - NONE:  ``delta = 0`` for all queries (no canonical-graph edit).
      Every rank-low correction multiplies by ``delta`` and becomes a
      no-op, so all downstream features fall back to the on-G operator
      values regardless of edge presence. This is the "use G as-is"
      ablation; it breaks TEI by design.

    Threaded through every rank-low canonical-graph edit kernel; the algebraic
    operator-level correction at each step is exactly ``delta * Δ``
    where ``Δ`` is the unsigned update tensor — rank-2 for the A
    operator, rank-1 for D+A / D-A —
    at ``u, v``. Each step that applies the correction picks up one
    factor of ``delta``; the factored Duhamel recursion automatically
    composes higher-order ``delta^m`` terms.
    """
    return canonical_delta(pre.is_edge(edges), canonical)


def _endpoint_degrees(
    pre: FeaturePrecompute,
    edges: Int[Tensor, "num_edges 2"],
    canonical: Canonical = Canonical.PLUS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Endpoint degrees on the canonical graph, plus the signed delta.

    Returns ``(d_u, d_v, delta)`` where ``d_w = max(d_G(w) + delta_i, 0)``.

    Under PLUS, ``d_G(w) + delta_i ≥ 1`` always holds for legitimate
    queries. Under MINUS, an endpoint of degree 1 in G whose only edge
    is the candidate ``(u, v)`` has ``d^⊖(w) = 0`` — legitimate (the
    edge-removed graph isolates ``w``). Consumers that divide by
    ``d_w`` must safe-divide rather than clamp.
    """
    src = edges[:, 0]
    dst = edges[:, 1]
    delta = _canonical_delta(pre, edges, canonical)
    d_u = (pre.deg[src] + delta).clamp_min(0.0)
    d_v = (pre.deg[dst] + delta).clamp_min(0.0)
    return d_u, d_v, delta
