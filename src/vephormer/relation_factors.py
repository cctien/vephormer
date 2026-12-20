r"""Exact readings of token-walk sequences as dense attention biases per segment.

The sequence $F_k$ counts or weights length-$k$ walks inside the token set.
Ordinary walks are powers of its adjacency or transition matrix;
non-backtracking counts follow a recurrence. Each head forms
$s\sum_k\gamma_{hk}(F_k)_{ij}$, or the product of two such kernels under
`schema.FilterSides`. Stacks are shared within a forward by construction,
through the largest requested length; reader parameters belong to blocks.
"""

from collections.abc import Mapping
from typing import assert_never, final

import torch
from vephormer_layers.walks import nonbacktracking_count_stack, nonbacktracking_probability_stack
from jaxtyping import Float
from torch import Tensor, nn

from vephormer.relation_schema import (
    SubgraphWalkFactorsSpec,
    WalkRule,
    WalkWeighting,
)
from vephormer.schema import FilterSides, RelationName
from vephormer.subgraph_tokens import TokenLayout
from vephormer.transformer import segment_positions

StackKey = tuple[RelationName, WalkRule, WalkWeighting, int]
"""What decides a stack: the sequence construction and maximum length."""


def token_relation_stack(
    layout: TokenLayout,
    relation: RelationName,
    walk: WalkRule,
    weighting: WalkWeighting,
    depth: int,
) -> Float[Tensor, "B K_plus_1 S S"]:
    """The walk sequence of one relation on a batch's token set, padded.

    One ``(S, S)`` matrix per length from zero to ``depth``, over the
    layout's segments: the relation's edge list scattered into a dense
    adjacency per segment and stepped. A constant of the batch, so it holds
    no parameters and is shared by every reader naming the construction.
    """
    offsets = layout.offsets
    n_segments = offsets.numel() - 1
    width = layout.max_len
    segment, position = segment_positions(offsets)
    edges = layout.relations[relation]
    adjacency = torch.zeros(n_segments, width, width, device=offsets.device)
    adjacency[segment[edges.src], position[edges.src], position[edges.dst]] = 1.0
    return token_walk_stack(adjacency, walk, weighting, depth)


@final
class TokenGraphWalkFactors(nn.Module):
    """One coefficient table per reading block, a second per block whose
    key side carries a filter of its own, and the per-forward stacks of the
    relations they read."""

    def __init__(self, readers: Mapping[int, SubgraphWalkFactorsSpec], num_heads: int):
        """``readers`` maps each block position carrying subgraph-walk factors
        to how that block reads the segment's relation."""
        super().__init__()
        self.num_heads = num_heads
        self.readers: dict[int, SubgraphWalkFactorsSpec] = dict(readers)
        self.coeffs = nn.ParameterDict(
            {
                str(p): nn.Parameter(torch.zeros(num_heads, spec.depth + 1))
                for p, spec in readers.items()
            }
        )
        self.key_coeffs = nn.ParameterDict(
            {
                str(p): nn.Parameter(torch.zeros(num_heads, spec.depth + 1))
                for p, spec in readers.items()
                if spec.filter == "qk"
            }
        )
        """``eta_h`` per block whose key side carries its own filter; under
        ``q`` the key side is the identity and under ``q=k`` the query table,
        so neither has a table here."""
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for position, table in self.coeffs.items():
                table.zero_()
                match self.readers[int(position)].init:
                    case "zero":
                        pass  # the arm starts at the model without factors
                    case "walk":
                        table[:, 1] = 1.0
                    case unreachable:
                        assert_never(unreachable)
            for table in self.key_coeffs.values():
                # The identity, so the two-sided term starts at the one-sided one.
                table.zero_()
                table[:, 0] = 1.0

    def keys(self) -> frozenset[StackKey]:
        """The stacks the readers need, one per relation, walk rule, weighting and maximum length."""
        return frozenset(
            (
                spec.construction.relation,
                spec.construction.walk,
                spec.construction.weighting,
                spec.depth,
            )
            for spec in self.readers.values()
        )

    def stacks(self, layout: TokenLayout) -> dict[StackKey, Float[Tensor, "B K_plus_1 S S"]]:
        """The walk sequence of every relation the readers name,
        one padded ``(B, S, S)`` matrix per length, from the layout's edge
        list; constants of the batch, so computed without a graph."""
        with torch.no_grad():
            depths: dict[tuple[RelationName, WalkRule, WalkWeighting], int] = {}
            for relation, walk, weighting, depth in self.keys():
                source = (relation, walk, weighting)
                depths[source] = max(depths.get(source, 0), depth)
            sources = {
                source: self._stack(layout, *source, depth) for source, depth in depths.items()
            }
            return {key: sources[key[:3]][:, : key[3] + 1] for key in self.keys()}

    def _stack(
        self,
        layout: TokenLayout,
        relation: RelationName,
        walk: WalkRule,
        weighting: WalkWeighting,
        depth: int,
    ) -> Float[Tensor, "B K_plus_1 S S"]:
        return token_relation_stack(layout, relation, walk, weighting, depth)

    def dense_bias(
        self,
        position: int,
        stacks: Mapping[StackKey, Float[Tensor, "B K_plus_1 S S"]],
    ) -> Float[Tensor, "B Hd S S"]:
        """The block's term as a matrix per segment: the head's linear reading of
        the stack, against the identity, itself, or the key table, by the
        block's `schema.FilterSides`, times the block's scale."""
        spec = self.readers[position]
        stack = stacks[
            (
                spec.construction.relation,
                spec.construction.walk,
                spec.construction.weighting,
                spec.depth,
            )
        ]
        query = torch.einsum("hk,bkij->bhij", self.coeffs[str(position)], stack)
        match spec.filter:
            case FilterSides.Q:
                term = query
            case FilterSides.Q_EQUALS_K:
                term = query @ query.transpose(-1, -2)
            case FilterSides.QK:
                key = torch.einsum("hk,bkij->bhij", self.key_coeffs[str(position)], stack)
                term = query @ key.transpose(-1, -2)
            case unreachable:
                assert_never(unreachable)
        return spec.scale * term


def token_walk_stack(
    adjacency: Float[Tensor, "B T T"],
    walk: WalkRule,
    weighting: WalkWeighting,
    depth: int,
    *,
    arc_capacity: int | None = None,
) -> Float[Tensor, "B K_plus_1 T T"]:
    """Endpoint matrices for lengths zero through ``depth`` on a token relation.

    Only ordinary walks are matrix powers. Isolated rows remain zero at
    positive lengths. Length zero is the identity, including padded tokens;
    the caller excludes padding from attention.
    ``arc_capacity`` is an optional upper bound on directed edges per graph,
    used only to keep probability arc extraction static under compilation.
    """
    match walk, weighting:
        case WalkRule.ORDINARY, WalkWeighting.COUNT:
            step = adjacency
        case WalkRule.ORDINARY, WalkWeighting.PROBABILITY:
            degree = adjacency.sum(-1, keepdim=True)
            step = adjacency / degree.clamp_min(1.0)
        case WalkRule.NONBACKTRACKING, WalkWeighting.COUNT:
            return nonbacktracking_count_stack(adjacency, depth)
        case WalkRule.NONBACKTRACKING, WalkWeighting.PROBABILITY:
            return nonbacktracking_probability_stack(adjacency, depth, arc_capacity=arc_capacity)
        case unreachable:
            assert_never(unreachable)
    batch, width, _ = adjacency.shape
    powers = [
        torch.eye(width, device=adjacency.device, dtype=adjacency.dtype).expand(
            batch, width, width
        ),
        step,
    ]
    for _ in range(depth - 1):
        powers.append(powers[-1] @ step)
    return torch.stack(powers[: depth + 1], dim=1)
