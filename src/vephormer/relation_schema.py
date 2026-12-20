"""Walk constructions and the exact token kernel over a query's ball.

Levi walks fix incidence steps, and other token walks explicitly name their
relation. Length units belong to the construction; weighting and the
non-backtracking rule are separate.
"""

from typing import Annotated, Final, Literal, final

from pydantic import Field, model_validator

from vephormer.schema import FilterSides, OptionName, StrictModel


@final
class WalkRule(OptionName):
    """Which extensions of a walk are admissible."""

    ORDINARY = "ordinary"
    """Every adjacent next token is admissible, including immediate reversal."""
    NONBACKTRACKING = "nonbacktracking"
    """The next token differs from the token immediately preceding the current one."""


@final
class WalkWeighting(OptionName):
    """The weight of an admissible walk, before any endpoint reading."""

    COUNT = "count"
    """Every admissible walk contributes one."""
    PROBABILITY = "probability"
    """Choose the first neighbour uniformly, then each admissible continuation uniformly.

    A walk stops where there is no admissible continuation. This weights paths;
    it does not row-normalize the completed endpoint matrices.
    """


@final
class TokenWalkConstruction(StrictModel):
    r"""Endpoint matrices indexed by steps in the named token relation.

    Ordinary counts are $A_T^k$, ordinary probabilities $(D_T^{-1} A_T)^k$.
    Non-backtracking counts are $A_0^{\mathrm{nb}}=I$, $A_1^{\mathrm{nb}}=A_T$,
    $A_2^{\mathrm{nb}}=A_T^2-D_T$ and
    $A_{k+1}^{\mathrm{nb}}=A_T A_k^{\mathrm{nb}}-(D_T-I)A_{k-1}^{\mathrm{nb}}$.
    Their length index is not an exponent. Incidence walks use `LeviWalkConstruction`.
    Non-backtracking probabilities choose the first neighbour uniformly,
    then each continuation other than the previous token uniformly.
    Mass reaching a leaf stops; surviving walks are not renormalized.
    Isolated rows are zero at positive lengths; length zero is the identity.
    """

    kind: Literal["token_walk"]
    relation: Literal["base", "line", "total"]
    walk: WalkRule
    weighting: WalkWeighting


@final
class LeviWalkConstruction(StrictModel):
    r"""Endpoint matrices indexed by steps of the vertex-edge incidence relation.

    One step traverses one incidence. Traversing one base edge between its
    distinct endpoints takes two Levi steps.
    The ordinary and non-backtracking rules and their weights have the same
    definitions as `TokenWalkConstruction`, on the Levi graph. Length zero is the
    token identity. On a simple whole-graph Levi construction, the first three
    non-backtracking count planes sum to the total relation's support.
    On a link-query ball, walks use its available incidence relation;
    missing endpoints are handled by the ball's construction.
    ``relation`` is derived internally and is forbidden in configuration.
    """

    kind: Literal["levi_walk"]
    walk: WalkRule
    weighting: WalkWeighting

    @property
    def relation(self) -> Literal["incidence"]:
        """Fixed token relation, absent from the serialized configuration."""
        return "incidence"


TokenStepConstruction = Annotated[
    TokenWalkConstruction | LeviWalkConstruction, Field(discriminator="kind")
]

WalkConstruction = Annotated[
    TokenWalkConstruction | LeviWalkConstruction, Field(discriminator="kind")
]


MAX_COUNT_DEPTH: Final = 8
"""The deepest non-backtracking count plane either construction may name. A count grows
like $(d - 1)^k$ in the relation's degree $d$, so a deep plane on a graph of
large degree overflows the half-precision bias it is added to long before it
says anything a shallower one does not."""


@final
class SubgraphWalkFactorsSpec(StrictModel):
    r"""A linear reading of an exact token-walk sequence $F_k$ over one query's ball.

    Head $h$ adds $s\sum_k\gamma_{hk}(F_k)_{ij}$ under ``filter: q``.
    Two-sided filters form $s FG^\top$ from two such readings. The transpose
    is essential for generally asymmetric probabilities. Only ordinary walks
    are monomials of the token adjacency or transition matrix.

    Walks stay within the tokens of the ball, a subgraph of the base graph;
    the task schema checks that this token set carries the selected relation.
    """

    kind: Literal["subgraph_walk"]
    construction: TokenStepConstruction
    depth: int = Field(..., ge=1, le=20)
    """The maximum walk length; the stack holds ``depth + 1`` matrices of the
    segment's order per query, so the bound is memory: at 20 a ball of
    several hundred tokens holds 21 matrices of that order per query, times
    the batch."""
    filter: FilterSides
    """`schema.FilterSides`: which sides carry a filter. Under ``qk`` the key
    table starts at the identity, so that arm begins exactly at ``q``."""
    init: Literal["zero", "walk"] = "zero"
    """Where each head's coefficient sequence starts: at zero, the model without
    factors, or at the length-one coordinate, the relation's adjacency or
    transition matrix."""
    scale: float = Field(1.0, gt=0)
    """A fixed multiplier on the term, since ``P``'s entries are of order
    ``1/d`` where a logit is of order one."""

    @model_validator(mode="after")
    def _check_counts(self) -> SubgraphWalkFactorsSpec:
        counts = (
            self.construction.walk == WalkRule.NONBACKTRACKING
            and self.construction.weighting == WalkWeighting.COUNT
        )
        if counts and self.depth > MAX_COUNT_DEPTH:
            raise ValueError(
                f"non-backtracking counts take depth in [1, {MAX_COUNT_DEPTH}], "
                f"got {self.depth}; see MAX_COUNT_DEPTH."
            )
        return self
