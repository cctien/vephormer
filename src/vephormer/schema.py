"""Schema primitives both task pipelines are built from.

Task-agnostic, and here rather than under either pipeline for the reason
``run_records`` and ``train_common`` are: a name the other task imports is
not that task's private business, and reaching across a package boundary
for it makes a shared foundation read as an accident.

Torch-free and cheap to import, since every config schema imports from
here and validating a config must cost nothing.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol, assert_never, final

from vephormer_workbench.run.schema_base import OptionName, StrictModel
from pydantic import BeforeValidator, model_serializer, model_validator

TokenClass = Literal["v", "e"]
"""Which class of token a readout is read at: a vertex or an edge.

Both task pipelines carry both classes and index their cell registries by
this, so it is one name rather than two that mean to agree.
"""


@final
class BasisName(OptionName):
    r"""The polynomial family $p_k$ the operator is read through.

    The Chebyshev rescale is part of the basis definition rather than a
    preprocessing step. Which operators need a $\lambda_{\max}$ estimate for
    it, and which are already on $[-1, 1]$, is a property of the operator
    axis, so each pipeline's own operator names document it.

    At equal depth the two span the same block, the change of basis being
    triangular and invertible, so the axis is a *coordinate* on one content
    and not more of it. What differs is conditioning.
    """

    MONOMIAL = "monomial"
    r"""$M^k$: the plain power of the operator."""

    CHEBYSHEV = "chebyshev"
    r"""$T_k(\tilde M)$ with $\sigma(\tilde M) \subseteq [-1, 1]$: the Chebyshev
    polynomial of the operator affinely rescaled from its spectral window onto
    $[-1, 1]$. The window is the operator's, exact for $(I+P)/2$ and estimated
    otherwise."""


RelationName = Literal["base", "line", "incidence", "total"]
"""A graph on a token set of vertices and edges, the vocabulary both roles of
an attention block draw on: the relation a hard mask thresholds and the one
a term inside the logit is built from, in either pipeline.

``base`` is vertex-vertex adjacency in the base graph; ``line`` is
edge-edge adjacency, two edges sharing an endpoint (the line graph);
``incidence`` is vertex-edge adjacency, the Levi graph's; ``total`` is the
union of the three -- Behzad's total graph ``T(G)``, the union of the
{vertex, edge} cell complex's boundary, upper and lower adjacencies. Which
of them a token set can carry is each pipeline's own table, since the token
sets differ: a relation on a class the set has no token for is empty, and
``total`` on a single-class set is that class's own relation spelled
twice."""

MaskName = Literal["all", "base", "line", "incidence", "total"]
"""Which keys a query may attend to: every valid token, or a relation.

``all`` is not a relation -- unmasked attention has no graph -- which is
why the mask and a term's relation are typed apart: a term's slot takes a
`RelationName` and cannot name the absence of one."""

MatmulPrecisionName = Literal["highest", "high", "medium"]
"""What ``torch.set_float32_matmul_precision`` is given for a run, verbatim:
``highest`` is strict fp32, torch's own default; ``high`` lets a float32
matmul run in TF32 on Ampere and later, a 10-bit mantissa with fp32
accumulation; ``medium`` lets it run in bfloat16. Both pipelines' configs
carry it, so a record states the numerical path its matmuls took."""


BLOCK_NAME_PATTERN: Final = r"^[ABLIT][A-Za-z0-9_]*$"
"""What a block may be called, and so what a `layer_stack` token spells: a mask's
letter (`mask_letter`), then any suffix."""

_STACK_TOKEN = re.compile(r"(\s*)(?:([A-Za-z][A-Za-z0-9_]*)|(\()|(\))|\^(\d+)|(\S))")


@final
@dataclass(frozen=True, slots=True)
class _Token:
    kind: Literal["name", "open", "close", "repeat"]
    text: str
    spaced: bool


def _stack_tokens(layer_stack: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _STACK_TOKEN.finditer(layer_stack.rstrip()):
        space, name, opening, closing, count, other = match.groups()
        spaced = bool(space) or not tokens
        if other is not None:
            raise ValueError(f"layer_stack {layer_stack!r}: unexpected {other!r}.")
        if name is not None:
            tokens.append(_Token("name", name, spaced))
            continue
        if opening is not None:
            tokens.append(_Token("open", opening, spaced))
            continue
        if closing is not None:
            tokens.append(_Token("close", closing, spaced))
            continue
        tokens.append(_Token("repeat", count, spaced))
    return tokens


def expand_layer_stack(layer_stack: str) -> tuple[str, ...]:
    r"""The block names of a stack, one per layer, in order.

    A stack is items separated by spaces, ``item := (name | "(" stack ")")
    ("^" count)?``, the count at least 1 and written against its item. So
    ``A T^8 A`` is ten layers and ``A (T A)^4 T A`` an interleaving of
    eleven; the depth is the length of the expansion.

    Raises:
        ValueError: the string is not a stack in that grammar.
    """
    tokens = _stack_tokens(layer_stack)
    layers, position = _parse_sequence(layer_stack, tokens, 0)
    if position != len(tokens):
        raise ValueError(f"layer_stack {layer_stack!r}: unbalanced parentheses.")
    if not layers:
        raise ValueError("layer_stack is empty; a trunk has at least one layer.")
    return tuple(layers)


def _parse_sequence(
    layer_stack: str, tokens: Sequence[_Token], position: int
) -> tuple[list[str], int]:
    layers: list[str] = []
    first = True
    while position < len(tokens) and tokens[position].kind != "close":
        if not first and not tokens[position].spaced:
            raise ValueError(
                f"layer_stack {layer_stack!r}: items are separated by spaces, got "
                f"{tokens[position].text!r} run into the item before it."
            )
        item, position = _parse_item(layer_stack, tokens, position)
        layers.extend(item)
        first = False
    return layers, position


def _parse_item(layer_stack: str, tokens: Sequence[_Token], position: int) -> tuple[list[str], int]:
    token = tokens[position]
    match token.kind:
        case "name":
            item, position = [token.text], position + 1
        case "open":
            item, position = _parse_sequence(layer_stack, tokens, position + 1)
            if position == len(tokens) or not item:
                raise ValueError(f"layer_stack {layer_stack!r}: unbalanced or empty parentheses.")
            position += 1
        case "close" | "repeat":
            raise ValueError(
                f"layer_stack {layer_stack!r}: {token.text!r} where a name or a group belongs."
            )
        case unreachable:
            assert_never(unreachable)
    if position < len(tokens) and tokens[position].kind == "repeat":
        if tokens[position].spaced:
            raise ValueError(
                f"layer_stack {layer_stack!r}: '^{tokens[position].text}' is written against "
                "the item it repeats."
            )
        count = int(tokens[position].text)
        if count < 1:
            raise ValueError(f"layer_stack {layer_stack!r}: a repeat count is at least 1.")
        item, position = item * count, position + 1
    return item, position


class NamedBlock(Protocol):
    """A block of either pipeline, as the trunk resolver reads it."""

    @property
    def name(self) -> str: ...


def resolve_trunk[Block: NamedBlock](
    layer_stack: str, blocks: Sequence[Block]
) -> tuple[Block, ...]:
    """The block each layer runs, from a stack and its legend.

    The legend is a list, which a later config layer replaces whole, so no
    block of a base can survive a trunk it does not belong to; what is left
    to check is loud by construction. Every name the stack uses has exactly
    one block, and every block is used, since a block the stack never runs
    reads as running.

    Raises:
        ValueError: a name is defined twice, used without a block, or defined and unused.
    """
    legend: dict[str, Block] = {}
    for block in blocks:
        if block.name in legend:
            raise ValueError(f"blocks defines {block.name!r} twice.")
        legend[block.name] = block
    layers = expand_layer_stack(layer_stack)
    used = set(layers)
    if missing := used - legend.keys():
        raise ValueError(
            f"layer_stack {layer_stack!r} uses {sorted(missing)}, which blocks does not define; "
            f"it defines {sorted(legend)}."
        )
    if unused := legend.keys() - used:
        raise ValueError(
            f"blocks defines {sorted(unused)}, which layer_stack {layer_stack!r} does not use; "
            "restate blocks with the trunk it belongs to."
        )
    return tuple(legend[name] for name in layers)


def mask_letter(mask: MaskName) -> str:
    """The letter a block under ``mask`` is named by: ``A`` all, ``B`` base,
    ``L`` line, ``I`` incidence, ``T`` total."""
    match mask:
        case "all":
            return "A"
        case "base":
            return "B"
        case "line":
            return "L"
        case "incidence":
            return "I"
        case "total":
            return "T"
        case unreachable:
            assert_never(unreachable)


def check_block_name(name: str, mask: MaskName) -> None:
    """Hold a block's name to its mask: the name starts with `mask_letter`, and
    anything after the letter is free, to tell apart two blocks under one mask.

    So a stack reads its supports off its letters, ``A T^8 A`` in either
    pipeline, whatever terms the blocks carry; ESA's ``S`` is ``A`` and its
    ``M`` a relation mask, ``I`` on a token set of vertices and edges.

    Raises:
        ValueError: the name does not start with its mask's letter.
    """
    letter = mask_letter(mask)
    if not name.startswith(letter):
        raise ValueError(
            f"block {name!r} is masked by {mask!r}, so its name starts with {letter!r} "
            "(A all, B base, L line, I incidence, T total), as in "
            f"{letter!r} or {letter + 'gw'!r}."
        )


@final
class NoBias(StrictModel):
    """No bias after the dot product. The ``kind`` tag is the discriminator
    a block's ``bias`` slot dispatches on."""

    kind: Literal["none"] = "none"


@final
class NoFactors(StrictModel):
    """No factors inside the dot product. The ``kind`` tag is the
    discriminator a block's ``factors`` slot dispatches on."""

    kind: Literal["none"] = "none"


@final
class FilterSides(OptionName):
    r"""Which sides of a factors term carry a learnable filter.

    A factors block widens the attention's query and key with per-head,
    per-token vectors, $\xi_i$ on the attending side and $\zeta_j$ on the
    attended, whose inner product is added to the logit. Each vector is a
    polynomial filter of the block's operator applied to the token's row of
    a propagated resource, and this axis says which sides carry one; the
    query side always does, so on a non-symmetric operator such as $P$ the
    term reads walks from the attending token to the attended one.
    """

    Q = "q"
    r"""$f_h(M)_{ij}$: the query side carries the filter and the key side
    its raw row. One coefficient table per head, and a kernel of degree
    $K$ with any sign on the spectrum."""

    QK = "qk"
    r"""$(f_h(M)\, g_h(M)^{\top})_{ij}$: each side carries a filter of its
    own. Two tables per head, a kernel of degree $2K$ with any sign; on
    $P$ the probability that walkers from $i$ and from $j$ meet."""

    Q_EQUALS_K = "q=k"
    r"""$(f_h(M)\, f_h(M)^{\top})_{ij}$: both sides carry one filter. One
    table per head and a Gram matrix, positive semidefinite, the token
    carrying its square root; a square $f_h(M)^2$ where $M$ is symmetric."""


@final
class EdgeLiftTerm(OptionName):
    r"""A term of an edge token's attribute input, lifted from its endpoints.

    Where a dataset provides vertex rows alone, an edge token has no attribute
    row of its own; the lift builds one from the two endpoint tokens' attribute
    embeddings $h_u$ and $h_v$, the output of the shared V projection. Every
    member is invariant under the swap $u \leftrightarrow v$, which is what
    lets one row serve an undirected edge and keeps the model's endpoint
    symmetry; the named terms are concatenated in order and projected once.
    """

    SUM = "sum"
    r"""$h_u + h_v$: the additive term, the one a mean over the incidence
    relation also forms."""

    HADAMARD = "hadamard"
    r"""$h_u \odot h_v$: the elementwise product, the bilinear form an
    embedding link decoder reads; no convex combination forms it."""

    ABS_DIFF = "abs_diff"
    r"""$|h_u - h_v|$: the elementwise distance between the endpoints."""


@final
class PairTerm(OptionName):
    r"""A term of the input a trunk-free pair scorer reads.

    The operands are the query's own tokens as the input layer forms them, the
    endpoints' $h_u$ and $h_v$ and the query edge's $h_e$, with no attention
    between them and the scorer.
    Every member is invariant under the swap $u \leftrightarrow v$, so the score
    is too; the named terms are concatenated in order.
    """

    QUERY_EDGE = "query_edge"
    r"""$h_e$: the query edge's token, its own encodings and its lifted
    attributes."""

    ENDPOINT_SUM = "endpoint_sum"
    r"""$h_u + h_v$: the additive term of the endpoint tokens."""

    ENDPOINT_PRODUCT = "endpoint_product"
    r"""$h_u \odot h_v$: the elementwise product of the endpoint tokens, the
    bilinear form an embedding link decoder reads."""


@final
class ExponentRange(StrictModel):
    """Which exponents a walk cell reads, as a half-open ``[start, stop)`` pair.

    Written in a config as a pair, ``exponents: [1, 11]``, and only so
    (`ExponentPair`); a record writes it back the same way.

    Half-open because that is what ``range(start, stop)`` means everywhere
    else, and because the width is then ``stop - start`` on sight: ``[0, 10]``
    is ten exponents. An inclusive pair puts the width at ``max - min + 1``,
    which is the classic place to lose one.

    The cost is that a reader who takes the pair as inclusive gets one fewer
    dimension than they meant, and nothing can detect that intent. Two things
    make it visible rather than silent: the run-start inventory prints the
    range beside its width (``exponents=[1, 11) ... width=10``), and
    ``token_width`` is checked against the tensor the kernels return.

    ``start`` is restricted to {0, 1}: the kernels compute full prefixes, and
    only some cells have a ``k = 0`` reading at all (`WalkCell.allow_k0`
    -- the AA/RA cells, where it is the inverse-(log-)degree at the endpoint, and
    the ``signal: d`` cells, where it is the degree).

    Depth-unit caveat for ``operator: (I+P)/2``: one power of
    ``(I+P)/2 = P_L^2|_V`` is two Levi steps, so exponent k reads Levi depth
    2k. That is a fact about the derivation, not about this field -- the
    exponent here is always the exponent of the operator the spec names, and it
    is spelled k for every operator.
    """

    start: int
    stop: int

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, value: object) -> object:
        """Read ``[start, stop]`` as the two fields."""
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(f"exponents as a pair must be [start, stop), got {list(value)!r}.")
            return {"start": value[0], "stop": value[1]}
        return value

    @model_validator(mode="after")
    def _check_range(self) -> ExponentRange:
        if self.start not in (0, 1):
            raise ValueError(
                f"exponents.start must be 0 or 1 (kernels compute full prefixes), got {self.start}."
            )
        if self.stop <= self.start:
            raise ValueError(
                f"exponents is half-open [start, stop), so stop must exceed start; "
                f"got [{self.start}, {self.stop}), which is empty."
            )
        return self

    @property
    def width(self) -> int:
        return self.stop - self.start

    @property
    def k_min(self) -> int:
        """Lowest exponent read, as a degree."""
        return self.start

    @property
    def k_max(self) -> int:
        """Highest exponent read, as a degree.

        The kernels below speak degrees (``k_min``, ``k_max``, both inclusive)
        because a recurrence reaches a polynomial degree -- ``A^5`` is an
        object, a ``stop`` is not -- while this schema speaks a half-open
        interval and the tensor shapes speak counts (``k_plus_1``, ``width``).
        The three are each right where they live; what goes wrong is crossing
        them silently, so the interval-to-degree crossing is this pair and
        nothing else. Prefer ``k_min``/``k_max`` together at a kernel call over
        ``start`` beside a bare ``stop - 1``, which spells one crossing in two
        vocabularies and hides it.
        """
        return self.stop - 1

    @model_serializer
    def _as_pair(self) -> list[int]:
        return [self.start, self.stop]

    def __str__(self) -> str:
        """The pair as written, brackets and all: ``[1, 11)``.

        Interval notation per "Conventions" in writing.md, and it is also what
        the config takes, so there is one form to learn rather than a
        translation between two. ``width`` beside it is what catches a range
        written short.
        """
        return f"[{self.start}, {self.stop})"


def _require_exponent_pair(value: object) -> object:
    """Refuse the named form, so every config and record spells the one pair."""
    if not isinstance(value, Mapping):
        return value
    raise ValueError(f"exponents is written as a pair [start, stop), got {dict(value)!r}.")


ExponentPair = Annotated[ExponentRange, BeforeValidator(_require_exponent_pair)]
"""An `ExponentRange` as a config writes it: ``[start, stop]``, never by name."""
