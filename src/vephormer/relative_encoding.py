"""Learned readers of shared structural feature stacks.

Each group concatenates selected coordinates once per forward. Parameters
belong to a reader in an expanded layer, while source tensors have no learned
state and may be shared across every layer. Pair readers add directly to the
attention logits; query and key readers act on projected content.
"""

import math
from collections.abc import Mapping
from typing import NamedTuple, assert_never, final

import torch
from jaxtyping import Float
from torch import Tensor, nn

from vephormer.feature_schema import PostName
from vephormer.relation_schema import WalkRule, WalkWeighting
from vephormer.relative_schema import (
    EncodingGroup,
    FeatureSelection,
    FirstInit,
    GatedLinearReader,
    KernelProductReader,
    KeyReader,
    LinearReader,
    QuadraticReader,
    QueryReader,
    ReaderSpec,
    WalkInit,
    WalkSource,
    ZeroInit,
)
from vephormer.schema import RelationName
from vephormer.transformer import RelativeWalkInputs, relative_walk_polynomial


@final
class SourceKey(NamedTuple):
    """Plain construction identity used inside compiled forward passes."""

    relation: RelationName
    construction: str
    walk: WalkRule
    weighting: WalkWeighting


@final
class FeatureKey(NamedTuple):
    """A source, its ordered coordinate selection and their transform, compiled from the schema."""

    source: SourceKey
    start: int
    stop: int
    post: PostName


def source_key(source: WalkSource) -> SourceKey:
    construction = source.construction
    return SourceKey(
        construction.relation, construction.kind, construction.walk, construction.weighting
    )


def feature_key(feature: FeatureSelection) -> FeatureKey:
    if not isinstance(feature.source, WalkSource) or feature.lengths is None:
        raise ValueError("a reader's feature is a subgraph walk selecting lengths.")
    return FeatureKey(
        source_key(feature.source), feature.lengths.start, feature.lengths.stop, feature.post
    )


def read_through(post: PostName, values: Tensor) -> Tensor:
    """The selection's transform, the one place a stack is read through it."""
    match post:
        case PostName.NONE:
            return values
        case PostName.LOG1P:
            return torch.log1p(values)
        case PostName.LOG1P_ABS | PostName.LOG1P_N:
            raise ValueError(f"a pair feature takes post 'none' or 'log1p', got {post.value!r}.")
        case unreachable:
            assert_never(unreachable)


def unit_under(post: PostName) -> float:
    """What a coordinate equal to one reads as after ``post``, so a start written
    for a 0/1 plane can be converted to the plane the reader sees."""
    match post:
        case PostName.NONE:
            return 1.0
        case PostName.LOG1P:
            return math.log(2.0)
        case PostName.LOG1P_ABS | PostName.LOG1P_N:
            raise ValueError(f"a pair feature takes post 'none' or 'log1p', got {post.value!r}.")
        case unreachable:
            assert_never(unreachable)


def selected_stack(
    features: tuple[FeatureKey, ...],
    sources: Mapping[SourceKey, Float[Tensor, "B _ T T"]],
) -> Float[Tensor, "B K T T"]:
    """Concatenate in declared order; singleton selections stay views."""
    parts = [
        read_through(feature.post, sources[feature.source][:, feature.start : feature.stop])
        for feature in features
    ]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def coefficient_start(
    reader: LinearReader | KernelProductReader | GatedLinearReader,
    features: tuple[FeatureSelection, ...],
    heads: int,
) -> Float[Tensor, "Hd K"]:
    """Initialize in coordinate order."""
    width = sum(f.width for f in features)
    start = torch.zeros(heads, width)
    match reader.init:
        case ZeroInit():
            pass
        case WalkInit():
            start[:, features[0].selected_indices.index(1)] = 1.0
        case FirstInit(coefficient=value):
            start[:, 0] = value
        case unreachable:
            assert_never(unreachable)
    return start


def key_coefficient_start(
    features: tuple[FeatureSelection, ...], heads: int
) -> Float[Tensor, "Hd K"]:
    """The key side of an independent kernel product at construction: the
    unit, under the selection's ``post``, at the first selection that starts
    at length zero, and zero elsewhere."""
    start = torch.zeros(heads, sum(f.width for f in features))
    offset = 0
    for feature in features:
        if feature.lengths is not None and feature.lengths.start == 0:
            start[:, offset] = 1.0 / unit_under(feature.post)
            break
        offset += feature.width
    return start


@final
class PairReader(nn.Module):
    """One reader's parameters; source tensors are supplied by the model's planner."""

    def __init__(
        self, spec: ReaderSpec, features: tuple[FeatureSelection, ...], heads: int, dim: int
    ):
        super().__init__()
        self.kind = spec.kind
        self.scale = spec.scale
        self.heads = heads
        self.key_from_sender = isinstance(spec, KeyReader) and spec.orientation == "from_sender"
        self.tying = spec.tying if isinstance(spec, KernelProductReader) else "independent"
        width = sum(feature.width for feature in features)
        self.coefficients: nn.Parameter | None = None
        self.key_coefficients: nn.Parameter | None = None
        self.table: nn.Parameter | None = None
        self.form: nn.Parameter | None = None
        self.gate_query: nn.Linear | None = None
        self.gate_key: nn.Linear | None = None
        if isinstance(spec, QueryReader | KeyReader):
            self.table = nn.Parameter(torch.zeros(heads, width, dim // heads))
        if isinstance(spec, QuadraticReader):
            self.form = nn.Parameter(torch.zeros(heads, width, width))
        self.coefficient_reader = (
            spec
            if isinstance(spec, LinearReader | KernelProductReader | GatedLinearReader)
            else None
        )
        if self.coefficient_reader is not None:
            self.coefficients = nn.Parameter(
                coefficient_start(self.coefficient_reader, features, heads)
            )
        if isinstance(spec, KernelProductReader) and spec.tying == "independent":
            self.key_coefficients = nn.Parameter(key_coefficient_start(features, heads))
        if isinstance(spec, GatedLinearReader):
            self.gate_query = nn.Linear(dim, heads * width)
            self.gate_key = nn.Linear(dim, heads * width)
            # The query gate is random and the key gate zero at construction,
            # so the product is zero while its key side can learn at once; the
            # model's per-seed reset draws both at the `nn.Linear` default.
            self.gate_query.reset_parameters()
            nn.init.zeros_(self.gate_key.weight)
            nn.init.zeros_(self.gate_key.bias)
        self.features = features

    def reset_start(self) -> None:
        """Put the tables, forms and coefficients back at their construction
        values.
        The gates are `nn.Linear`s, which the model's own reset draws."""
        with torch.no_grad():
            for zero in (self.table, self.form):
                if zero is not None:
                    zero.zero_()
            if self.coefficients is not None and self.coefficient_reader is not None:
                self.coefficients.copy_(
                    coefficient_start(self.coefficient_reader, self.features, self.heads)
                )
            if self.key_coefficients is not None:
                self.key_coefficients.copy_(key_coefficient_start(self.features, self.heads))

    def read(
        self,
        stack: Float[Tensor, "B K T T"],
        views: tuple[Float[Tensor, "B T K T"], Float[Tensor, "B T K T"]],
        tokens: Float[Tensor, "B T D"],
    ) -> tuple[Float[Tensor, "B Hd T T"] | None, RelativeWalkInputs | None]:
        """Return the additive reading, or the projected-content one."""
        if self.table is not None:
            table = self.table * self.scale
            return (
                None,
                RelativeWalkInputs(
                    *views,
                    table if self.kind == "query" else None,
                    table if self.kind == "key" else None,
                    key_from_sender=self.key_from_sender,
                ),
            )
        if self.form is not None:
            term = relative_walk_polynomial(stack, None, self.form, dtype=tokens.dtype)
            assert term is not None
            return self.scale * term, None
        assert self.coefficients is not None
        query = torch.einsum("hk,bkij->bhij", self.coefficients.to(stack.dtype), stack)
        if self.gate_query is not None and self.gate_key is not None:
            batch, width, _ = tokens.shape
            shape = (batch, width, self.heads, stack.size(1))
            left = self.gate_query(tokens).tanh().view(shape).permute(0, 2, 3, 1)
            right = self.gate_key(tokens).tanh().view(shape).permute(0, 2, 3, 1)
            term = torch.zeros_like(query)
            for power in range(stack.size(1)):
                term = (
                    term
                    + left[:, :, power, :, None]
                    * right[:, :, power, None, :]
                    * stack[:, None, power]
                )
            query = query + term
        if self.kind == "kernel_product":
            # Key coefficients exist exactly where the filters are independent.
            key = (
                query
                if self.key_coefficients is None
                else torch.einsum("hk,bkij->bhij", self.key_coefficients.to(stack.dtype), stack)
            )
            query = query @ key.transpose(-1, -2)
        return query * self.scale, None


@final
class EncodingReaders(nn.Module):
    """Readers in one expanded layer; groups share coordinates, never parameters."""

    def __init__(self, groups: tuple[EncodingGroup, ...], heads: int, dim: int):
        super().__init__()
        self.features = tuple(
            tuple(feature_key(feature) for feature in group.features) for group in groups
        )
        self.needs_content = any(
            isinstance(reader, GatedLinearReader) for group in groups for reader in group.readers
        )
        self.view_features = frozenset(
            features
            for features, group in zip(self.features, groups, strict=True)
            if any(isinstance(reader, QueryReader | KeyReader) for reader in group.readers)
        )
        self.groups = nn.ModuleList(
            nn.ModuleList(
                PairReader(reader, group.features, heads, dim) for reader in group.readers
            )
            for group in groups
        )

    def read(
        self,
        tokens: Float[Tensor, "B T D"],
        stacks: Mapping[tuple[FeatureKey, ...], Float[Tensor, "B _ T T"]],
        views: dict[
            tuple[FeatureKey, ...], tuple[Float[Tensor, "B T _ T"], Float[Tensor, "B T _ T"]]
        ],
    ) -> tuple[Float[Tensor, "B Hd T T"] | None, tuple[RelativeWalkInputs, ...]]:
        terms = []
        relative = []
        for features, group in zip(self.features, self.groups, strict=True):
            for reader in group:
                bias, reading = reader.read(stacks[features], views[features], tokens)
                if bias is not None:
                    terms.append(bias)
                if reading is not None:
                    relative.append(reading)
        bias = sum(terms[1:], terms[0]) if terms else None
        return bias, tuple(relative)
