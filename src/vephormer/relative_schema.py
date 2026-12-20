"""Structural feature sources and the readers of their ordered pair coordinates.

Source identity contains the construction, never its requested length range.
Groups concatenate feature selections in order; every reader in a group has
independent parameters, and every expanded layer owns another copy.
"""

from typing import Annotated, Literal, assert_never, final

from pydantic import BeforeValidator, Field, PlainSerializer, model_validator

from vephormer.feature_schema import PostName
from vephormer.relation_schema import (
    MAX_COUNT_DEPTH,
    WalkConstruction,
    WalkRule,
    WalkWeighting,
)
from vephormer.schema import StrictModel


@final
class IndexRange(StrictModel):
    """A nonempty half-open range, serialized only as ``[start, stop]``."""

    start: int = Field(ge=0, le=64)
    stop: int = Field(ge=1, le=65)

    @model_validator(mode="after")
    def _nonempty(self) -> IndexRange:
        if self.stop <= self.start:
            raise ValueError("the index range is half-open [start, stop); stop must exceed start.")
        return self

    @property
    def width(self) -> int:
        return self.stop - self.start


def _index_pair(value: object) -> object:
    if isinstance(value, IndexRange):
        return value
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("the index range must be a pair [start, stop] denoting [start, stop).")
    return {"start": value[0], "stop": value[1]}


IndexPair = Annotated[
    IndexRange,
    BeforeValidator(_index_pair, json_schema_input_type=tuple[int, int]),
    PlainSerializer(lambda value: [value.start, value.stop], return_type=list[int]),
]


@final
class WalkSource(StrictModel):
    """Exact walk coordinates on a link query's token subgraph.

    The construction defines the length-indexed matrix family through its
    graph, admissible walks, path weighting and endpoint maps. Sources carry
    no learned parameters.
    """

    kind: Literal["subgraph_walk"]
    construction: WalkConstruction


@final
class SupergraphSource(StrictModel):
    """Whole-canonical-graph walks evaluated through the model's probe resource."""

    kind: Literal["supergraph_walk"]
    operator: Literal["A", "P", "D+A", "D-A"]
    sketch: Literal["probes"]


SourceSpec = Annotated[WalkSource | SupergraphSource, Field(discriminator="kind")]


@final
class FeatureSelection(StrictModel):
    """One source's coordinates, in their natural order, and the transform they are read through.

    ``lengths`` selects a walk source's lengths; supergraph walks use their
    probe resource's coordinates.
    """

    source: SourceSpec
    post: PostName
    r"""Applied elementwise to every selected coordinate before any reader
    sees it. ``log1p`` is admitted on a walk count alone, where it turns the
    count's multiplicative growth with length into additive growth; a
    probability is already below one, where it is nearly the identity. It maps
    a zero to zero, so a coordinate's support is unchanged."""
    lengths: IndexPair | None = None

    @model_validator(mode="after")
    def _selection(self) -> FeatureSelection:
        counts = (
            isinstance(self.source, WalkSource)
            and self.source.construction.weighting == WalkWeighting.COUNT
        )
        match self.post:
            case PostName.NONE:
                pass  # the coordinates as built
            case PostName.LOG1P:
                if not counts:
                    raise ValueError("post 'log1p' reads a walk count; this source is not one.")
            case PostName.LOG1P_ABS | PostName.LOG1P_N:
                raise ValueError(
                    f"a pair feature takes post 'none' or 'log1p', got {self.post.value!r}."
                )
            case unreachable:
                assert_never(unreachable)
        match self.source:
            case WalkSource(construction=construction):
                if self.lengths is None:
                    raise ValueError("walk features require lengths.")
                # The count bound guards a raw count added to a half-precision
                # bias; under log1p a count is below 50 at any length named here.
                maximum = (
                    MAX_COUNT_DEPTH
                    if construction.walk == WalkRule.NONBACKTRACKING
                    and construction.weighting == WalkWeighting.COUNT
                    and self.post == PostName.NONE
                    else 40
                )
                if self.lengths.stop > maximum + 1:
                    raise ValueError(f"{construction!r} permits lengths through {maximum}.")
            case SupergraphSource():
                if self.lengths is not None:
                    raise ValueError("a probe resource specifies its own coordinates.")
            case unreachable:
                assert_never(unreachable)
        return self

    @property
    def width(self) -> int:
        if self.lengths is not None:
            return self.lengths.width
        raise ValueError("supergraph feature width belongs to the model's probe resource.")

    @property
    def selected_indices(self) -> tuple[int, ...]:
        if self.lengths is not None:
            return tuple(range(self.lengths.start, self.lengths.stop))
        raise ValueError("this source does not select sequence indices.")


@final
class ZeroInit(StrictModel):
    """Zero coefficients or output table; an independent product keeps its key start."""

    kind: Literal["zero"]


@final
class WalkInit(StrictModel):
    """Coefficient one on the source's length-one coordinate."""

    kind: Literal["walk"]


@final
class FirstInit(StrictModel):
    """Put a coefficient on the first coordinate, leaving the others zero."""

    kind: Literal["first"]
    coefficient: float


CoefficientInit = Annotated[ZeroInit | WalkInit | FirstInit, Field(discriminator="kind")]


@final
class LinearReader(StrictModel):
    r"""$s\theta_h^\top\zeta_{ij}$."""

    kind: Literal["linear"]
    scale: float = Field(gt=0)
    init: CoefficientInit


@final
class QueryReader(StrictModel):
    r"""$s(A_hq_i)^\top\zeta_{ij}$; the projection is learned independently of the key reader."""

    kind: Literal["query"]
    scale: float = Field(gt=0)
    init: ZeroInit


@final
class KeyReader(StrictModel):
    r"""$s(B_hk_j)^\top\zeta_{ij}$ or the reversed pair vector, as named."""

    kind: Literal["key"]
    scale: float = Field(gt=0)
    init: ZeroInit
    orientation: Literal["from_receiver", "from_sender"]


@final
class QuadraticReader(StrictModel):
    r"""$s\zeta_{ij}^\top D_h\zeta_{ij}$, including cross-source products within this group."""

    kind: Literal["quadratic"]
    scale: float = Field(gt=0)
    init: ZeroInit


@final
class KernelProductReader(StrictModel):
    r"""$s F_hG_h^\top$ over token indices; tied filters give $F_hF_h^\top$.

    $F_{h,im}=\sum_k\theta_{hk}\zeta_{imk}$ is the pair stack filtered to one
    matrix per head, so the reading is $s\sum_m F_{h,im}G_{h,jm}$: a product
    over the *token* index, scoring two tokens by how alike their filtered
    profiles to the whole token set are rather than by the walk between them.
    Kernel here is the pair-similarity sense and not this project's usual one,
    a compute kernel.

    Tied filters make that the Gram matrix of $F_h$'s rows, which is positive
    semi-definite: every token's self-bias is then non-negative and a cross
    term is bounded by the geometric mean of the two self terms. An additive
    reader of the same coordinates carries no such constraint, so the tied and
    independent forms are different hypotheses rather than a detail of
    parameterization.

    ``init`` sets the query filter. An independent exact-walk key starts at
    the first length-zero walk coordinate. Tied filters with a zero start have zero gradient on both sides.
    """

    kind: Literal["kernel_product"]
    scale: float = Field(gt=0)
    init: CoefficientInit
    tying: Literal["tied", "independent"]


@final
class GatedLinearReader(StrictModel):
    r"""$s\sum_k(\theta_{hk}+a_{hk}(x_i)b_{hk}(x_j))\zeta_{ijk}$, with tanh gates."""

    kind: Literal["gated_linear"]
    scale: float = Field(gt=0)
    init: CoefficientInit


ReaderSpec = Annotated[
    LinearReader
    | QueryReader
    | KeyReader
    | QuadraticReader
    | KernelProductReader
    | GatedLinearReader,
    Field(discriminator="kind"),
]


@final
class EncodingGroup(StrictModel):
    """An ordered feature vector and independently parameterized readers of it.

    Source specifications are structural references; no aliases participate
    in identity. An absent group contributes nothing. Exact duplicate
    selections are refused within a vector, where they create redundant
    coordinates, but may be shared by groups with distinct readers.
    """

    features: tuple[FeatureSelection, ...] = Field(min_length=1)
    readers: tuple[ReaderSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _compatible(self) -> EncodingGroup:
        if len(set(self.features)) != len(self.features):
            raise ValueError("a group repeats an identical feature selection.")
        source = self.features[0].source
        probes = any(isinstance(f.source, SupergraphSource) for f in self.features)
        for reader in self.readers:
            if probes and (
                len(self.features) != 1
                or not isinstance(reader, LinearReader | KernelProductReader)
            ):
                raise ValueError(
                    "a probe representation requires one source and linear or kernel_product readers."
                )
            if not isinstance(reader, LinearReader | KernelProductReader | GatedLinearReader):
                continue
            init = reader.init
            if (
                isinstance(reader, KernelProductReader)
                and reader.tying == "independent"
                and not probes
                and not any(f.lengths is not None and f.lengths.start == 0 for f in self.features)
            ):
                raise ValueError(
                    "independent kernel products require a length-zero walk coordinate to initialize the key filter."
                )
            if (
                isinstance(init, WalkInit)
                and not isinstance(source, SupergraphSource)
                and (len(self.features) != 1 or 1 not in self.features[0].selected_indices)
            ):
                raise ValueError("walk initialization requires one sequence including index one.")
        return self


EncodingGroups = Annotated[
    tuple[EncodingGroup, ...],
    PlainSerializer(
        lambda groups: [group.model_dump(mode="json") for group in groups], return_type=list
    ),
]
"""Immutable groups serialized as JSON/YAML lists in records and CLI payloads."""
