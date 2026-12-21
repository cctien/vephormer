"""The experiment schema: every knob a run is configured by, and nothing else.

`ExperimentConfig` is what a YAML file (plus OmegaConf dot-overrides)
parses into and what ``config.json`` records, so this module fixes what is
configuration as against what is provenance (``results.PROVENANCE_KEYS``) or
compute strategy. Field docstrings carry the *why* of each default; the
validators exist so a typo or an impossible combination fails here rather than
after a feature precompute that at OGB scale is hours long.

Deliberately light on imports -- pydantic plus the torch-free feature schema in
``features.spec`` -- so validating a config costs nothing.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal, assert_never, final, get_args

from vephormer_workbench.run.cli_common import resolve_config_dict
from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from vephormer.link_prediction.features.spec import (
    TABLE_CLOSED_FORM_DEPTH,
    AttributeEdgeLift,
    AttributePropagation,
    BasisName,
    FeaturesConfig,
    GramSpec,
    OperatorName,
    PostName,
    StandardizeName,
    StrictModel,
    VectorName,
    WalkSpec,
    carried_by_pass,
    check_fused_supported,
    default_features,
    resolve_walk_cell,
)
from vephormer.relation_schema import (
    LeviWalkConstruction,
    SubgraphWalkFactorsSpec,
    TokenWalkConstruction,
)
from vephormer.relative_schema import (
    EncodingGroup,
    EncodingGroups,
    KernelProductReader,
    LinearReader,
    SupergraphSource,
    WalkSource,
)
from vephormer.schema import (
    BLOCK_NAME_PATTERN,
    FilterSides,
    MaskName,
    MatmulPrecisionName,
    OptionName,
    PairTerm,
    RelationName,
    TokenClass,
    check_block_name,
    resolve_trunk,
)
from vephormer.train_common import LRScheduleName

DatasetName = Literal[
    "cora",
    "citeseer",
    "pubmed",
    "ogbl-collab",
    "ogbl-ddi",
    "ogbl-ppa",
    "ogbl-citation2",
    # MPLP attribute-free graphs (no node features, random split, no HeaRT
    # negatives -- only ``eval_settings: [benchmark]`` is valid).
    "usair",
    "ns",
    "pb",
    "yeast",
    "celegans",
    "power",
    "router",
    "ecoli",
    # The heterophilic Wikipedia graphs, read under one of two protocols
    # (`HeterophilicProtocolName`), each with a split this project draws -- only
    # ``eval_settings: [benchmark]`` is valid.
    "chameleon",
    "squirrel",
    "chameleon-filtered",
    "squirrel-filtered",
]

EvalSettingName = Literal["benchmark", "heart"]
"""Whose evaluation negatives a setting ranks against.

``benchmark`` is the dataset's own published protocol, what HeaRT calls
"the existing setting": OGB's ``split_edge[...]["edge_neg"]``, per-source
for ogbl-citation2; HeaRT's Planetoid split files; and for the MPLP graphs,
which publish no pool, a draw reproducing PyG's ``train_test_split_edges``,
the routine MPLP's own Table 1 is built with; for the heterophilic graphs,
which publish no split either, a draw by HeaRT's own existing-setting
procedure (`data.load_heterophilic`).
``heart`` is HeaRT's replacement: K = 500 heuristic-selected hard negatives
per positive, read from HeaRT's files (``heart_mirror``).

Both members name a source, which is the axis that varies. A name
describing how the negatives were drawn would be read as "we drew these" of
a published pool -- the reading that matters, since it decides whether a
number is comparable to the literature at all.

Named once for the same reason as
`LRScheduleName`: ``metric_for_setting``
dispatches on the closed set."""

ContextTokenSetName = Literal["v", "v+e"]
"""Which classes the sampled context contributes tokens for.

``v`` gives a token to each sampled context vertex; ``v+e`` gives
one to each of its edges incident to a query endpoint as well, so both
classes stand as tokens of their own. The query's own three tokens are
unconditional and outside this choice, which is why the name says *context*:
it governs the neighbourhood, not the sequence.

The graph pipeline's ``TokenSetName`` is the analogue and carries four more
members -- the single-class arms and their information-matched sums. They are
absent here rather than unimplemented-but-named: an ``e`` needs the
line-graph relation among incident edges, since the Levi adjacency joins an
edge token to its context vertex and that token would not exist, and a sum
arm needs one class's input folded into the other. Grow this literal when the
arm is built, so a config cannot name a scheme the model does not have.
"""


ReadoutName = Literal["query_edge", "endpoint_pair"]
r"""What the head reads.

``query_edge`` reads the query edge's token, one of the query's three tokens.
``endpoint_pair`` gives the query no edge token and reads its two endpoint
tokens through $[h_u + h_v, h_u \odot h_v]$, a function symmetric in the
endpoints that holds the Hadamard readout; it is the vertex-only token set's
head, where no edge is a token."""

ScalarEncodingName = Literal["binned", "thermometer"]
r"""How a token reads a nonnegative integer quantity of the graph's records.

``binned`` reads an embedding row per bucket, every value from a cap on
sharing the last bucket.
``thermometer`` reads a linear map of the piecewise-linear encoding over fixed
edges $b_0 < \dots < b_T$,
$e_t = \operatorname{clamp}((x - b_t) / (b_{t+1} - b_t), 0, 1)$
(`subgraph_transformer.ThermometerEncoding`).
At the integer edges below the cap it is the binned table written as cumulative
increments, so it adds only the sharing between neighbouring values and a tail
read past the cap."""

FeatureGraphName = Literal["graph", "subgraph"]
"""Where the walk cells of every token are evaluated.

``graph`` evaluates them on the whole graph carried onto the query's
canonical, the tables and the endpoint pass. ``subgraph`` evaluates the same
cells on the subgraph the token set defines and nothing outside it, with the
subgraph's own degrees and vertex count, and with the query edge joined as the
canonical joins it: the subgraph a vertex-only token set induces in the
canonical graph, and under ``v+e`` the token set's own vertices and edges -- at
extent 8 the induced ball, at extent 4 the star of the edges incident to an
endpoint, with no edge between two neighbours. The local encoding's ablation:
nothing the tokens do not hold reaches their cells."""

SubgraphReading = Literal["vertex_return", "edge_return", "query_u", "query_v", "query_pair"]
r"""The cells a ``subgraph`` run evaluates on its subgraph, each a walk cell on
``P`` in the monomial basis read at a token: a vertex's return
$e_w^\top P^k e_w$, an edge's $e_a^\top P^k e_b / d_b$, and a token's
entries to the query endpoints at its sensor."""


def subgraph_reading(spec: object, token_class: TokenClass) -> SubgraphReading:
    """The reading a ``subgraph`` run gives a feature spec, raising for one it
    does not evaluate; the one owner of what the local cells implement."""
    if not isinstance(spec, WalkSpec):
        # A pydantic validator reports a ValueError, not a TypeError.
        raise ValueError(  # noqa: TRY004
            f"model.feature_graph='subgraph' evaluates walk cells alone; got {type(spec).__name__}."
        )
    if spec.operator != OperatorName.WALK or spec.basis != BasisName.MONOMIAL:
        raise ValueError(
            "model.feature_graph='subgraph' evaluates walks on P in the monomial basis; got "
            f"operator={spec.operator!r}, basis={spec.basis!r}."
        )
    if spec.recombined:
        raise ValueError(
            "model.feature_graph='subgraph' reads every term as its own column; got "
            f"combine={spec.combine.kernel!r}."
        )
    if spec.post not in (PostName.NONE, PostName.LOG1P_N) or spec.sketch != "none":
        raise ValueError(
            "model.feature_graph='subgraph' reads posts 'none' and 'log1p_n' exactly; got "
            f"post={spec.post!r}, sketch={spec.sketch!r}."
        )
    if spec.standardize not in (StandardizeName.ZSCORE, StandardizeName.IDENTITY):
        raise ValueError(
            "model.feature_graph='subgraph' standardizes by 'zscore' or 'identity'; got "
            f"{spec.standardize!r}."
        )
    match token_class, spec.signal, spec.sensor:
        case "v", VectorName.SELF_MEAN, VectorName.SELF_MEAN:
            return "vertex_return"
        case "e", VectorName.SELF_V_OVER_D, VectorName.SELF_U:
            return "edge_return"
        case _, VectorName.QUERY_U, VectorName.SELF_MEAN:
            return "query_u"
        case _, VectorName.QUERY_V, VectorName.SELF_MEAN:
            return "query_v"
        case _, VectorName.QUERY_PAIR, VectorName.SELF_MEAN:
            return "query_pair"
    raise ValueError(
        f"model.feature_graph='subgraph' has no {token_class!r} cell with signal={spec.signal!r} "
        f"and sensor={spec.sensor!r}; it evaluates a vertex's return (self.mean, self.mean), an "
        "edge's (self.v/d, self.u), and the entries to the query endpoints (query.u, query.v, "
        "query.pair at self.mean)."
    )


@final
class TrainDraw(StrictModel):
    """A random probe draw for training: how many probes, and how often a
    fresh matrix is drawn."""

    count: int = Field(..., ge=1)
    """``m``, the probes drawn; the sketch rides the flash kernel as ``m``
    extra head dimensions, so ``head_dim + m`` is bounded by 256."""
    redraw: Literal["per_forward", "per_epoch"]
    """When training draws a fresh probe matrix: every forward, or once an
    epoch and held across its steps. The propagation is ``depth`` sparse
    products over the whole graph, so on a graph of millions of edges a
    per-forward draw pays it thousands of times an epoch where a per-epoch
    draw pays it once. What a held draw risks is that a token's coordinates
    stand for its vertex across the steps that share them, where a fresh
    draw is noise a projection cannot fit; which cadence a graph tolerates
    is measured, not derived."""


@final
class ProbesConfig(StrictModel):
    """The probes: a matrix ``Z`` of ``n`` rows propagated through
    ``operator`` to ``depth`` on the training graph, once per draw, and read
    by every block whose factors are ``kind: "supergraph_walk"`` and every cell whose
    ``sketch`` is ``probes`` (`link_prediction.features.spec.SketchName`).

    Per forward each token's rows are carried onto the canonical graph
    through the exact token-to-endpoint entries, so a training edge and a
    held-out one read one kernel. A random draw of ``m`` Rademacher columns
    makes every reading an unbiased estimate of the entry it names, with
    ``Z Z^T / m`` standing for the identity; ``"exact"`` propagates the
    identity itself, so every reading is the entry, at ``n`` columns per
    row, which is for graphs of a few thousand vertices. One resource per
    model is the point of the field sitting on it: the propagation is the
    expensive part, and every reader shares it.
    """

    operator: ProbeOperatorName
    depth: int = Field(..., ge=1, le=12)
    """``K``, the polynomial degree; the stack holds ``K + 1`` powers. Bounded
    because the correction's coefficient recurrence is quadratic in it, and
    because its exact entries are read per batch from the query endpoints'
    columns materialized through depth ``K - 2``, so a batch costs their
    ``(K - 2)``-hop neighbourhoods: on a graph of mean degree in the tens,
    ``4`` is the largest depth whose columns stay a small fraction of the
    graph, and ``5`` materializes three-hop columns.

    Both reasons are cost, and neither is a depth past which the powers stop
    carrying. How far ``P^k`` sits from stationary is the graph's mixing time,
    which a sparse graph makes long: the relaxation time of the largest
    component is 210 steps on cora's training graph and 569 on citeseer's, so
    at every depth this field admits, those two have not begun to mix. Read a
    shallow window as a budget rather than as a claim about what the deeper
    powers would carry."""
    train: TrainDraw | Literal["exact"]
    """The training draw: a random one with its count and cadence, or the
    identity, which has no cadence -- there is nothing to redraw."""
    eval: int | Literal["exact"]
    """The probe count at evaluation, one fixed draw per graph so scores are
    deterministic; ``"exact"`` as above."""

    @field_validator("eval")
    @classmethod
    def _positive(cls, value: int | Literal["exact"]) -> int | Literal["exact"]:
        if value != "exact" and value < 1:
            raise ValueError(f"a probe count is at least 1, got {value}.")
        return value

    def count(self, training: bool) -> int | Literal["exact"]:
        """The probe count of one mode."""
        if not training:
            return self.eval
        if self.train == "exact":
            return "exact"
        return self.train.count

    @property
    def exact(self) -> bool:
        """Whether either mode propagates the identity, which routes the
        factors through the pair path."""
        return self.train == "exact" or self.eval == "exact"


@final
class SupergraphWalkFactorsSpec(StrictModel):
    r"""A block's factors as a walk kernel on the whole base graph between its
    tokens, whose walks reach beyond the ball, read through the probes: per head, the attending token's filtered row against the
    attended token's row inside the attention's dot product,

    $$\frac{s}{m} \langle \xi_i^h, \zeta_j^h \rangle, \qquad
    \xi_i^h = \sum_k \gamma_{hk} (M^c)^k Z \big|_i ,$$

    the sketch of $f_h(M^c)_{ij}$ for the head's polynomial $f_h$ on the
    canonical operator, with $\zeta_j$ what ``filter`` says the key side
    carries. The resource is `VephormerConfig.probes`, one per model, and
    ``operator`` restates its operator so the block reads on its own; the
    validator holds the two equal. Legal on an unmasked block only, since
    the flat masked attention reads no factors.
    """

    kind: Literal["supergraph_walk"]
    operator: ProbeOperatorName
    """The operator the kernel is a polynomial in, the probes' own."""
    sketch: Literal["probes"]
    """What the kernel is read through. A pair entry at every token pair
    has no table and no pass, so the probes are its one evaluator; the slot
    is the cells' (`link_prediction.features.spec.SketchName`), spelled so a
    block names the resource it reads."""
    filter: FilterSides
    """`schema.FilterSides`: which sides carry a learnable filter. The key
    table of ``qk`` starts at the raw row, coefficient one at depth zero,
    so that arm begins exactly at ``q`` whatever ``init`` gives the query
    table. On ``A`` a sketched two-sided product's noise grows with the
    product of two row norms, so there ``qk`` and ``q=k`` are for the
    identity probe -- which the pair path does not hold, so on ``A`` they
    are for graphs the flash path fits."""
    init: Literal["zero", "walk"] = "zero"
    """Where each head's polynomial starts: at zero, so the arm begins exactly
    at the model without factors; or at the depth-one walk, coefficient one."""
    scale: float = Field(1.0, gt=0)
    """A fixed multiplier on the factor term, since ``P``'s entries are of order
    ``1/d`` where a logit is of order one."""


@final
class BlockSpec(StrictModel):
    r"""One kind of block of the ball model's trunk: attention over ``mask``
    with grouped ``relative_encoding`` readers, and after it the
    message-passing step over ``mpnn`` where one is named.

    The mask and the step name a graph on the token set from the vocabulary
    both pipelines share (`schema.RelationName`), and which of them a token
    set carries at an extent is `legal_relations`. The schema admits linear
    and kernel-product readers of subgraph walks or supergraph probes.
    `kernel_readers` lowers them to the flat attention's dense, pair, or
    factored representation. The mask fixes the keys a token attends
    to; the step is PENCIL's per-layer residual,
    $X \leftarrow Z + P_l\,\tilde D^{-1}(\tilde A + I)\,Z$ over the named
    relation after the block, with $P_l$ starting at zero so the arm
    carrying it begins exactly at the arm without it. PENCIL's operator and
    residual placement, not its projection or its operand: theirs is a
    linear map followed by a GELU, started at a small random draw, where
    $P_l$ here is linear alone and zero; and theirs runs over the sampled
    vertices with the target edge removed and the two task tokens untouched,
    where here it runs over every token of the named relation on the run's
    canonical, the query edge included wherever the canonical holds it.
    Absent by default,
    since the model's commitment is the opposite -- structure as features,
    not as architecture -- so the two are arms of one comparison rather than
    a default and an ablation; PENCIL's ablation credits the step with 7.6
    MRR on cora and 16.8 on pubmed.

    A name's letter fixes the mask and says nothing of the step, so ``A`` with
    a step is what the stems spell ``_mpnn``: the same block with the residual
    after it.
    """

    name: str = Field(pattern=BLOCK_NAME_PATTERN)
    """What `VephormerConfig.layer_stack` calls this block."""
    mask: MaskName
    relative_encoding: EncodingGroups = ()
    mpnn: RelationName | None = None

    @property
    def walk_groups(self) -> tuple[EncodingGroup, ...]:
        """The groups read through `relative_encoding.EncodingReaders`.

        A group whose every source is a ``subgraph_walk`` is evaluated on the
        token set's own relation, exactly and without a probe, so it takes
        the shared reader framework the graph trunk uses: several sources
        concatenated in declaration order, and every reader whose term is a
        matrix of the segment's order. What is left goes to `kernel_readers`.
        """
        return tuple(
            group
            for group in self.relative_encoding
            if all(
                isinstance(feature.source, WalkSource) and feature.source.kind == "subgraph_walk"
                for feature in group.features
            )
        )

    @property
    def kernel_readers(self) -> tuple[SupergraphWalkFactorsSpec | SubgraphWalkFactorsSpec, ...]:
        """Lower the probe readers to the sketch evaluator.

        The ball's own walks go through `walk_groups`; what is left reads the
        whole graph through the model's shared probes, whose term rides the
        flash kernel's extra head dimensions.
        """
        result = []
        for group in self.relative_encoding:
            if group in self.walk_groups:
                continue
            if len(group.features) != 1:
                raise ValueError("a link probe group takes one source.")
            feature = group.features[0]
            source = feature.source
            for reader in group.readers:
                match reader:
                    case LinearReader() | KernelProductReader():
                        pass  # the two readings the sketch evaluator lowers
                    case _:
                        raise ValueError(
                            "a link probe group supports linear and kernel_product readers."
                        )
                if reader.init.kind not in ("zero", "walk"):
                    raise ValueError("link readers require zero or walk initialization.")
                sides = (
                    FilterSides.Q
                    if isinstance(reader, LinearReader)
                    else FilterSides.Q_EQUALS_K
                    if reader.tying == "tied"
                    else FilterSides.QK
                )
                match source:
                    case SupergraphSource(operator=operator, sketch=sketch):
                        result.append(
                            SupergraphWalkFactorsSpec(
                                kind="supergraph_walk",
                                operator=operator,
                                sketch=sketch,
                                filter=sides,
                                init=reader.init.kind,
                                scale=reader.scale,
                            )
                        )
                    case WalkSource(
                        kind="subgraph_walk",
                        construction=TokenWalkConstruction()
                        | LeviWalkConstruction() as construction,
                    ):
                        if feature.lengths is None or feature.lengths.start != 0:
                            raise ValueError("link subgraph readers require a length-zero prefix.")
                        result.append(
                            SubgraphWalkFactorsSpec(
                                kind="subgraph_walk",
                                construction=construction,
                                depth=feature.lengths.stop - 1,
                                filter=sides,
                                init=reader.init.kind,
                                scale=reader.scale,
                            )
                        )
                    case _:
                        raise ValueError(
                            "link relative_encoding requires subgraph_walk or supergraph_walk sources."
                        )
        return tuple(result)

    @model_validator(mode="after")
    def _readers(self) -> BlockSpec:
        if self.walk_groups and self.kernel_readers:
            raise ValueError(
                "flat link attention cannot combine subgraph and supergraph readers in one block."
            )
        if len({type(reader) for reader in self.kernel_readers}) > 1:
            raise ValueError(
                "flat link attention cannot combine subgraph and supergraph readers in one block."
            )
        return self


def legal_relations(
    extent: Extent,
    context_token_set: ContextTokenSetName | None,
) -> frozenset[RelationName]:
    """The relations a token set carries at an extent, the schema's end of
    the guard whose other end is the exhaustive build in
    ``subgraph_tokens.assemble_tokens``.

    At extent 2 the token set is the query's own three tokens, which hold
    no graph, so it carries none. Under ``v`` the query edge is the one edge token, so ``incidence`` is its two
    joins, ``line`` is empty and refused, and ``total`` is the base graph
    with those joins -- the operand the ``v`` arms run. At extent 4 the
    ball's vertices are not tokens, so ``base`` would be the query pair
    alone and is refused with ``total``; ``incidence`` there is the Levi
    graph with the absent vertices contracted, an edge token adjacent to its
    endpoint tokens and, through the common neighbour that is not a token,
    to that neighbour's other edge, which is the extent-4 rung of the
    ladder. ``line`` under ``v+e`` is every pair of edge tokens sharing a
    vertex of the subgraph, quadratic in the incident count at each
    endpoint, so it is legal and costs what a config should measure before
    an arm ships.
    """
    match extent, context_token_set:
        case 2, _:
            return frozenset()
        case 6, "v":
            return frozenset({"base", "incidence", "total"})
        case 4, "v+e":
            return frozenset({"incidence", "line"})
        case 6 | 8 | 10, "v+e":
            return frozenset({"base", "line", "incidence", "total"})
        case _:
            return frozenset()


def reaches_query_token(relation: MaskName, canonical: str) -> bool:
    """Whether attention or a step over ``relation`` carries anything into
    the query token: ``all`` always; a relation the query edge sits in only
    where the canonical holds the edge on every query, since on the others
    the token has no neighbour there (``subgraph_tokens.assemble_tokens``)."""
    if relation == "all":
        return True
    if canonical != "plus":
        return False
    return relation in ("incidence", "line", "total")


Extent = Literal[2, 4, 6, 8, 10]
"""How far a query's token set reaches into its Levi ball: the longest closed
walk through the query edge whose Levi nodes are tokens.

``2`` is the query alone, the three tokens ``u``, ``v`` and ``e_uv`` -- the
candidate edge-node's closed neighbourhood in the Levi graph -- with no
context; ``4`` admits the incident edges ``(u, w)``, ``(v, w)`` and no context
vertex -- the radius-two Levi ball, with the line-graph relation between a
common neighbour's two edges standing in for the vertex they share; ``6``
adds the ball's vertices, the token set of the sampled-context arms; ``8``
adds the edges among the ball's vertices, the whole induced ball and where
the community signal lives; ``10`` adds the second ring, every neighbour of
a ball vertex outside the ball and the query, with the edges joining the two
rings, the second hop of each endpoint. Each contains the one below, so the
extent is one integer rather than a choice of classes.

From extent 4 the context is the query's one-hop ball, ``N(u) u N(v)`` minus
the endpoints, cut to ``context_cap`` vertices by return mass where it is
larger. It is what makes a trunk propagation possible at all -- propagating
over three tokens is close to vacuous -- and that propagation is the larger
half of the gap to the token-based frontier.

The extent decides the token set a run computes over, so the ``assert_never``
dispatch in ``train._build_model`` fails the static check on a rung whose
model does not exist.
The model class is decided beside it, by `VephormerConfig.ball_model`: every
rung from 4 is the ball model, and extent 2 is the ball model under an empty
context where the config reads what only that model computes."""

EMPTY_BALL_KEY: Final = "empty_ball"
EMPTY_BALL: Final = {EMPTY_BALL_KEY: True}
"""The validation context admitting a `VephormerConfig.context_cap` of 0 above
extent 2, the ball model under an empty ball, which
`VephormerConfig.ball_view` builds for an extent-2 config and nothing a person
writes may spell."""

BallExtent = Literal[4, 6, 8, 10]
"""The rungs of `Extent` with a ball: what the ball model and the token
layout take, so a token set of the query alone cannot reach the draw."""

ContextCap = Annotated[int, Field(ge=0)] | Literal["whole"]
"""How many vertices of a ring a query keeps: a count, or ``"whole"`` for the
ring uncut, the token set then a function of the graph and the query alone.
Zero keeps none."""


@final
class TokenBudget(StrictModel):
    """The vertex-and-edge token set whose count, query by query, a
    vertex-only token set may not exceed."""

    extent: Literal[4, 6, 8]
    """The reference set's extent."""
    context_cap: ContextCap
    """The reference set's cap on the ball's vertices."""


@final
class TrainLossName(OptionName):
    r"""The objective a training step minimizes over one micro-batch's logits
    $s$, its positive rows $P$ and its negative rows $N$.

    The pairwise members compare every positive of the micro-batch with every
    negative of it, the rows the loader's shuffle put together, so a pair is
    drawn within the batch rather than per positive; a micro-batch holding one
    class alone contributes no pair and a zero loss.
    """

    BCE = "bce"
    r"""$-\frac{1}{|P|+|N|}\left(\sum_{p \in P} \log \sigma(s_p) + \sum_{n \in N} \log(1 - \sigma(s_n))\right)$:
    binary cross-entropy, each row scored alone."""

    AUC_SQUARE = "auc_square"
    r"""$\frac{1}{|P||N|} \sum_{p \in P} \sum_{n \in N} \left(1 - (s_p - s_n)\right)^2$: the
    squared-margin surrogate of the AUC, PLNLP's ``AUC`` loss."""

    PAIRWISE_LOGISTIC = "pairwise_logistic"
    r"""$\frac{1}{|P||N|} \sum_{p \in P} \sum_{n \in N} \log\left(1 + e^{s_n - s_p}\right)$: the
    logistic surrogate of the AUC over the same pairs."""

    NEO_GNN = "neo_gnn"
    r"""$\sum_{c \in \{s, f, j\}} \left(-\frac{1}{|P|} \sum_{p \in P} \log(q^c_p + \epsilon)
    - \frac{1}{|N|} \sum_{n \in N} \log \max(1 - q^c_n + \epsilon, \epsilon)\right)$,
    $\epsilon = 10^{-15}$:
    Neo-GNN's objective, the binary cross-entropy of its structural, feature and joint
    probabilities $q^s$, $q^f$, $q^j$ (`structural_heads.NeoGNNPairHead`), each a positive mean
    beside a negative mean, as HeaRT's Neo-GNN loop sums them.
    The floor binds only where $q^j_n$ rounds to one or past it, where HeaRT's term is the NaN
    of a logarithm of a non-positive number and its gradient a finite spike its clipping
    scales down; there the term is $-\log \epsilon$, the bound of the other two columns, with
    no gradient."""

    ADJACENCY_BCE = "adjacency_bce"
    r"""$-\frac{1}{|\Omega|} \sum_{(u, v) \in \Omega} \left(A_{uv} \log \sigma(s_{uv})
    + (1 - A_{uv}) \log(1 - \sigma(s_{uv}))\right)$, each logarithm floored at $-100$:
    the graph autoencoder's reconstruction of the training graph's adjacency $A$, binary,
    symmetric and with no self-loop, over every ordered pair $\Omega$ of its $n$ vertices at
    once, one optimizer step an epoch, as HeaRT's GAE trains on every dataset, its OGB
    ones included.
    $\Omega$ is all $n^2$ pairs, the diagonal a non-edge, under the inner product alone, and
    the $n(n - 1)$ pairs off the diagonal where the query edge's walk encodings add their
    term, since a vertex paired with itself is no query whose edge they could encode.
    The micro-batches are not read: the epoch scores the pairs in blocks of rows of the
    score matrix (`link_prediction.adjacency_loss`)."""


@final
class ContextSignal(OptionName):
    r"""What a context token is told about its place in the query, beside its
    class embedding and its inventory row.

    Every member is read by every context token through its ball vertex: a
    ball vertex carries its own value, an incident edge its vertex's, and an
    induced edge zeros but for the slot its own pair term names. So a member
    has a reader at every extent -- the incident edges at extent 4, the
    vertices from extent 6 -- and the set needs no extent rule. The members
    are concatenated in this order into one projection.
    """

    ENDPOINT_INCIDENCE = "endpoint_incidence"
    r"""$(a_w \wedge b_w,\ a_w \oplus b_w)$ for $a_w = A_{wu}$, $b_w = A_{wv}$: whether
    the ball vertex $w$ neighbours both query endpoints or exactly one, the
    labeling trick's two labels symmetrized under $u \leftrightarrow v$. Two
    numbers."""

    RETURN_MASS = "return_mass"
    r"""The three terms of the closed-walk mass of `subgraph_tokens.return_mass_terms`
    at the ball vertex, $P_{wu} + P_{wv}$, $P_{wu} A_{wv}$ and the walks through
    its induced edges to the other side; an induced edge carries its own pair
    term in the third slot. Three numbers, the first two of which the
    incidence reads as indicators, so the pair of members is the labeling
    trick continued to depth eight. At extent 10 a fourth term joins, the
    length-ten walks through the ring edges (`subgraph_tokens.ring_mass_terms`):
    a ball vertex carries the sum over its ring edges, a ring vertex its own
    return in that slot and zeros elsewhere, a ring edge its own term."""


ProbeOperatorName = Literal["A", "P", "D+A", "D-A"]
"""The operator a probe is propagated through, and the endpoint pass runs on:
the adjacency ``A``, the random walk ``P = D^-1 A`` with an isolated vertex's
row zero, or the signless and signed Laplacians ``D + A`` and ``D - A``. ``P``'s
powers are bounded by one entrywise, which keeps a sketch's noise of one scale
across depth; the others' grow with the degrees."""


EarlyStopKnob = (
    Annotated[int, Field(ge=0)]
    | dict[EvalSettingName, Annotated[int, Field(ge=0)]]
    | Literal["disabled"]
)
"""One early-stop knob: a scalar threshold broadcast across the active
settings, a per-setting dict (omit a setting to exempt it from this
knob alone), or ``"disabled"``."""

TrainNegResampleName = Literal["per_seed", "per_epoch", "per_epoch_pool"]
"""When training negatives are redrawn; the seed's per-epoch ``match``
dispatches on the closed set."""

MPLP_DATASETS: frozenset[str] = frozenset(
    {"usair", "ns", "pb", "yeast", "celegans", "power", "router", "ecoli"}
)
"""The attribute-free graphs, named once for both the validators here and the
loader dispatch in ``data.load_dataset``.

A name accepted by `DatasetName` but missing from the loader's dispatch
would pass config validation and then raise "Unknown dataset" at run start, so
the two readings of "is this an MPLP graph?" are the same object."""

HETEROPHILIC_DATASETS: frozenset[str] = frozenset(
    {"chameleon", "squirrel", "chameleon-filtered", "squirrel-filtered"}
)
"""The heterophilic Wikipedia graphs, named once for the validators here and the
loader dispatch in ``data.load_dataset``, as `MPLP_DATASETS` is."""

HeterophilicProtocolName = Literal["heart_existing", "disenlink"]
"""Which link-prediction protocol a heterophilic graph is read under.

``heart_existing`` is Platonov et al.'s undirected geom-gcn graph under HeaRT's
existing-setting procedure: one split, drawn once and pinned, the unique
undirected edges 85/5/10, one uniform non-edge per evaluation positive
(`data.load_heterophilic`).
``disenlink`` is DisenLink's setting (Zhou et al. 2022) as its code fixes
it, which Link-MoE's Table 10 cites but did not run: PyG's raw MUSAE graph,
its rows split 85/5/10 afresh for each seed, and five negatives per
evaluation row sharing its source (`data.load_disenlink`).
Both rank each positive against its split's whole negative pool.

The existing member is not spelled ``heart``, since that is an
`EvalSettingName` meaning HeaRT's hard negatives, which neither uses."""

DISENLINK_DATASETS: frozenset[str] = frozenset({"chameleon", "squirrel"})
"""The graphs PyG's raw MUSAE files hold, the only ones ``disenlink`` admits:
the filtered graphs are Platonov et al.'s and have no raw MUSAE counterpart."""


@final
class PairMLP(StrictModel):
    """Score the query with no trunk: its tokens as the input layer forms them,
    `terms` of them concatenated, through `VephormerConfig.head_norm`, then
    `hidden_layers` linear maps of width `width`, each followed by
    `VephormerConfig.mlp_activation` and `VephormerConfig.dropout`, then a
    linear map to the logit (`pair_head.PairMLPHead`).

    The token input is the ball model's, every encoding read on the model's
    canonical and every attribute projection and lift as the trunk's input has
    them, so what the scorer lacks against Vephormer is the attention among the
    tokens and nothing else.
    """

    terms: tuple[PairTerm, ...] = Field(min_length=1)
    """Which terms, concatenated in this order. Required and non-empty."""

    hidden_layers: int = Field(ge=1)
    """How many hidden linear maps, each with its activation and dropout."""

    width: int = Field(gt=0)
    """The width of every hidden layer."""

    @field_validator("terms")
    @classmethod
    def _check_terms_distinct(cls, terms: tuple[PairTerm, ...]) -> tuple[PairTerm, ...]:
        if len(set(terms)) != len(terms):
            raise ValueError(f"pair_mlp.terms repeats a term: {list(terms)!r}.")
        return terms


@final
class AttributeGCN(StrictModel):
    r"""Encode the vertex attributes by a graph convolutional network over the
    graph the model reads, in place of the attribute projection.

    $H^{(0)} = \mathrm{norm}(X)$ and
    $H^{(l)} = \hat A\, H^{(l-1)} W_l + b_l$ with
    $\hat A = \tilde D^{-1/2} (A + I) \tilde D^{-1/2}$ and $\tilde D = D + I$,
    a ReLU and `VephormerConfig.dropout` between layers and none after the last,
    every layer `VephormerConfig.hidden_dim` wide (`attributes.AttributeGCN`),
    the pre-norm being `VephormerConfig.attribute_pre_norm`.
    The graph is the one the ball is drawn on, the training graph with a
    training positive's own edge present, as a GCN link predictor runs it; the
    canonical reaches the walk encodings and not this pathway.
    """

    kind: Literal["gcn"]
    """The encoder, the tag of `VephormerConfig.attribute_gcn`'s union."""

    layers: int = Field(ge=1)
    """How many convolutions."""

    batch_edges: Literal["kept", "removed"]
    r"""In training, whether the graph the encoder propagates over keeps the
    pairs of the batch it holds -- every training positive's own edge -- or
    loses them for that step, as HeaRT's GCN and SAGE remove a batch's loss
    edges from the aggregation on the Planetoid graphs; at evaluation the
    graph is whole either way. The degrees in $\hat A$ are the graph's the
    step propagates over."""

    endpoint_class: bool
    r"""Whether an endpoint token adds the vertex class embedding and its walk
    projection to its encoder row, which with no endpoint walk cell is a
    learned constant $c$, so a decoder over $h_u \odot h_v$ also reads
    $c \odot (z_u + z_v)$.
    Without it the endpoint token is the encoder row, as a GCN link
    predictor's decoder reads it, plus whatever else the configuration adds
    to a vertex token (`VephormerConfig.learned_vertex_identity`), and
    `VephormerConfig.features` ``v`` is empty.
    The inner product reads the encoder rows whatever this holds."""

    weight_init: Literal["torch_default", "xavier_uniform"]
    r"""How each layer's weight and bias start (`attributes.initialize_linears`):
    as `torch.nn.Linear` draws them, or the weight Xavier-uniform and the bias
    zero, as PyG's ``GCNConv``, which HeaRT's GCN and GAE stack, and DGL's
    ``GraphConv`` reset theirs."""


@final
class AttributeSAGE(StrictModel):
    r"""Encode the vertex attributes by GraphSAGE over the graph the model
    reads, in place of the attribute projection:
    $H^{(0)} = \mathrm{norm}(X)$ and
    $H^{(l)} = \mathrm{mean}_{w \in N(v)} H^{(l-1)}_w\, W_l + b_l + H^{(l-1)}_v R_l$,
    the mean over the neighbours alone and zero for a vertex with none, a
    ReLU and `VephormerConfig.dropout` between layers and none after the last,
    every layer `VephormerConfig.hidden_dim` wide (`attributes.AttributeSAGE`),
    PyG's ``SAGEConv`` as HeaRT's SAGE stacks it.
    Told from `AttributeGCN` by `aggregation`; the graph is `AttributeGCN`'s.
    """

    kind: Literal["sage"]
    """The encoder, the tag of `VephormerConfig.attribute_gcn`'s union."""

    layers: int = Field(ge=1)
    """How many convolutions."""

    aggregation: Literal["mean"]
    """The neighbours' aggregation."""

    batch_edges: Literal["kept", "removed"]
    """As `AttributeGCN.batch_edges`."""

    endpoint_class: bool
    """As `AttributeGCN.endpoint_class`."""

    weight_init: Literal["torch_default", "xavier_uniform"]
    """As `AttributeGCN.weight_init`, over both maps of every layer;
    ``torch_default`` is PyG's ``SAGEConv``'s, whose maps are reset as
    `torch.nn.Linear` draws them."""


@final
class HadamardPairMLP(StrictModel):
    r"""Score the query with no trunk by Refined-GAE's decoder: `terms` of its
    tokens concatenated with no norm, then `hidden_layers` linear maps of width
    `VephormerConfig.hidden_dim`, each followed by $h_u \odot h_v$ added back
    where `product_residual` holds, `hidden_norm`,
    `VephormerConfig.mlp_activation` and `VephormerConfig.dropout`, then a linear
    map to the logit (`pair_head.HadamardPairMLPHead`).
    Told from `PairMLP` by its fields; its tokens are `PairMLP`'s.
    """

    terms: tuple[PairTerm, ...] = Field(min_length=1)
    """Which terms, concatenated in this order. Required and non-empty."""

    hidden_layers: int = Field(ge=1)
    """How many hidden linear maps, each with its norm, activation and dropout."""

    hidden_norm: Literal["layer_norm", "rms_norm", "none"]
    """The norm after each hidden linear map and its residual."""

    product_residual: bool
    r"""Whether each hidden linear map's output gains $h_u \odot h_v$, which
    `terms` must then name."""

    @model_validator(mode="after")
    def _check_terms(self) -> HadamardPairMLP:
        if len(set(self.terms)) != len(self.terms):
            raise ValueError(f"pair_mlp.terms repeats a term: {list(self.terms)!r}.")
        if self.product_residual and PairTerm.ENDPOINT_PRODUCT not in self.terms:
            raise ValueError(
                "pair_mlp.product_residual adds back h_u * h_v, which pair_mlp.terms does not "
                "read; add 'endpoint_product' or drop the residual."
            )
        return self


@final
class InnerProductPair(StrictModel):
    r"""Score the query by the graph autoencoder's decoder,
    $s = \langle z_u, z_v \rangle$ over the endpoints' attribute GCN rows $z$
    (`VephormerConfig.attribute_gcn`), with a learned linear map of the query
    edge's token added, $s = \langle z_u, z_v \rangle + w^\top h_e + b$, under
    ``linear`` (`pair_head.InnerProductPairHead`).
    The endpoints' tokens are not read, so an endpoint reads its GCN row alone.
    Told from `PairMLP` and `HadamardPairMLP` by its fields.
    """

    query_edge: Literal["unread", "linear"]
    """Whether the query edge's token, its walk encodings, adds a linear term."""


@final
class AttributeLightGCN(StrictModel):
    r"""Encode the vertex attributes by Refined-GAE's encoder, one weight and
    `steps` propagations over the graph the model reads, in place of the
    attribute projection:
    $H^{(0)} = \mathrm{norm}(\rho(X))$, $H^{(1)} = \hat A H^{(0)} W$,
    $H^{(k+1)} = \hat A\, \mathrm{drop}(\mathrm{norm}_k(H^{(k)}))$, and the
    steps' outputs summed under learned softmax weights, $\hat A$ being
    `AttributeGCN`'s, the pre-norm `VephormerConfig.attribute_pre_norm`, the
    dropout `VephormerConfig.dropout` and every row
    `VephormerConfig.hidden_dim` wide (`attributes.AttributeLightGCN`).
    Told from `AttributeGCN` by its fields; the graph is `AttributeGCN`'s.
    """

    kind: Literal["light_gcn"]
    """The encoder, the tag of `VephormerConfig.attribute_gcn`'s union."""

    steps: int = Field(ge=1)
    """How many propagations, the first after the weight."""

    step_norm: Literal["layer_norm", "rms_norm", "none"]
    """The norm before each propagation after the first."""

    attribute_rows: Literal["as_given", "unit_sum"]
    """The rows $\rho(X)$ the weight reads: as the dataset gives them, or each
    divided by its sum, as DGL's Planetoid loader gives Refined-GAE's."""

    batch_edges: Literal["kept", "removed"]
    """In training, whether the graph the encoder propagates over keeps the
    pairs of the batch it holds -- every training positive's own edge -- or
    loses them for that step; at evaluation the graph is whole either way."""

    endpoint_class: bool
    """As `AttributeGCN.endpoint_class`."""

    weight_init: Literal["torch_default", "xavier_uniform"]
    """As `AttributeGCN.weight_init`, of the one weight, which has no bias;
    Refined-GAE's release starts it Xavier-uniform, DGL's ``GraphConv``
    resetting it so."""


@final
class AttributeMPLPGCN(StrictModel):
    r"""Encode the vertices by MPLP's encoder, in place of the attribute projection: the
    `inputs`, input dropout `input_dropout`, then `layers` propagations by
    `AttributeGCN`'s $\hat A$ with no nonlinearity between them, the layers' outputs summed
    under learned weights no softmax normalizes, every row `VephormerConfig.hidden_dim` wide
    (`attributes.AttributeMPLPGCN`).
    Under ``pure`` one linear map and `VephormerConfig.dropout` come first and each
    propagation is parameter-free (the release's ``puregcn``); under ``gcn`` each propagation
    carries a map of its own, as PyG's ``GCNConv`` does.
    Read by `MPLPPair` alone; told from the other encoders by its fields.
    """

    kind: Literal["mplp_gcn"]
    """The encoder, the tag of `VephormerConfig.attribute_gcn`'s union."""

    convolution: Literal["pure", "gcn"]
    """``pure``: one map, then parameter-free propagations; ``gcn``: a map a propagation."""

    layers: int = Field(ge=1)
    """How many propagations, each output summed into the encoding."""

    inputs: Literal["attributes", "embedding", "attributes_and_embedding"]
    """The encoder's input: the vertex attributes, a learned embedding of every vertex
    `VephormerConfig.hidden_dim` wide started Xavier-uniform (the release's
    ``--use_embedding`` with ``--use_feature=False``), or both concatenated."""

    input_dropout: float = Field(ge=0.0, lt=1.0)
    """The dropout on the inputs, the release's ``--xdp``."""

    batch_edges: Literal["kept", "removed"]
    """As `AttributeGCN.batch_edges`; ``removed`` is the release's ``--mask_target``, which
    the estimator's graph follows too (`MPLPPair`)."""

    endpoint_class: bool
    """As `AttributeGCN.endpoint_class`; `MPLPPair` reads the encoder rows and needs it false."""

    weight_init: Literal["torch_default", "xavier_uniform"]
    """As `AttributeGCN.weight_init`, over every map: the release's ``puregcn`` map is a
    `torch.nn.Linear` its reset draws so, and its ``gcn`` maps PyG's ``GCNConv`` weights,
    started Xavier-uniform with a zero bias."""


@final
class MPLPPair(StrictModel):
    r"""Score the query by MPLP+'s predictor (`structural_heads.MPLPPairHead`): eight
    estimates of the pair's walk counts from random signatures of `signature_dim`
    coordinates, drawn afresh at every forward over the two-hop subgraph of the batch's
    endpoints on the graph the encoder propagates over, through a linear map, a batch norm,
    dropout `label_dropout` and a ReLU, beside $h_u \odot h_v$ of the encoder rows through two
    such layers under `VephormerConfig.dropout`, and a linear map to the logit; the query
    edge's token is appended to the last map's input under ``concatenated``.
    Needs `AttributeMPLPGCN`; told from the other scorers by its fields.
    """

    signature_dim: int = Field(gt=0)
    """The signature's coordinates, the release's ``--signature_dim``."""

    hub_degree: int | Literal["none"]
    """The degree within the subgraph from which a vertex takes a one-hot coordinate of its
    own rather than a random one, the release's ``--minimum_degree_onehot``, or ``none``."""

    node_weight: Literal["mlp", "resource_allocation", "adamic_adar", "none"]
    r"""Each signature's scale, the release's ``--use_degree``: a two-layer MLP of the
    encoder row and the degree, plus one; $(d + 1)^{-1/2}$; $\log(d + 1)^{-1/2}$; or one."""

    label_dropout: float = Field(ge=0.0, lt=1.0)
    """The dropout on the estimates' encoding, the release's ``--label_dropout``."""

    batchnorm_affine: bool
    """Whether every batch norm learns its scale and shift, the release's
    ``--batchnorm_affine``."""

    query_edge: Literal["unread", "concatenated"]
    """Whether the query edge's token, its walk encodings, joins the last map's input."""

    @field_validator("hub_degree")
    @classmethod
    def _check_hub_degree(cls, value: int | Literal["none"]) -> int | Literal["none"]:
        """A hub threshold of zero or less would make every vertex a hub."""
        if value != "none" and value < 1:
            raise ValueError(
                f"pair_mlp.hub_degree={value!r}; name a degree of 1 or more, or 'none'."
            )
        return value


@final
class NeoGNNPair(StrictModel):
    r"""Score the query by Neo-GNN as HeaRT runs it (`structural_heads.NeoGNNPairHead`):
    a structural probability from the learned overlap of the endpoints' rows of
    $A_1 + \beta A_1^2$, a feature probability from an MLP over `terms` of the query's tokens,
    the endpoints' being the encoder rows, `hidden_layers` linear maps of width `width` each
    followed by `VephormerConfig.mlp_activation` and `VephormerConfig.dropout` (HeaRT's
    ``mlp_score``), and their mix under learned softmax weights; trained under
    `TrainLossName.NEO_GNN`. Needs `AttributeGCN`; told from the other scorers by its fields.
    """

    terms: tuple[PairTerm, ...] = Field(min_length=1)
    """The feature MLP's terms, concatenated in this order."""

    hidden_layers: int = Field(ge=1)
    """The feature MLP's hidden maps, HeaRT's ``--num_layers_predictor`` less one."""

    width: int = Field(gt=0)
    """The feature MLP's hidden width."""

    adjacency: Literal["upper_triangle", "symmetric"]
    """$A_1$: the graph's entries above the diagonal, each training edge once from its lower
    endpoint, as HeaRT's Planetoid loop builds it from its one-orientation ``train_pos``, or
    every entry, as its OGB loop builds it from the symmetric edge index."""

    beta: float | None
    """The weight of $A_1^2$ in the structural matrix, HeaRT's ``--beta``, or ``None`` for
    $A_1$ alone, as its OGB loop reads ogbl-ppa and ogbl-citation2."""

    edge_dim: int = Field(gt=0)
    """The hidden width of $f_e$, HeaRT's ``--f_edge_dim``."""

    node_dim: int = Field(gt=0)
    """The hidden width of $f_n$, HeaRT's ``--f_node_dim``."""

    score_dim: int = Field(gt=0)
    r"""The hidden width of $g_\phi$, HeaRT's ``--g_phi_dim``."""

    structure_dtype: Literal["float64", "float32"]
    """The precision of the structural matrix and its three scalar MLPs: HeaRT builds them in
    double precision except on ogbl-ppa and ogbl-citation2."""

    @field_validator("terms")
    @classmethod
    def _check_terms_distinct(cls, terms: tuple[PairTerm, ...]) -> tuple[PairTerm, ...]:
        if len(set(terms)) != len(terms):
            raise ValueError(f"pair_mlp.terms repeats a term: {list(terms)!r}.")
        return terms


@final
class AttributeSIGN(StrictModel):
    r"""Propagate the vertex attributes as BUDDY does, parameter-free and once a graph, in place
    of the attribute projection (`attributes.AttributeSIGN`): $\hat A X$ at `sign_k` 0, and
    otherwise $X$ beside `sign_k` copies of $\hat A X$, as the reference's
    ``_generate_sign_features`` builds them; `BUDDYPair` maps them.
    Read by `BUDDYPair` alone; told from the other encoders by its fields.
    """

    kind: Literal["sign"]
    """The encoder, the tag of `VephormerConfig.attribute_gcn`'s union."""

    sign_k: int = Field(ge=0)
    """The reference's ``--sign_k``: 0 for one propagation, mapped by one linear map, and
    otherwise the blocks SIGN maps."""

    endpoint_class: bool
    """As `AttributeGCN.endpoint_class`; `BUDDYPair` reads the propagated rows and needs it false."""


@final
class BUDDYPair(StrictModel):
    r"""Score the query by BUDDY's predictor (`structural_heads.BUDDYPairHead`): the pair's
    estimated counts of the vertices at each pair of distances up to `hops` from its endpoints,
    from MinHash (`num_perm` permutations) and HyperLogLog sketches of every vertex's
    neighbourhoods on the graph the model holds (`sketches.subgraph_features`), through a linear
    map, a batch norm, a ReLU and dropout `label_dropout`; beside them, under `use_feature`, the
    endpoints' propagated attributes (`AttributeSIGN`) mapped to `VephormerConfig.hidden_dim`,
    multiplied elementwise, then a linear map, a batch norm, a ReLU and dropout `feature_dropout`;
    under `resource_allocation` the pair's RA through a batch norm; and a linear map of the
    concatenation to the logit, the query edge's token appended under ``concatenated``.
    Needs `AttributeSIGN`; told from the other scorers by its fields.
    """

    hops: Literal[1, 2, 3]
    """The reference's ``--max_hash_hops``: the farthest distance whose counts are estimated."""

    num_perm: int = Field(gt=0)
    """The MinHash permutations, the reference's ``--minhash_num_perm``; the HyperLogLog
    precision is fixed at the reference's ``--hll_p`` of 8 (`sketches.HLL_P`)."""

    use_zero_one: bool
    """Whether the counts at distance 0 from one endpoint and 1 from the other (and 2 at three
    hops) are kept, the reference's ``--use_zero_one``."""

    floor: bool
    """Whether a negative estimated count is read as zero, the reference's ``--floor_sf``."""

    normalized_counts: bool
    r"""Whether the counts are read beside their copies divided by $\sqrt{d_u d_v}$, the
    reference's ``--add_normed_features``."""

    resource_allocation: bool
    """Whether the pair's resource allocation joins the last map's input, the reference's
    ``--use_RA``."""

    use_feature: bool
    """Whether the endpoints' propagated attributes join, the reference's ``--use_feature``."""

    label_dropout: float = Field(ge=0.0, lt=1.0)
    """The dropout on the counts' encoding, the reference's ``--label_dropout``."""

    feature_dropout: float = Field(ge=0.0, lt=1.0)
    """The dropout on the attributes' encoding, the reference's ``--feature_dropout``."""

    sign_dropout: float = Field(ge=0.0, lt=1.0)
    """The dropout inside SIGN, the reference's ``--sign_dropout``, read where
    `AttributeSIGN.sign_k` is positive."""

    query_edge: Literal["unread", "concatenated"]
    """Whether the query edge's token, its walk encodings, joins the last map's input."""


@final
class VephormerConfig(StrictModel):
    """Vephormer: a pre-norm transformer over the query's Levi ball.

    The tokens are the structurally-featured Levi nodes within ``extent`` of
    the query edge at the Levi graph L(G^c), where ``c`` selects the
    canonical graph (``G^⊕`` for additive, ``G^⊖`` for subtractive): at
    extent 2 the three tokens (u, v, e_uv) and nothing else, from extent 4
    the query's one-hop ball beside them. All features are TEI by
    canonicalization to the chosen graph. No attention bias, no relative
    position encoding — everything is carried by input features and, from
    extent 4, by the relations among the tokens.
    """

    extent: Extent
    """How far the token set reaches into the query's Levi ball, `Extent`'s
    rungs.

    Required: the extent decides the token set a run computes over, so a
    config must say it rather than inherit a silent three-token shape."""

    context_cap: ContextCap | None = None
    """The most ball vertices a query keeps, or ``"whole"`` for the ball
    uncut; required from extent 4 and read by no other rung.

    A ball that fits is never cut, and one that does not is cut by return
    mass, common neighbours first and private ones by resource allocation
    (``subgraph_tokens.sample_ball``).
    Set it at the p99 of the ball size where that fits, so it binds on one
    query in a hundred and is a memory guard for hubs alone; on a graph whose
    p99 no card holds it is instead the largest the batch fits, and then it
    truncates most queries. Which of the two a run got is the coverage the
    log reports, the fraction of the ball kept: near one is a guard, well
    below one a truncation, and a cap chosen for memory is a hyperparameter
    of that run rather than a detail of it. Where the whole ball fits the
    batch, ``"whole"`` says so: the token set is then decided by the graph,
    with no draw at training and no cut whose coverage could follow the
    label. The token count per query is then
    ``3 + vertices + incident edges (+ induced edges from extent 8, + the
    ring's vertices and edges at 10)``, and a batch costs the sum of its
    balls.

    A cap of 0 would keep no vertex, leaving the query's three tokens, which
    are extent 2's, so a config refuses it and says ``extent: 2`` instead;
    only `ball_view` builds it, through `EMPTY_BALL`."""

    context_ring_cap: ContextCap | None = None
    """The most second-ring vertices a query keeps, or ``"whole"``; required
    at extent 10 and read by no other rung.

    A cap of its own rather than a share of `context_cap`: a ring vertex's
    return carries one more inverse degree than a ball vertex's, so one
    ranked list over both rings would cut a hub's whole ring before any of
    its ball. The ring is drawn from the kept ball and cut by its length-ten
    return (``subgraph_tokens.ring_mass_terms``), so every ring vertex keeps
    a parent and the token set stays a subgraph. The same rule of thumb as
    the ball's: the ring's p99 where it fits, ``"whole"`` where the whole
    ring does."""

    readout: ReadoutName = "query_edge"
    """`ReadoutName`: the query edge's token, or the endpoint pair of the
    vertex-only token set."""

    token_budget: TokenBudget | None = None
    """The reference token set a vertex-only set is held under, query by query:
    the ball's vertices by return mass and then the ring's fill what the
    reference set's count leaves after the two endpoints, so the set never
    holds more tokens than the reference on any query. Present exactly under
    ``readout: endpoint_pair``, where the caps are ``"whole"`` and the budget
    is what cuts."""

    feature_graph: FeatureGraphName = "graph"
    """`FeatureGraphName`: the whole graph, or the subgraph the tokens define."""

    context_signals: list[ContextSignal] = Field(default_factory=list)
    """What a context token is told about its place in the query beyond its
    class embedding and its inventory row, `ContextSignal`'s members in any
    order, each once. Empty is a token told nothing, a legitimate rung of the
    ladder and the one the probe arms run, so it is the default; the field is
    legal from extent 4 only, there being no context token at extent 2."""

    context_token_set: ContextTokenSetName | None = None
    """Which classes the sampled context contributes tokens for.

    ``None`` exactly when there is no context to speak of -- the extent is
    2 -- and required otherwise, since which classes become
    tokens changes what the run computes and no value of it is the obvious
    one. `ContextTokenSetName` carries the members' meanings.

    ``v`` is the class ablation: extent 6 with its incident edges
    withheld, a rung of the ladder with a hole in it, so it is legal at
    extent 6 alone. This repository's differentiator is that the two
    classes stand as tokens of equal standing, and this is where a
    link-prediction config says so.

    A context token carries what its class carries and nothing less: a
    context vertex the ``features.v`` inventory the endpoints read, an
    incident edge the ``features.e`` inventory the query edge reads, each
    gathered from a table evaluated once over the graph and carried onto the
    query's canonical at the token (``link_prediction.context_tables`` owns
    which cells that reaches). The vertex table is a propagation pass over the graph, and
    the edge table a second one -- on ogbl-ppa each is the feature bundle's
    cost again -- which is the price of the scheme rather than a switch.
    """

    layer_stack: str | None
    """The trunk as block names, in the grammar of `schema.expand_layer_stack`
    (``A^4``, ``A I^2 A``); the expansion's length is the depth. Each name
    starts with its block's mask letter (`schema.check_block_name`): ``A``
    attends over the whole segment, ``B``, ``L`` and ``I`` over a token's
    neighbours in that relation, ``T`` over the total graph. At extent 2 the
    tokens hold no graph, so the stack is ``A`` throughout.

    A masked layer is where the ball's adjacency reaches attention itself
    rather than a residual beside it: PENCIL's tokens carry their adjacency
    rows and ESA alternates masked and unmasked layers, and neither has a
    counterpart in an all-``A`` trunk. Required, with `blocks`, so a config
    carries what its trunk computes; ``None`` exactly under `pair_mlp`, which
    scores the query with no trunk."""

    blocks: list[BlockSpec]
    """The legend of `layer_stack`: one block per name the stack uses, and no
    other, with the mask and the step it stands for (`BlockSpec`). A list, so a
    later config layer replaces it whole and no block of a base survives a
    trunk it does not belong to; empty exactly where `layer_stack` is ``None``."""

    @property
    def layers(self) -> tuple[BlockSpec, ...]:
        """The block each layer runs, in order; none without a trunk."""
        if self.layer_stack is None:
            return ()
        return resolve_trunk(self.layer_stack, self.blocks)

    pair_mlp: (
        PairMLP | HadamardPairMLP | InnerProductPair | MPLPPair | NeoGNNPair | BUDDYPair | None
    ) = None
    """Score the query's tokens with no trunk (`PairMLP`, `HadamardPairMLP`,
    `InnerProductPair`, `MPLPPair`, `NeoGNNPair`, `BUDDYPair`), or ``None``
    for the trunk and its linear head, which is what every record written before
    this field existed ran. Present exactly where `layer_stack` is ``None``; its
    tokens are the ball model's input layer, so at extent 2 it builds that model
    (`ball_model`)."""

    attribute_gcn: (
        Annotated[
            AttributeGCN | AttributeSAGE | AttributeLightGCN | AttributeMPLPGCN | AttributeSIGN,
            Field(discriminator="kind"),
        ]
        | None
    ) = None
    """Encode the vertex attributes by a GCN over the graph (`AttributeGCN`,
    `AttributeSAGE`, `AttributeLightGCN`, `AttributeMPLPGCN`, `AttributeSIGN`), or
    ``None`` for the attribute projection, which is what every record written
    before this field existed ran. Needs ``"v"`` in `attributes`, builds the
    ball model, which holds the graph it convolves over, at extent 2 too
    (`ball_model`), and excludes `attribute_propagation`, whose correction is
    written for the projection's rows."""

    probes: ProbesConfig | None = None
    """The probes (`ProbesConfig`), one propagated resource that every
    ``walk`` factors block and every sketched cell reads; ``None`` is the
    model without one. The factors ride the ball model's flat attention, so at
    extent 2 the probes build that model (`ball_model`)."""

    hidden_dim: int = 256
    """Residual-stream width."""

    num_heads: int = 4
    """Multi-head attention heads. Must divide hidden_dim."""

    ffn_dim_mult: float = 4.0
    """FFN expansion factor: ffn_dim = round(hidden_dim * ffn_dim_mult)."""

    ffn_type: Literal["plain", "gated"] = "gated"
    """FFN architecture. ``plain`` = Linear -> activation -> Linear (vanilla
    expand-then-contract; activation slot is ``mlp_activation``).
    ``gated`` = (gate, up) -> SiLU(gate)*up -> Linear (LLaMA-style SwiGLU)."""

    mlp_activation: Literal["gelu", "relu", "silu"] = "silu"
    """Inner activation when ``ffn_type='plain'``. Under ``ffn_type='gated'``
    only ``"silu"`` is permitted (the gated FFN hardcodes SiLU)."""

    block_norm: Literal["layer_norm", "rms_norm", "none"] = "rms_norm"
    """Pre-norm inside each transformer sublayer.

    ``rms_norm`` is the LLaMA/Mistral convention and saves one bias per
    pre-norm; the choice measured neutral on PubMed HeaRT-MRR (recorded
    2026-08-02). Inside the
    residual stream activations are mean-zero by construction, so the dropped
    mean-subtraction is a non-issue."""

    head_norm: Literal["layer_norm", "rms_norm", "none"] = "rms_norm"
    """Pre-head normalization before the classification head.

    Same reasoning as ``block_norm``."""

    use_residual: bool = True
    """Wrap each sublayer (attention and FFN) in a residual connection."""

    attention_impl: Literal["mha", "separate_qkv"] = "mha"
    """Self-attention implementation.

    - ``mha`` (default): stock ``nn.MultiheadAttention`` (packed QKV, default
      SDPA/flash backend). Fastest at small batch sizes; the mainline choice
      that produced the PubMed result.
    - ``separate_qkv``: separate Q/K/V projections pinned to the efficient /
      math SDPA backends. Mathematically identical to ``mha`` but required at
      ``batch_size > 65535`` (e.g. ogbl-ppa's 65536), where packed-QKV
      flash-SDPA raises ``cudaErrorInvalidValue`` under ``torch.compile``
      regardless of seq_len. Slightly slower at small batch."""

    dropout: float = Field(0.3, ge=0.0, lt=1.0)
    """Dropout applied inside attention and FFN sublayers.

    Bounded at parse time: ``nn.Dropout`` would otherwise reject a typo like
    ``1.3`` (for ``0.13``) only in Phase 4, after the Phase-2 feature
    precompute has already run — hours on OGB-scale datasets."""

    feature_standardize: bool = True
    """Apply per-group standardization to per-token feature vectors before
    the input projection. Each block's class is its spec's required
    ``standardize`` field — identity, z-score, or signed-log1p + z-score;
    when this gate is off the per-spec classes are all inert."""

    standardize_sample_size: int = Field(50_000, gt=0)
    """Cap on the number of training-positive pairs sampled for
    standardization stats; same number of random negatives is added.

    Must be positive: at ``0`` the sample is empty, ``std`` over it is NaN,
    and the NaN propagates into every standardization buffer — poisoning
    all features without ever raising."""

    attributes: frozenset[TokenClass]
    """The dataset's own rows the tokens read, by token class: ``["v"]`` for
    the vertex attributes, ``[]`` for none.

    Attributes are what the dataset gives, a row per vertex; features are what
    the kernels compute from the structure (`FeaturesConfig`), and the two
    words are kept apart everywhere. A class named here is gathered by index
    from a buffer, lifted to ``hidden_dim`` by one `AttributeProjection` per
    class and added to the class's structural projection before the type
    embedding; the V projection is shared between ``u`` and ``v``, preserving
    swap symmetry.

    Required: the value changes what a run computes, and a default would turn
    omission into the pathway silently on or off. Refused where the dataset
    provides no such class (`attribute_classes` is the table;
    ``ExperimentConfig._check_attributes_available`` reads it), rather than
    training a model the config does not describe; a duplicated class is
    refused too. No dataset provides ``e`` today, so the table refuses it
    everywhere, and admitting it means a loader that keeps edge attributes
    and an E projection in one change. ``_build_model`` keeps a second raise
    for programmatic callers that bypass the experiment config."""

    learned_vertex_identity: bool = False
    """Give every vertex a learned identity vector, added to its V-token
    wherever the vertex appears -- an endpoint, or a ball vertex from
    extent 6.

    An ``nn.Embedding`` over the vertex count at the hidden width, the
    device every leaderboard model on a featureless graph has and the
    structural pathway does not: on ogbl-ddi, GCN and SAGE reach 0.37 and
    0.54 Hits@20 from learned identities alone. Transductive by construction,
    so it names the graph a run trained on and transfers to no other; off by
    default, and orthogonal to ``attributes``, whose rows it adds to where
    both are set. An identity does not depend on the query's edit, so
    no canonical correction applies to it."""

    attribute_propagation: AttributePropagation | None = None
    """Smooth the vertex attributes over the graph before they reach the V-tokens,
    or ``None`` for the raw rows.

    ``None`` marks the stage's absence rather than a default depth: a run that
    does not say how to propagate does not propagate, which is what every
    record written before this field existed did.
    `AttributePropagation`
    carries the operators, the width the window costs, and the train-eval
    shift the stage introduces."""

    attribute_edge_lift: AttributeEdgeLift | None = None
    """Lift the vertex attributes onto the edge tokens, or ``None`` for edge
    tokens reading none, which is what every record written before this field
    existed did. `AttributeEdgeLift` carries the terms; the stage needs ``"v"``
    in `attributes`, since it reads the endpoint tokens' attribute embeddings
    and there is otherwise nothing to lift."""

    attribute_projection: Literal["linear", "mlp"] = "linear"
    """Projection kind for the attribute pathway.

    - ``"linear"`` (default): ``LayerNorm → Linear(input_dim, hidden_dim)``.
      Matches the structural-pathway philosophy — preprocessing handles
      scale, the downstream transformer FFN provides nonlinearity.
    - ``"mlp"``: a two-stage adapter that inherits the trunk's ``ffn_type``
      and (when plain) ``mlp_activation``. Fixed 1× expansion
      (``ffn_dim = hidden_dim``) — full FFN expansion would dominate the
      parameter count on high-dim node-feature datasets."""

    attribute_pre_norm: Literal["layer_norm", "rms_norm", "none"] = "layer_norm"
    """Pre-norm applied to the raw attribute rows before the projection.

    Kept at ``layer_norm`` (not flipped to rms_norm with the trunk) because
    dataset-provided features arrive with arbitrary, non-centered statistics
    (TF-IDF on Planetoid, binary on OGB-PPA). LayerNorm's mean subtraction
    adapts to that at the input boundary; RMSNorm would leave the
    dataset-dependent mean for the projection's first Linear to absorb."""

    pair_cosine: bool = False
    """Whether the query's edge token reads the cosine between its endpoints'
    attribute rows, through a linear map of that one number, zero at
    initialization.

    The attributes enter as one similarity rather than as the rows, which
    `attributes` projects whole: on ogbl-collab a projected row lets the
    structure-free training loss fall to 0.001 and generalizes worse, while
    among the test pairs no common neighbour or path of length 3 joins, the
    cosine separates positives from the benchmark's negatives at an AUC of
    0.86. Requires a dataset with vertex attributes (`attribute_classes`) and
    the ball model. The default is what every record before the field ran
    under."""

    vertex_recency: bool = False
    """Whether each query endpoint's token reads how recent its last record
    is in the graph it reads: an embedding of the years from the endpoint's
    last record to the graph's last year, bucketed at
    `subgraph_transformer.RECENCY_GAPS`, and a bucket for no record.

    A training positive's own row is withheld where it is the endpoint's one
    row of its last year, as `pair_records` withholds it from its pair's
    count; the pair's latest row stands for it where the pair has several.
    Reads the rows' years, so it requires a dataset whose split records them
    (`edge_years_recorded`), and the ball model, as `pair_records` does.
    The default is what every record before the field ran under."""

    context_recency: bool = False
    """Whether each context token reads the recency of the ball vertex it
    stands for or reaches -- a vertex token its own, an incident edge its ball
    end's -- as `vertex_recency` reads an endpoint's, through an embedding of
    its own and with nothing withheld, since no context token stands for the
    query's own row. On ogbl-collab, counting only the paths of length 3
    whose inner vertices have a record in the graph's last two years breaks
    the ties of the pairs at distance 3 better than counting them all. Same
    requirements as `vertex_recency`."""

    pair_records: bool = False
    """Whether the query's edge token reads how many records of its own pair
    the graph it reads holds, the query's own record withheld: an embedding
    of that count, bucketed at `subgraph_transformer.PAIR_RECORD_BUCKETS`.

    A dataset's training positives are records, one per pair and year on
    ogbl-collab, whose graph keeps every one, so a pair that collaborated in
    several years is several rows. A training query's own row is withheld
    and its pair's other rows are not; a held-out query is no record of the
    graph it reads, and so counts every row of its pair there. The count is
    what the additive canonical hides: under it every query's pair is an
    edge, and whether the pair has collaborated before is otherwise read off
    nothing. Requires the ball model, whose graph state carries the records
    and swaps them with the graph a test query reads. The default is what
    every record before the field ran under."""

    pair_records_encoding: ScalarEncodingName = "binned"
    """How `pair_records` reads its count: ``binned`` at
    `subgraph_transformer.PAIR_RECORD_BUCKETS`, or ``thermometer`` over
    `subgraph_transformer.PAIR_RECORD_EDGES`, the count read past the cap.
    Only beside `pair_records`, since alone it reads nothing. The default is
    what every record before the field ran under."""

    recency_encoding: ScalarEncodingName = "binned"
    """How `vertex_recency` and `context_recency` read the years since a
    vertex's last record: ``binned`` at `subgraph_transformer.RECENCY_GAPS`,
    or ``thermometer`` over `subgraph_transformer.RECENCY_EDGES`, the gap read
    past the cap; a vertex with no record reads a learned vector of its own
    under either. Only beside one of the two, since alone it reads nothing.
    The default is what every record before the field ran under."""

    edge_history: bool = False
    r"""Whether every edge token reads its own unordered pair's history in the
    graph its query reads: the pair's row count, its rows' summed weight as
    $\log(1 + x)$, and the years from its last row to the graph's last year,
    each through a thermometer, summed into one linear map to the width that
    starts at the ``nn.Linear`` default random draw of each seed, and a learned
    vector of its own for a pair with no row, which starts at zero
    (`subgraph_transformer.EdgeHistoryEncoding`).

    Each context edge token -- incident, induced and ring -- reads its own
    edge, which always has a row; the query's edge token reads the query's
    pair, a training positive's own row withheld as `pair_records` withholds
    it, the pair's latest row standing for it, so a pair may read none.
    The query's count is read here beside `pair_records`, which stays what it
    is, so an arm reading both reads that count twice. Reads the rows' years
    and weights, so it requires a dataset whose split records them
    (`edge_years_recorded`), and an edge token, which the endpoint-pair
    readout has none of. The default is what every record before the field
    ran under."""

    canonical: Literal["plus", "minus", "none"] = "plus"
    """Which canonical graph the TEI features are evaluated on; the three
    values and what each commits to are
    `Canonical`.

    This knob changes feature *values*, not just compute strategy, so it is
    part of the feature-cache identity and two runs differing only here are not
    numerically comparable. It sits outside ``features`` because it must be
    uniform across every feature and between train and eval.

    *Performance note.* The two canonicals edit different cohorts -- under
    PLUS every held-out query and every training negative, under MINUS every
    training positive and nothing at eval -- and cost the same. The factored
    path runs one on-G propagation for the whole edge set either way, which
    is the pass, and routes the per-query correction by the sign; the
    correction measured a fraction of a percent of a pass. The ball model
    corrects its gathered rows by the same sign at the token, and the three
    corrections together are about 1% of a training step in eager mode at
    ogbl-ppa shapes (200k vertices at mean degree 60, extent 8, cap 64,
    batch 512, an RTX 4090), so neither branch has a cohort worth skipping.
    A run under each canonical builds its own feature memo."""

    feature_compute_path: Literal["fused", "factored"] = "factored"
    """Which implementation of the canonical-graph walk kernels to dispatch.

    ``"factored"`` (default) shares one base-graph propagation across every
    cell of an operator family and applies the per-query edit algebraically;
    ``"fused"`` iterates the edited operator per query. The module docstrings
    of ``features/factored.py`` and ``features/walks.py`` carry the two
    designs, and ``tokenize._SharedCaches`` decides what a pass shares.

    The paths agree to ~1e-7, differing in wall-clock rather than in
    mathematical content; factored measured ~5–10% faster at PubMed scale (recorded 2026-08-02) and is what
    makes OGB scale tractable at all. Fused would become the right default only
    for a feature whose perturbation rank exceeds the number of cells sharing
    its cache. Not every cell has a fused twin — ``check_fused_supported``
    rejects the rest at config time."""
    max_query_chunk: Annotated[int, Field(ge=1)] | None = None
    """Cap on the number of queries that go through the full feature
    pipeline at once. ``None`` (default) means single-pass: the full
    edge set is processed in one call, materializing M on the compute
    device.

    Avoid it on a large graph, whatever the memory pressure. Each
    macro-chunk is a separate call to ``_compute_token_features_single``,
    so it builds its own ``_SharedCaches`` and runs its own propagation --
    and a propagation costs ``O(K · |V_active| · nnz)`` with the queries
    riding along free. Chunking the queries therefore multiplies the run's
    dominant cost by the number of chunks while saving nothing on it: at
    ogbl-ppa's 36.4M queries a setting of ``10_000`` is 3,600 propagations
    against one, each of which took 110 minutes there. Reach for
    ``kernel_chunk_size`` instead, which bounds the same workspace without
    repeating the propagation.

    The exception is a card the per-query outputs themselves overflow:
    a bundle of 137M query edges (ogbl-ppa with HeaRT's pool in it) does
    not fit a 40 GB device at any kernel chunk, and a macro-chunk of some
    35M is the floor there, four propagations against one, paid once per
    memo key since the memo's key does not read either chunk knob.

    Relation to ``kernel_chunk_size``: the two compose hierarchically.
    Wrapper chunks queries into ``max_query_chunk``-sized macro-chunks;
    inside each macro-chunk, each kernel further chunks its propagation
    workspace into ``kernel_chunk_size``-sized batches. When
    ``max_query_chunk <= kernel_chunk_size``, the inner chunking is a
    no-op (single internal iteration)."""

    kernel_chunk_size: int = Field(10_000, ge=1)
    """Per-kernel internal chunk size for the propagation workspace
    ``(2 · B · n)`` inside kernels like ``compute_a_endpoint_powers_on_g``,
    ``compute_q_endpoint_powers_on_g``, and ``_endpoint_power_entries``.
    Bounds peak GPU memory per kernel call independently of the
    wrapper-level ``max_query_chunk``.

    Default ``10_000`` measured throughput-flat on PubMed (n ≈ 20k, recorded
    2026-07-08): smaller
    chunks add per-step Python overhead, bigger chunks hit OOM around
    40k (``2 · 40k · 20k · 4`` ≈ 6 GB workspace × multiple intermediates
    > free VRAM). At OGB-PPA scale (n ≈ 576k on 24 GB), need
    ``kernel_chunk_size ≈ 2000`` for the propagation workspace to fit;
    set this *and* ``max_query_chunk`` together for the full pipeline
    to stream cleanly."""

    feature_storage: Literal["auto", "gpu", "cpu"] = "auto"
    """Where precomputed train+eval feature tensors live for the run.

    - ``"auto"`` (default): estimate total feature bytes from token
      widths and edge-set sizes; place on GPU if it fits comfortably
      (estimated_bytes + model_headroom < 70% of free VRAM at run
      start), otherwise CPU. Logged once at run start.
    - ``"gpu"``: force features onto the training device. Fastest but
      may OOM on large eval sets (OGBL-DDI HeaRT eval is ~28 GB; OGB-PPA
      larger still). Use only when you know the VRAM headroom.
    - ``"cpu"``: force features on CPU and stream chunks to the GPU
      per forward pass. Safest; adds PCIe traffic per batch.

    Affects only where the final TokenFeatures tensors are stored
    after compute; the per-batch model forward path is unchanged
    (``.to(device)`` is a no-op when the source is already on
    device)."""

    densify_adj: Literal["auto", "dense", "sparse"] = "auto"
    """Whether to keep ``A_G`` and ``P_G`` as dense ``(n, n)`` tensors
    inside ``FeaturePrecompute``'s GPU caches.

    Dense measured 40×+ faster than sparse-CSR on small-dense graphs (DDI
    density 11.7%, PubMed n=20k, recorded 2026-07-08) because cuBLAS fires
    tensor cores while
    ``torch.sparse.mm`` runs an irregular kernel that leaves the
    memory bus mostly idle. The win shrinks then flips on large sparse
    graphs (Collab, PPA, Citation2) where dense ``(n, n)`` either
    doesn't fit or wastes memory bandwidth.

    - ``"auto"`` (default): dense iff ``n^2 * 4 < dense_threshold_bytes``.
      Cleanly admits Planetoid + DDI + PubMed; rejects Collab + PPA +
      Citation2.
    - ``"dense"``: force dense; raises if the dense (n, n) exceeds the
      threshold (sanity guard against silent OOM).
    - ``"sparse"``: force sparse-CSR.

    Only ``A_G`` and ``P_G`` densify — these feed the three hot
    propagation kernels via ``_matmul_rA``. ``P_G^k`` for k ≥ 2 stays
    sparse-CSR (it's consumed by searchsorted, not matmul)."""

    dense_threshold_bytes: int = 4_000_000_000
    """Cutoff for the ``densify_adj="auto"`` decision. Dense
    ``(n, n)`` fp32 in bytes must be below this to densify. Default
    4 GiB (n ≤ ~32k), comfortable on a 16 GB GPU. Raise to ~8 GB if
    you have 24 GB+ VRAM and want to densify graphs up to n ≈ 45k."""

    features: FeaturesConfig = Field(default_factory=default_features)
    """The declarative per-token feature/PE inventory: two ordered spec lists,
    ``features.v`` (carried by both V-tokens) and ``features.e`` (the E-token).

    Concatenation order within each token is list order, and the
    standardization buffers follow the same layout. Every spec must resolve to
    an implemented kernel cell, or config validation fails with a listing of
    what exists.

    `spec` owns the schema, the
    field semantics and the cell registry;
    `default_features` is
    what this field falls back to."""

    @property
    def ball_model(self) -> bool:
        """Whether the ball model computes this config: at every rung from
        extent 4, and at extent 2 where the config reads what only that model
        computes -- a query-frame cell or a sketched cell, which the endpoint
        pass evaluates, the probes, the pair scorer, the attribute GCN, or the
        graph state the pair's records, its endpoints' recency, its cosine and
        its history are.
        Extent 2 otherwise builds the three-token model, `VephormerTransformer`."""
        if self.extent != 2:
            return True
        reads_the_pass = any(
            self.features.query_specs(token_class) or self.features.sketch_specs(token_class)
            for token_class in ("v", "e")
        )
        graph_state = (self.pair_records, self.vertex_recency, self.pair_cosine, self.edge_history)
        return (
            reads_the_pass
            or self.probes is not None
            or self.pair_mlp is not None
            or self.attribute_gcn is not None
            or any(graph_state)
        )

    def ball_view(self) -> VephormerConfig:
        """The config a run builds its model from: this one, except at extent 2
        on the ball model, where it is the same config at extent 8 under a
        `context_cap` of 0.
        A cap of 0 keeps no ball vertex, so that view's token set is the query's
        three tokens, extent 2's, and the run builds exactly the objects the
        extent-8 config builds -- tables, plans and model -- while the record
        keeps extent 2."""
        if not (self.extent == 2 and self.ball_model):
            return self
        return VephormerConfig.model_validate(
            {**self.model_dump(), "extent": 8, "context_cap": 0, "context_token_set": "v+e"},
            context=EMPTY_BALL,
        )

    @model_validator(mode="after")
    def _check_ball_view(self) -> VephormerConfig:
        """At extent 2 on the ball model, the view the model is built from is
        itself a valid config, so what extent 8 refuses under a cap of 0 -- a
        table window its plans cannot carry, say -- is refused here rather
        than when the model is built."""
        if not (self.extent == 2 and self.ball_model):
            return self
        try:
            self.ball_view()
        except ValidationError as error:
            raise ValueError(
                "at extent 2 this config builds the ball model as extent 8 under "
                f"context_cap 0, which refuses it: {error}"
            ) from error
        return self

    @model_validator(mode="after")
    def _check_trunk(self) -> VephormerConfig:
        """Tie the stack to its legend, each block to what the token set
        carries, and the trunk to the token the head reads; or, with no trunk,
        the pair scorer to the token set whose input layer it reads."""
        if self.layer_stack is None:
            return self._check_no_trunk()
        if self.pair_mlp is not None:
            raise ValueError(
                f"model.pair_mlp scores the query with no trunk, and model.layer_stack="
                f"{self.layer_stack!r} names one; set layer_stack to null and blocks to []."
            )
        resolve_trunk(self.layer_stack, self.blocks)
        legal = legal_relations(self.extent, self.context_token_set)
        where = (
            "extent 2"
            if self.extent == 2
            else f'context_token_set="{self.context_token_set}" at extent {self.extent}'
        )
        for block in self.blocks:
            name = block.name
            check_block_name(name, block.mask)
            if block.mask != "all" and bool(block.relative_encoding):
                raise ValueError(
                    f"block {name!r} carries factors under mask {block.mask!r}; the flat masked "
                    "attention reads no factors."
                )
            named = [] if block.mask == "all" else [("mask", block.mask)]
            if block.mpnn is not None:
                named.append(("mpnn", block.mpnn))
            for group in block.walk_groups:
                for feature in group.features:
                    source = feature.source
                    assert isinstance(source, WalkSource)
                    named.append(("relative_encoding.relation", source.construction.relation))
            for role, relation in named:
                if relation not in legal:
                    raise ValueError(
                        f"block {name!r} names {role}={relation!r}, which {where} does not "
                        f"carry; it carries {sorted(legal) or 'no relation'}."
                    )
        if self.readout == "endpoint_pair":
            return self
        reached = any(
            reaches_query_token(block.mask, self.canonical)
            or (block.mpnn is not None and reaches_query_token(block.mpnn, self.canonical))
            for block in self.blocks
        )
        if not reached:
            raise ValueError(
                f"layer_stack={self.layer_stack!r} under canonical={self.canonical!r}: no "
                "block's mask or step reaches the query token, which has no neighbour in any "
                "relation on a query whose edge the canonical does not hold, so the head would "
                "read a token nothing reached. Put an A layer in the stack."
            )
        return self

    def _check_no_trunk(self) -> VephormerConfig:
        """The model without a trunk is the pair scorer over the query's own
        tokens, read off the ball model's input layer, which holds no context
        token for the scorer to read: extent 2, or the extent-8 view of it under a
        cap of 0 (`ball_view`)."""
        if self.pair_mlp is None:
            raise ValueError(
                "model.layer_stack is null, which names no trunk, and model.pair_mlp is "
                "unset, so nothing would score the query; name a trunk or a pair_mlp."
            )
        if self.blocks:
            raise ValueError(
                f"model.blocks defines {[block.name for block in self.blocks]} with no "
                "layer_stack to run them; set blocks to []."
            )
        if self.readout != "query_edge":
            raise ValueError(
                f"model.pair_mlp names its own terms, and model.readout={self.readout!r} reads "
                "the trunk; leave the readout at query_edge."
            )
        if self.extent != 2 and self.context_cap != 0:
            raise ValueError(
                f"model.pair_mlp reads the query's own tokens alone, and extent {self.extent} "
                f"under model.context_cap={self.context_cap!r} keeps a context nothing would "
                "read; set model.extent to 2."
            )
        return self

    @model_validator(mode="after")
    def _check_hadamard_head(self) -> VephormerConfig:
        """The Hadamard MLP reads its terms with no norm, so a head norm would be
        read by nothing."""
        if isinstance(self.pair_mlp, HadamardPairMLP) and self.head_norm != "none":
            raise ValueError(
                f"model.head_norm={self.head_norm!r} under the Hadamard pair MLP, which reads "
                "its terms with no norm and normalizes after each hidden layer; set "
                "model.head_norm to 'none'."
            )
        return self

    @model_validator(mode="after")
    def _check_inner_product(self) -> VephormerConfig:
        """The inner product reads the GCN's rows in place of the endpoints'
        tokens, so it needs the GCN, and an endpoint walk cell or a head norm
        would be read by nothing."""
        if not isinstance(self.pair_mlp, InnerProductPair):
            return self
        if self.attribute_gcn is None:
            raise ValueError(
                "model.pair_mlp's inner product reads the endpoints' GCN rows, and "
                "model.attribute_gcn is unset; add the GCN."
            )
        if self.features.v:
            raise ValueError(
                "model.pair_mlp's inner product reads the endpoints' GCN rows and not their "
                "tokens, so model.features.v would be read by nothing; set it to []."
            )
        if self.head_norm != "none":
            raise ValueError(
                f"model.head_norm={self.head_norm!r} under the inner product, which no norm "
                "reads; set model.head_norm to 'none'."
            )
        return self

    @model_validator(mode="after")
    def _check_structural_heads(self) -> VephormerConfig:
        """MPLP+ reads MPLP's encoder, Neo-GNN HeaRT's GCN and BUDDY its propagated attributes,
        each through the encoder rows in place of the endpoint tokens, so an endpoint class, an
        endpoint walk cell, an edge lift or a head norm would be read by nothing, and the query
        edge's token is read exactly where its walk cells are."""
        buddy_encoder = isinstance(self.attribute_gcn, AttributeSIGN)
        if buddy_encoder != isinstance(self.pair_mlp, BUDDYPair):
            raise ValueError(
                "model.attribute_gcn is BUDDY's propagated attributes exactly where "
                "model.pair_mlp is BUDDY's predictor, which reads them; name both or neither."
            )
        if isinstance(self.pair_mlp, BUDDYPair) and self.attribute_edge_lift is not None:
            raise ValueError(
                "model.attribute_edge_lift under BUDDY's predictor, which reads no attribute "
                "embedding; set it to null."
            )
        mplp_encoder = isinstance(self.attribute_gcn, AttributeMPLPGCN)
        if mplp_encoder != isinstance(self.pair_mlp, MPLPPair):
            raise ValueError(
                "model.attribute_gcn is MPLP's encoder exactly where model.pair_mlp is MPLP+'s "
                "predictor, which reads it; name both or neither."
            )
        heart_gcn = isinstance(self.attribute_gcn, AttributeGCN)
        if isinstance(self.pair_mlp, NeoGNNPair) and not heart_gcn:
            raise ValueError(
                "model.pair_mlp is Neo-GNN's scorer, which reads HeaRT's GCN; set "
                "model.attribute_gcn to an AttributeGCN."
            )
        if not isinstance(self.pair_mlp, (MPLPPair, NeoGNNPair, BUDDYPair)):
            return self
        assert self.attribute_gcn is not None
        if self.attribute_gcn.endpoint_class or self.features.v:
            raise ValueError(
                "model.pair_mlp reads the encoder rows in place of the endpoint tokens; set "
                "model.attribute_gcn.endpoint_class to false and model.features.v to []."
            )
        if self.head_norm != "none":
            raise ValueError(
                f"model.head_norm={self.head_norm!r} under a scorer no norm reads; set it to 'none'."
            )
        if isinstance(self.pair_mlp, (MPLPPair, BUDDYPair)):
            reads_edge = self.pair_mlp.query_edge == "concatenated"
            if reads_edge != bool(self.features.e):
                raise ValueError(
                    f"model.pair_mlp.query_edge={self.pair_mlp.query_edge!r} with "
                    f"{len(self.features.e)} edge walk cells; the token joins the predictor "
                    "exactly where it reads a cell."
                )
        return self

    @model_validator(mode="after")
    def _check_attribute_gcn(self) -> VephormerConfig:
        """The GCN encodes the vertex attributes in place of their projection,
        on the ball model, which holds the graph it convolves over."""
        if self.attribute_gcn is None:
            return self
        if "v" not in self.attributes:
            raise ValueError(
                "model.attribute_gcn encodes the vertex attributes, and model.attributes has "
                "no 'v'; add it or drop the GCN."
            )
        if self.attribute_propagation is not None:
            raise ValueError(
                "model.attribute_gcn beside model.attribute_propagation: the smoothing's "
                "correction is written for the projection's rows, which the GCN replaces; "
                "drop one."
            )
        if self.attribute_projection != "linear":
            raise ValueError(
                f"model.attribute_projection={self.attribute_projection!r} names a projection "
                "the GCN replaces; leave it at 'linear'."
            )
        if not self.attribute_gcn.endpoint_class and self.features.v:
            raise ValueError(
                "model.attribute_gcn.endpoint_class is false, so an endpoint token is its encoder "
                "row alone and model.features.v would be read by nothing; set it to [] or the "
                "class back."
            )
        return self

    @field_validator("attributes", mode="before")
    @classmethod
    def _check_attributes_distinct(cls, value: object) -> object:
        """A class named twice is a config error rather than a set that quietly
        collapsed."""
        if isinstance(value, (list, tuple)) and len(value) != len(set(value)):
            raise ValueError(f"model.attributes names a class twice: {list(value)!r}.")
        return value

    @field_serializer("attributes")
    def _attributes_as_list(self, value: frozenset[TokenClass]) -> list[TokenClass]:
        """A list in the classes' own order, ``v`` then ``e``, in every dump,
        so the record, the CLI's config line and a subprocess handoff carry
        the same JSON, which validates back into the set. A set has no JSON
        form, and a writer's fallback would spell it as its repr rather
        than fail."""
        return [token_class for token_class in get_args(TokenClass) if token_class in value]

    @model_validator(mode="after")
    def _check_one_canonical(self) -> VephormerConfig:
        """An attribute smoothing corrected onto ``G^+`` under a model whose
        structural features read ``G^-`` is two canonicals in one token; the
        smoothing's subtractive correction is not written, so the pairing is
        refused rather than mixed."""
        smoothing = self.attribute_propagation
        if smoothing is None or smoothing.canonical == "none":
            return self
        if smoothing.canonical != self.canonical:
            raise ValueError(
                f"model.attribute_propagation.canonical={smoothing.canonical!r} under "
                f"model.canonical={self.canonical!r}: a model reads one canonical. Set the "
                "smoothing's to 'none', or the model's to match."
            )
        return self

    @model_validator(mode="after")
    def _check_encodings_have_an_input(self) -> VephormerConfig:
        """An encoding other than the default names a reading of an input the
        model does not read, so it would compute nothing."""
        if self.pair_records_encoding != "binned" and not self.pair_records:
            raise ValueError(
                f"model.pair_records_encoding={self.pair_records_encoding!r} encodes the count "
                "model.pair_records reads, which is off; set model.pair_records or drop the "
                "encoding."
            )
        dated = self.vertex_recency or self.context_recency
        if self.recency_encoding != "binned" and not dated:
            raise ValueError(
                f"model.recency_encoding={self.recency_encoding!r} encodes the gap "
                "model.vertex_recency and model.context_recency read, which are both off; set one "
                "or drop the encoding."
            )
        return self

    @model_validator(mode="after")
    def _check_edge_lift_has_attributes(self) -> VephormerConfig:
        """The lift reads the endpoint tokens' attribute embeddings, so without
        ``"v"`` in `attributes` there is nothing to lift, and a config naming
        it would claim an edge input its model never forms."""
        if self.attribute_edge_lift is not None and "v" not in self.attributes:
            raise ValueError(
                "model.attribute_edge_lift is set while model.attributes has no 'v', so "
                "there are no vertex attributes to lift onto the edge tokens. Drop the "
                "lift, or add 'v' to model.attributes."
            )
        return self

    @model_validator(mode="after")
    def _check_context_token_set(self, info: ValidationInfo) -> VephormerConfig:
        """The context's two required fields are present exactly when there is a
        context, its signals only then, and the class ablation is a rung of the ladder.
        A cap of 0 above extent 2 is the query's three tokens, extent 2's, which
        a config spells as that extent; only `ball_view` builds it (`EMPTY_BALL`)."""
        if (
            self.extent != 2
            and self.context_cap == 0
            and not (info.context or {}).get(EMPTY_BALL_KEY, False)
        ):
            raise ValueError(
                f"model.context_cap=0 at extent {self.extent} keeps no ball vertex, which "
                "leaves the query's three tokens, extent 2's token set; set model.extent to 2 "
                "and drop model.context_cap and model.context_token_set."
            )
        wanted = self.extent >= 4
        fields = {
            "context_token_set": self.context_token_set,
            "context_cap": self.context_cap,
        }
        if self.context_signals and not wanted:
            raise ValueError(
                f"model.context_signals={self.context_signals!r} is set at extent 2, "
                "which has no context token to tell."
            )
        if self.context_recency and not wanted:
            raise ValueError(
                "model.context_recency is set at extent 2, which has no context token to read it."
            )
        for name, value in fields.items():
            if wanted and value is None:
                raise ValueError(
                    f"model.{name} is required at extent {self.extent}: it changes what "
                    "the run computes, and no value of it is the obvious one."
                )
            if not wanted and value is not None:
                raise ValueError(
                    f"model.{name}={value!r} is set at extent 2, which samples no context "
                    "for it to describe."
                )
        if self.context_token_set == "v" and self.readout == "endpoint_pair":
            if self.extent != 10:
                raise ValueError(
                    f"the vertex-only token set reaches the second ring, extent 10; got "
                    f"extent {self.extent}."
                )
        elif self.context_token_set == "v" and self.extent != 6:
            raise ValueError(
                'model.context_token_set="v" withholds the incident edges from extent 6; '
                f"at extent {self.extent} the token set is edges, so there is nothing "
                'it could mean. Use "v+e".'
            )
        ring = self.extent >= 10
        if ring and self.context_ring_cap is None:
            raise ValueError(
                f"model.context_ring_cap is required at extent {self.extent}: the second ring "
                'is cut under a cap of its own, a count or "whole".'
            )
        if not ring and self.context_ring_cap is not None:
            raise ValueError(
                f"model.context_ring_cap={self.context_ring_cap!r} is set at extent "
                f"{self.extent}, which draws no second ring for it to cut."
            )
        return self

    @field_validator("context_signals")
    @classmethod
    def _each_signal_once(cls, signals: list[ContextSignal]) -> list[ContextSignal]:
        """A member listed twice would be projected twice; the set is stored in
        the enum's order, which is the concatenation order. A list rather than
        a tuple, so the record round-trips through JSON unchanged."""
        if len(set(signals)) != len(signals):
            raise ValueError(f"model.context_signals names a member twice: {signals!r}.")
        order = list(ContextSignal)
        return sorted(signals, key=order.index)

    @model_validator(mode="after")
    def _check_probes(self) -> VephormerConfig:
        """The probes have readers and the readers probes: a block naming
        them without any has nothing to read, and probes no block and no
        cell reads are a propagation per forward that reaches nothing. A
        reader names the probes' operator; the factors ride the ball
        model's flat attention and nothing else's, on an unmasked block;
        a sketch rides the flash kernel, whose head dimension is 256; and
        the identity probe runs the pair path, which holds gathered entries
        and not the ``n``-wide rows a two-sided product needs."""
        readers = {
            f"{block.name}:{index}": factors
            for block in self.blocks
            for index, factors in enumerate(block.kernel_readers)
            if isinstance(factors, SupergraphWalkFactorsSpec)
        }
        if self.probes is None:
            if readers:
                raise ValueError(
                    f"blocks {sorted(readers)!r} read the probes, and model.probes names none."
                )
            return self
        for name, spec in readers.items():
            if spec.operator != self.probes.operator:
                raise ValueError(
                    f"block {name!r} reads a walk kernel on {spec.operator!r}; the probes "
                    f"propagate {self.probes.operator!r}, and one model holds one resource."
                )
        sketch_cells = [
            f"features.{token_class}"
            for token_class in ("v", "e")
            if self.features.sketch_specs(token_class)
        ]
        if not readers and not sketch_cells:
            raise ValueError(
                "model.probes is set while no block carries factors of kind 'supergraph_walk' and "
                "no cell is read through the probes: a resource nothing reads."
            )
        head_dim = self.hidden_dim // self.num_heads
        maximum_readers = max(
            (
                sum(
                    isinstance(reader, SupergraphWalkFactorsSpec) for reader in block.kernel_readers
                )
                for block in self.blocks
            ),
            default=0,
        )
        for mode, count in (("train", self.probes.count(True)), ("eval", self.probes.count(False))):
            if count != "exact" and head_dim + maximum_readers * count > 256:
                raise ValueError(
                    f"model.probes.{mode} draws {count} probes for each of {maximum_readers} readers beside a head of {head_dim}, past "
                    "the flash kernel's head dimension of 256; a sketch rides the kernel as factors."
                )
        two_sided = sorted(name for name, spec in readers.items() if spec.filter != "q")
        grams = [
            f"features.{token_class}"
            for token_class in ("v", "e")
            if any(isinstance(spec, GramSpec) for spec in self.features.sketch_specs(token_class))
        ]
        if self.probes.exact and (two_sided or grams):
            raise ValueError(
                "the identity probe reads a two-sided product off n-wide rows, which the pair "
                f"path does not hold: blocks {two_sided!r} carry filter 'qk' or 'q=k', or "
                f"{grams!r} carry a Gram, beside an 'exact' draw. Implemented for the identity "
                "probe: filter 'q' and the sketched walk cells."
            )
        return self

    @model_validator(mode="after")
    def _check_shared_operator_depths(self) -> VephormerConfig:
        """Both token classes must see the same operators at the same depth --
        the rule itself is `FeaturesConfig.check_shared_operator_depths`.

        Enforced here rather than on ``FeaturesConfig``, which is also the
        container the kernel tests use to hold a single cell in isolation.
        """
        self.features.check_shared_operator_depths()
        return self

    @model_validator(mode="after")
    def _check_features_compute_path(self) -> VephormerConfig:
        """Reject feature specs the ``fused`` compute path cannot run.

        The assembly dispatcher would raise on the same specs at
        feature-compute time, which at OGB scale is hours in; the rule
        itself is `check_fused_supported`.
        """
        if self.feature_compute_path != "fused":
            return self
        for token_class, specs in self.features.table_per_class():
            for i, s in enumerate(specs):
                if isinstance(s, WalkSpec):
                    check_fused_supported(
                        s, resolve_walk_cell(s, token_class), f"features.{token_class}[{i}]"
                    )
        return self

    @model_validator(mode="after")
    def _check_table_reach(self) -> VephormerConfig:
        """A table walk cell read at a context token is carried onto the
        canonical graph by the endpoint pass at every exponent, except a cell
        `link_prediction.features.spec.carried_by_pass` leaves to the closed
        forms, which is exact through ``TABLE_CLOSED_FORM_DEPTH`` and no
        further; a window past that is refused here rather than emptied at
        the token: the E inventory is read at incident edges from extent 4,
        the V inventory at ball vertices from extent 6, and the query's own
        tokens read every depth from the bundle."""
        readers: list[TokenClass] = []
        if self.extent >= 4 and self.context_token_set == "v+e":
            readers.append("e")
        if self.extent >= 6:
            readers.append("v")
        for token_class in readers:
            for i, spec in enumerate(self.features.table_specs(token_class)):
                if not isinstance(spec, WalkSpec) or carried_by_pass(spec):
                    continue
                if spec.exponents.k_max > TABLE_CLOSED_FORM_DEPTH:
                    raise ValueError(
                        f"features.{token_class}[{i}] reads exponent {spec.exponents.k_max} at a "
                        f"context token with post={spec.post!r}, whose stored magnitude the "
                        f"endpoint pass cannot carry onto the canonical, and its closed forms "
                        f"stop at {TABLE_CLOSED_FORM_DEPTH}: cut the window to stop at "
                        f"{TABLE_CLOSED_FORM_DEPTH + 1}."
                    )
        return self

    @model_validator(mode="after")
    def _check_sketch_cells(self) -> VephormerConfig:
        """A cell read through the probes reads the stack the model holds:
        it needs ``model.probes``, its operator is the probes', and its
        depth is within the stack's -- a walk cell's deepest exponent, the
        Gram's ``depth`` exactly, since its layout is the stack's."""
        for token_class in ("v", "e"):
            for i, spec in enumerate(self.features.sketch_specs(token_class)):
                where = f"features.{token_class}[{i}]"
                if self.probes is None:
                    raise ValueError(
                        f"{where} is read through the probes and model.probes names none."
                    )
                match spec:
                    case WalkSpec():
                        if spec.operator != self.probes.operator:
                            raise ValueError(
                                f"{where} is sketched on {spec.operator!r}; the probes propagate "
                                f"{self.probes.operator!r}, and one model holds one resource."
                            )
                        if spec.exponents.k_max > self.probes.depth:
                            raise ValueError(
                                f"{where} reads depth {spec.exponents.k_max}; the probe stack "
                                f"stops at probes.depth={self.probes.depth}."
                            )
                    case GramSpec():
                        if spec.depth != self.probes.depth:
                            raise ValueError(
                                f"{where} names depth {spec.depth}; the Gram's layout is the "
                                f"stack's, probes.depth={self.probes.depth}."
                            )
                    case unreachable:
                        assert_never(unreachable)
        return self

    @model_validator(mode="after")
    def _check_vertex_only(self) -> VephormerConfig:
        """The endpoint-pair head, the vertex-only token set and its budget
        come together, and nothing reads an edge token that is not there."""
        pair = self.readout == "endpoint_pair"
        vertex_only = self.context_token_set == "v" and self.extent == 10
        if pair != vertex_only or pair != (self.token_budget is not None):
            raise ValueError(
                "model.readout='endpoint_pair', the vertex-only token set (context_token_set 'v' "
                "at extent 10) and model.token_budget come together; got "
                f"readout={self.readout!r}, context_token_set={self.context_token_set!r} at "
                f"extent {self.extent}, token_budget={self.token_budget!r}."
            )
        if not pair:
            return self
        if self.context_cap != "whole" or self.context_ring_cap != "whole":
            raise ValueError(
                "under model.token_budget the budget cuts the ball and the ring, so both caps "
                f"are 'whole'; got context_cap={self.context_cap!r}, "
                f"context_ring_cap={self.context_ring_cap!r}."
            )
        reads_an_edge = {
            "attribute_edge_lift": self.attribute_edge_lift is not None,
            "pair_cosine": self.pair_cosine,
            "edge_history": self.edge_history,
            "context_signals": bool(self.context_signals),
            "probes": self.probes is not None,
        }
        named = sorted(name for name, reads in reads_an_edge.items() if reads)
        if named:
            raise ValueError(
                f"model.{', model.'.join(named)} read the query edge's token or an edge's, "
                "which the vertex-only token set does not have."
            )
        return self

    @model_validator(mode="after")
    def _check_feature_graph(self) -> VephormerConfig:
        """Every cell a ``subgraph`` run reads is one it evaluates locally."""
        if self.feature_graph == "graph":
            return self
        if self.extent < 4 or self.probes is not None:
            raise ValueError(
                "model.feature_graph='subgraph' evaluates the ball model's cells on its "
                f"subgraph, from extent 4 and without probes; got extent {self.extent}, "
                f"probes={self.probes!r}."
            )
        for token_class in ("v", "e"):
            for spec in getattr(self.features, token_class):
                subgraph_reading(spec, token_class)
        return self

    @model_validator(mode="after")
    def _check_head_dim(self) -> VephormerConfig:
        """Require ``head_dim = hidden_dim // num_heads == 64``.

        Why locked at 64: empirically, head_dim sets the per-head
        attention scale and ranks softmax sharpness; 64 is the LLM-era
        default that works across our PubMed / OGB-class sweeps without
        per-dataset retuning. Allowing arbitrary head_dim invites silent
        regressions (e.g. a forgotten ``hidden_dim=256, num_heads=8``
        config yielding head_dim=32 that trains but underperforms by
        a small-but-real margin). Lock it; if we ever need a different
        head_dim, change the constant deliberately.
        """
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by num_heads={self.num_heads}."
            )
        head_dim = self.hidden_dim // self.num_heads
        if head_dim != 64:
            raise ValueError(
                f"head_dim = hidden_dim // num_heads must equal 64, got "
                f"{head_dim} (hidden_dim={self.hidden_dim}, "
                f"num_heads={self.num_heads}). Adjust one so the quotient "
                f"is 64, e.g. (hidden_dim=256, num_heads=4) or "
                f"(hidden_dim=512, num_heads=8)."
            )
        return self

    @model_validator(mode="after")
    def _check_mlp_activation_consistency(self) -> VephormerConfig:
        """Reject ``ffn_type='gated'`` paired with a non-SiLU
        ``mlp_activation``.

        The gated FFN (SwiGLU) hardcodes SiLU on its gate path
        (``F.silu(w_gate(x)) * w_up(x)`` in ``transformer.py``), so the
        ``mlp_activation`` field is silently ignored under
        ``ffn_type='gated'``. Allowing a user-set
        ``mlp_activation='relu'`` to coexist with gating invites a
        class of "ran the wrong ablation" bugs where the config implies
        one model and the code builds another.

        Permitted pairing is ``mlp_activation='silu'`` — the activation
        the gated FFN actually applies internally — so the field's
        value matches what runs even though it doesn't go through the
        configurable code path. Any other value signals intent and is
        rejected.
        """
        if self.ffn_type == "gated" and self.mlp_activation != "silu":
            raise ValueError(
                f"mlp_activation={self.mlp_activation!r} is ignored under "
                f"ffn_type='gated' (the gated FFN hardcodes SiLU on its "
                f"gate path). Either set ffn_type='plain' to actually use "
                f"mlp_activation={self.mlp_activation!r}, or set "
                f"mlp_activation='silu' to match what the gated FFN runs "
                f"internally."
            )
        return self


@final
class CheckpointConfig(StrictModel):
    """Per-run checkpointing of model weights.

    Layout under each run dir::

        <run_dir>/checkpoints/best_{setting}.pt   # one per active setting
        <run_dir>/checkpoints/epoch_{e:04d}.pt    # rolling window
    """

    enabled: bool = True
    save_best: bool = True
    """Save ``best_{setting}.pt`` whenever a setting hits a new validation
    peak on its primary metric (resolved via ``ExperimentConfig.metric_for``).
    With ``eval_settings=["heart", "benchmark"]`` (the default), this writes
    two best files per run."""
    keep_recent: int = 2
    """Rolling window of most-recent checkpoints (one per eval step). Set to
    0 to disable recent-checkpoint saves entirely (best-only). The trim
    deletes everything but the last ``keep_recent`` ``epoch_*.pt`` files."""
    save_optimizer: bool = False
    """Include optimizer state in each checkpoint, for post-hoc inspection of
    the Adam moments. Roughly doubles file size (two moments per parameter),
    which is non-trivial on the big OGBL configs, hence off by default.

    Not sufficient for resuming training, and enabling it does not make it
    so: the payload carries model states, this optimizer state and the
    metadata dict, not the per-step ``LambdaLR`` state or the RNG states.
    ``resumable`` writes the file that does carry those.

    Note also that ``vertex_attributes`` is a non-persistent buffer — it belongs
    to the dataset, not the model — so restoring a node-feature model needs
    the dataset alongside the checkpoint. See the round-trip test in
    ``tests/test_train_driver.py``."""
    resumable: bool = True
    """Write ``resume.pt`` beside the epoch files at every eval tick: the model,
    the optimizer's moments, the scheduler's step, the main process's RNG
    states, the early-stop counters and the seed's scores so far, which is what
    ``train-link --resume <run_dir>`` continues from after a walltime or a
    preemption. One file, overwritten atomically, so a kill mid-write leaves
    the previous tick's. The optimizer's moments double the write against a
    weights-only file, which is the cost of a run that can go on."""
    async_save: bool = True
    """Run the actual ``torch.save`` on a single background thread so the
    training loop doesn't block on disk I/O. The CPU snapshot of model
    weights is still captured synchronously (required for correctness —
    training can mutate the live model in parallel), but serialization +
    write are off-loop. Disable to debug saver errors more directly, or
    if your setup forbids extra threads."""


@final
class GraphDropout(StrictModel):
    """Train under the depletion an evaluation split imposes.

    Each epoch draws a subset of the vertices, hides a fraction of the
    training edges that lie within it, computes the epoch's training
    features -- the positives' and the fresh negatives' -- on the thinned
    graph, and from extent 4 draws the ball and reads the tables on it
    too; evaluation stays on the full training graph. Structured
    rather than uniform on purpose: a held-out split hides the edges of some
    vertices and not others (on ogbl-ddi the test drugs have a quarter of
    their edges in the test set, among themselves; the rest of the graph is
    intact), and a model that has only ever seen complete neighbourhoods
    learns count thresholds those pairs cannot meet. Thinning every edge
    alike instead moves every count by one factor, the model retunes to that
    scale within an epoch, and the full graph at evaluation then reads as
    out of scale -- measured as a collapse of validation to nothing on the
    epochs thinned hardest. Within one epoch here the depleted pairs and the
    intact ones share a batch, so the model has to read both.

    A positive whose own edge is hidden stays a positive: the additive
    canonical re-adds the query edge, so what it loses is its neighbours'
    edges, which is the point. The features are a pass over the graph per
    epoch, seconds on ogbl-ddi and minutes on ogbl-collab; on ogbl-ppa it
    is the bundle's pass again every epoch, and this stage is not for it.

    Measured on ogbl-ddi (2026-09-06, the A-plus-heuristics inventory, with
    and without learned identities): the structured form at 40% of the
    vertices and half their edges, about 8% of the graph, sends validation
    from 0.12 at epoch one to zero by epoch six, where the same recipe on
    the full graph climbs to 0.5; the uniform form collapses on exactly the
    epochs thinned hardest. The stage is kept as the mechanism the split
    statistic asks for, and it is not a working remedy as it stands: what
    makes a model trained on thinned features unable to read full ones is
    the open question, and it is recorded as open.
    """

    vertex_fraction: float = Field(..., gt=0, le=1)
    """The share of vertices drawn into the depleted subset each epoch; ``1``
    depletes the whole graph uniformly, which the class docstring says
    fails."""

    edge_fraction: float = Field(..., gt=0, lt=1)
    """The fraction of training edges within the subset hidden that epoch."""


PAIRWISE_LOSSES: Final = frozenset({TrainLossName.AUC_SQUARE, TrainLossName.PAIRWISE_LOGISTIC})
"""The losses that compare a batch's positives with its negatives pair by pair."""


@final
class TrainConfig(StrictModel):
    """The training loop of a link-prediction run: the optimizer, the batch,
    the eval cadence, early stopping, the seed, a run training one, and how
    the training negatives are drawn."""

    @model_validator(mode="after")
    def _pair_group_fits_the_loss(self) -> TrainConfig:
        """A pairwise loss names its group, and no other loss has one."""
        group = self.pair_group_rows
        if self.loss in PAIRWISE_LOSSES and group is None:
            raise ValueError(f"train.loss={self.loss.value!r} requires train.pair_group_rows.")
        if self.loss not in PAIRWISE_LOSSES and group is not None:
            raise ValueError(
                f"train.pair_group_rows={group} is read by a pairwise loss alone, "
                f"and train.loss is {self.loss.value!r}."
            )
        if group is not None and self.batch_size % group != 0:
            raise ValueError(
                f"train.pair_group_rows={group} does not divide train.batch_size={self.batch_size}."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _one_seed_a_run(cls, value: object) -> object:
        if isinstance(value, dict) and "num_runs" in value:
            raise ValueError(
                "train.num_runs is retired: a run trains one seed, so launch one run a seed, "
                "each with its train.seed."
            )
        return value

    lr: float = Field(0.001, gt=0)
    """Peak learning rate. Must be positive — a negative value is accepted
    by AdamW's constructor only to fail later, in Phase 5, after the
    feature precompute."""
    weight_decay: float = Field(0.01, ge=0)
    """Default ``0.01`` — the canonical AdamW WD for transformer training
    (BERT, GPT, ViT) and the empirical sweet spot on PubMed in the
    predecessor's sweep (HeaRT-MRR $8.17 \\pm 0.21$, mean-best). Older
    configs that relied on the prior ``0.0`` default carry an explicit
    ``weight_decay: 0.0`` line so their tested behavior is preserved.
    Must be >= 0 — AdamW's constructor accepts a negative value only to
    fail in Phase 5, after the feature precompute."""
    batch_size: int = Field(1024, ge=1)
    """Rows of one micro-batch over every process. Under ``train-link --gpus N``
    each process takes an N-th of them, so N changes how a run executes and
    not what it computes; ``system_info.world_size`` in the record says which
    N. Must be >= 1 — 0 is accepted by the loader only to ZeroDivisionError in
    the LR scheduler's steps-per-epoch arithmetic at seed start."""
    pair_group_rows: int | None = Field(None, ge=1)
    """Rows of one group a pairwise loss compares positives with negatives
    within, the micro-batch's loss being the mean over its groups. Required
    under a member of `PAIRWISE_LOSSES` and ``None`` under any other. It must
    divide ``batch_size``, and a process's share, since a group is scored on
    one process."""
    grad_accumulation: int = Field(1, ge=1)
    """Micro-batches of ``batch_size`` rows whose gradients are averaged into
    one optimizer step, so a step is ``batch_size × grad_accumulation`` rows at
    the config's learning rate and ``1`` is the step itself. Buys a step the device cannot
    hold at once -- the same gradient as the larger batch, since the loss
    is averaged over the step's micro-batches -- at the cost of the trunk run
    that many times a step; the gradient reduction across processes waits for
    the step's last micro-batch."""
    eval_batch_size: int = Field(4096, ge=1)
    evals_per_epoch: int = Field(1, ge=1)
    """Eval ticks, and with them resume points, per epoch: ``1`` is a tick at
    the epoch's end, and at ``k`` a tick falls after every ``k``-th of the
    pass, each row still visited once per epoch. An epoch stays what it is
    everywhere, one pass over the training rows: ``epochs`` counts passes,
    the log and the history give a tick's position as a fraction of them
    (``2.125``), and ``early_stop_evals`` counts ticks as it always does. For
    a graph whose pass is longer than a job's walltime or than the interval a
    checkpoint should be selected at. The sibling of ``epochs_per_eval``,
    which spaces ticks the other way; at most one of the two leaves ``1``.
    Requires ``train_neg_resample: per_seed``, the one mode whose rows stand
    still for a pass, and takes its stop in ticks (``early_stop_evals``)."""
    epochs: int = Field(9999, ge=1)
    stop_epoch: Annotated[int, Field(ge=1)] | Literal["never"] = "never"
    """The last epoch a seed trains, apart from ``epochs``, which stays the
    learning-rate schedule's horizon: a seed that reaches it closes as
    finished at its best checkpoint, as an early stop does, having followed
    the schedule the uncapped seed follows to that epoch. ``"never"`` trains
    to ``epochs``. A cap past ``epochs`` would bind nothing and is refused."""
    epochs_per_eval: int = Field(5, ge=1)
    """Number of training epochs between consecutive eval ticks. The
    base eval cadence; ``eval_multiplier`` scales it per setting.

    Must be >= 1 for the same reason ``eval_multiplier`` values are: it is
    the other factor of ``run_eval_tick``'s modulo, so 0 would
    ZeroDivisionError and a negative value would silently take Python's
    negative-modulo branch."""
    train_autocast_bf16: bool = False
    """Wrap the training forward + loss in ``torch.amp.autocast(bfloat16)``.
    Backward runs in fp32 (autocast scope ends before ``.backward()``);
    optimizer state and master weights stay fp32. No ``GradScaler`` needed
    for bf16 (range matches fp32). Sparse ops stay fp32 by autocast
    policy. Mainly speeds up the SDPA/attention/Linear-heavy transformer
    forward."""
    eval_autocast_bf16: bool = False
    """Wrap the eval encoder forward + edge scoring in
    ``torch.amp.autocast(bfloat16)``. Eval logits are cast back to fp32
    before metric computation. Always
    safe to enable on Tensor-Core GPUs; the gain is bounded by Amdahl on
    the linear/attention fraction of eval."""
    eval_multiplier: dict[EvalSettingName, int] = Field(default_factory=dict)
    """Per-setting frequency multiplier on top of ``epochs_per_eval``. A
    setting ``s`` is evaluated when
    ``epoch % (epochs_per_eval * eval_multiplier.get(s, 1)) == 0``.

    Use to skip expensive settings (typically ``heart``) on the fast tick. E.g.
    ``epochs_per_eval=1, eval_multiplier={"heart": 5}`` runs ``benchmark`` every
    epoch and heart every 5 epochs. Defaults to 1 for every setting
    (unchanged behavior). Values must be >= 1 (validated): 0 would
    ZeroDivisionError inside ``run_eval_tick``'s modulo."""

    @model_validator(mode="after")
    def _check_eval_multiplier_values(self) -> TrainConfig:
        bad = {s: m for s, m in self.eval_multiplier.items() if m < 1}
        if bad:
            raise ValueError(
                f"train.eval_multiplier values must be >= 1; got {bad}. "
                "Use a larger multiplier to evaluate less often, or drop the "
                "setting from eval_settings to not evaluate it at all."
            )
        return self

    early_stop_evals: EarlyStopKnob = 10
    """Early-stop threshold in **eval-tick units** (consecutive
    non-improving evaluations of a setting).

    Both ``early_stop_evals`` and ``early_stop_epochs`` are independent
    constraints on stagnation; the per-setting threshold used at
    runtime is ``min`` of whatever each knob contributes (see
    `resolve_early_stop`). Each knob can be:

    - **Scalar** (default): broadcasts uniformly across active
      ``eval_settings``. ``early_stop_evals: 10`` with
      ``eval_settings: [heart, benchmark]`` gates both at 10 stagnant
      evals.
    - **Dict**: per-setting thresholds. ``early_stop_evals: {heart: 20,
      benchmark: 5}`` gates each separately. Settings missing from the
      dict contribute no constraint from this knob (but still gate via
      ``early_stop_epochs`` if it has them; otherwise exempt). Dict
      keys must be a subset of ``eval_settings``; cross-checked by an
      ``ExperimentConfig`` validator.

    Disabling:

    - ``"disabled"`` (scalar): this knob contributes no constraint.
    - ``{}`` (empty dict): same — no per-setting constraints.
    - Omitting a setting from the dict exempts it from this knob alone.

    With both knobs at ``"disabled"`` / ``{}``, early stopping is
    globally off and the run consumes ``train.epochs``. With one
    disabled, the other is the sole constraint.

    Effective wall-clock budget for any one gating setting ``s`` is
    ``(threshold + 1) * epochs_per_eval * eval_multiplier[s]``.
    """

    early_stop_epochs: EarlyStopKnob = "disabled"
    """Early-stop threshold in **wall-clock epochs of stagnation**.

    Same scalar-or-dict shape and disabling forms (``"disabled"`` /
    ``{}``) as ``early_stop_evals``; the unit is epochs of training
    rather than eval ticks. Internally each setting's epoch threshold
    is translated to its own eval-tick threshold via
    ``ceil(epochs / (epochs_per_eval * eval_multiplier[s]))``, so
    multiplier-aware comparisons work without manual arithmetic.

    Both knobs are constraints; the smaller per-setting threshold
    wins (see ``early_stop_evals``). Default ``"disabled"`` means
    epochs contribute no constraint, leaving the stop condition on
    evals alone.
    """

    seed: int = Field(0, ge=0, lt=2**32)
    """The run's seed, within ``numpy``'s ``[0, 2**32)`` seed domain, which
    ``np.random.seed`` refuses past only once the seed opens, after the
    phases before it have run."""
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    loss: TrainLossName = TrainLossName.BCE
    """The objective a step minimizes (`TrainLossName`). The default is what every
    record written before the field existed trained under, so such a record
    reproduces unchanged.

    A ranking metric scores a positive against negatives, which the pairwise
    members train directly and binary cross-entropy only through each row's
    calibration: on ogbl-collab PLNLP's ablation reads 0.6497 Hits@50 under
    cross-entropy and 0.6872 under its AUC loss, on one architecture."""
    weight_ema: Annotated[float, Field(gt=0, lt=1)] | None = None
    """The decay per optimizer step of an exponential moving average of the
    parameters that every eval tick scores and every checkpoint it selects
    holds, or ``None`` to score the live parameters. The average spans about
    ``1 / (1 - decay)`` steps. Where the validation metric swings from one
    epoch to the next -- ogbl-collab's benchmark Hits@50 moves by 0.05 between
    neighbouring epochs of a constant learning rate -- a tick of the live
    parameters selects a fluctuation. The default is what every record before
    the field ran under."""
    grad_clip: Annotated[float, Field(gt=0)] | None = 1.0
    """Max gradient norm for ``clip_grad_norm_``; ``None`` disables
    clipping. Must be positive when set — at 0.0 every gradient is scaled
    to zero norm, so training silently learns nothing while producing a
    plausible-looking run record."""
    graph_dropout: GraphDropout | None = None
    """Train on a thinned training graph each epoch, or ``None`` to train on
    the full one; `GraphDropout` says what the stage does and where
    it is affordable. Requires ``train_neg_resample: per_epoch``, since the
    epoch's features are recomputed either way."""

    train_neg_resample: TrainNegResampleName = "per_seed"
    """When to draw fresh training negatives.

    - "per_seed" (default): sample once at seed start, cache features for
      the whole training run. Maximally cache-friendly; matches the
      predecessor's behavior.
    - "per_epoch": sample fresh negatives at the start of each epoch and
      recompute their features. Better regularization via gradient noise
      from epoch-to-epoch negative diversity. Per-epoch overhead is
      bounded by the factored kernel's per-query cost (O(K²),
      independent of |V|): ~0.5 s/epoch on PubMed, ~2 s/epoch on DDI.
      **At OGB scale this is impractical** — the per-epoch propagation
      cost is ``K · |V_active| · nnz(A_G)`` and ``|V_active|`` saturates
      at ``n`` for random samples on connected graphs, so each epoch
      pays the full bundle propagation (~16 min on PPA × 256 epochs).
      Use "per_epoch_pool" instead at OGB scale.
    - "per_epoch_pool": precompute features for a fixed pool of
      ``train_neg_pool_factor × n_train_pos`` candidate negatives at run
      start (folded into the bundled feature compute), then sample a
      fresh ``n_train_pos``-sized subset from the pool via index gather
      each epoch. Optional periodic refresh
      (``train_neg_pool_refresh_every``) restores freshness when the
      pool is reused enough times to plateau. Trades pool finiteness for
      OGB-scale tractability — per-epoch overhead drops from minutes of
      propagation to milliseconds of indexed gather.

    Positive features are always cached once per seed regardless of this
    setting (positives are in E_G, so under either canonical the
    Δ-correction at u, v vanishes for them — under PLUS δ = 0 for edge
    queries; under MINUS the candidate is removed but the training-
    positive set is fixed across epochs).

    """
    train_neg_walk_fraction: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    """The fraction of every draw of training negatives taken as the far ends
    of three-step walks that share no neighbour with their start, the rest
    uniform: pairs at distance exactly 3, which uniform pairs almost never are
    -- 0.0033 of ogbl-collab's benchmark negatives -- and among which a
    ranking metric whose negatives are uniform is decided once the pairs with
    a common neighbour are ranked above them. ``0`` draws uniformly alone,
    what every record before the field ran under; below 1, since a draw of
    walks alone teaches nothing about the pairs no walk reaches. The
    standardization sample stays uniform."""
    negatives_per_positive: int = Field(1, ge=1)
    """How many training negatives an epoch draws for every training positive,
    $k$: the epoch's rows are the positives beside $k$ times as many
    negatives, shuffled together, so a batch of ``batch_size`` rows holds
    about ``batch_size / (1 + k)`` positives.
    Under ``bce`` each negative's term weighs $1/k$, so a batch's loss is the
    positives' mean beside the negatives' in expectation, the loss
    Refined-GAE draws three negatives a positive under; ``1`` is the one
    negative a positive every record before the field trained against, its
    loss unweighted. A pool (``per_epoch_pool``) holds at least ``k``
    negatives a positive."""
    train_neg_pool_factor: int = 8
    """Size of the candidate-neg pool as a multiple of ``n_train_pos``.
    Used only when ``train_neg_resample == 'per_epoch_pool'``; ignored
    otherwise.

    Default 8 is a balance between pool size (8 × ``n_train_pos`` covers
    a meaningful spread of unique negatives without needing disk-backed
    storage at OGB scale) and per-pool-element reuse across the run.
    On PPA (``n_train_pos ≈ 30M``) that's a 240M-edge pool ≈ 40 GB
    feature storage and ~66 GB peak M-tensor footprint during the
    bundled feature compute — fits a 96 GB Blackwell with headroom.

    Larger factors give more unique negatives (closer to true
    ``per_epoch`` coverage) but cost linearly more memory and bundle
    compute peak. Smaller factors are statistically closer to
    ``per_seed`` (less freshness per epoch) but cheaper.
    """
    train_neg_pool_refresh_every: Annotated[int, Field(ge=1)] | Literal["never"] = 64
    """Periodic pool regeneration in epochs. Used only when
    ``train_neg_resample == 'per_epoch_pool'``; ignored otherwise.

    - ``"never"``: build the pool once at run start and reuse it
      across all epochs. Each pool element gets sampled
      ``n_epochs / train_neg_pool_factor`` times on average. Cheapest.
    - Positive integer ``r``: every ``r`` epochs (per-seed), resample
      the pool and recompute its features via one ``_feat`` propagation
      pass (~16 min at PPA scale per refresh). Across the run this
      gives ``(n_epochs / r) × train_neg_pool_factor × n_train_pos``
      total unique negatives seen — matches ``per_epoch`` exactly when
      ``r == train_neg_pool_factor``. The ``ge=1`` bound rejects ``0``,
      which would mean "refresh every epoch" — that is ``per_epoch``.

    Default 64 with ``train_neg_pool_factor=8`` and ``epochs=256`` gives
    4 refreshes over the run (~1 h refresh overhead on PPA), each pool
    element seen ~8 times, total unique-neg coverage = ``32 ×
    n_train_pos`` — a defensible middle ground between "no refresh"
    (8× per_seed) and "refresh every factor" (full per_epoch
    equivalence at ``2 h`` overhead).

    The rational relation is ``refresh_every == k × pool_factor`` where
    ``k`` is "average reuse of each pool element between refreshes"
    (``k=1`` = per_epoch-equivalent, ``k=8`` = default cheap regime,
    ``k=∞``, expressed as ``"never"`` here, = no refresh).
    """
    optimizer: Literal["adam", "adamw"] = "adamw"
    """Optimizer family. Default ``adamw`` — decoupled weight decay
    (Loshchilov & Hutter 2019) is the modern transformer-training
    standard, and the predecessor's PubMed sweep confirmed it as the best
    optimizer there when paired with WD ≈ 0.01. Older configs
    validated under plain ``adam`` carry an explicit ``optimizer: adam``
    line so their tested behavior is preserved."""
    lr_schedule: LRScheduleName = "none"
    """Learning-rate schedule.

    - "none": constant LR (default).
    - "warmup_cosine" / "warmup_linear" / "warmup_constant": **per-step**
      modern transformer recipes. Linear warmup over
      ``warmup_steps`` from 0 to base LR, then:
        * cosine decay to ``base_lr * lr_floor_ratio``
        * linear decay to ``base_lr * lr_floor_ratio``
        * constant at base LR (no decay; warmup only)
      Total horizon is the planned step count (``epochs ×
      ceil((1 + negatives_per_positive)·n_train_pos / batch_size)``); early stopping just means
      training doesn't traverse the full schedule.
    """

    warmup_steps: int = Field(500, ge=0)
    """Linear warmup length for the ``warmup_*`` schedule family. Counted in
    optimizer steps (one per training batch), not epochs — per-step is the
    modern convention. Auto-clamped at construction time to
    ``total_steps // 10`` so the knob is right by default even on short
    runs and smoke configs (warmup never eats more than 10% of training).
    Ignored when ``lr_schedule`` is ``"none"``."""

    lr_floor_ratio: float = Field(0.01, ge=0.0, le=1.0)
    """Decay floor for the ``warmup_cosine`` and ``warmup_linear`` schedules,
    as a multiplier of the base LR. Default 1% (LLaMA-style) — not zero,
    because BCE plateaus at the end of training and we want some learning
    still happening in the last few percent. Ignored otherwise.
    Bounded to ``[0, 1]``: a negative floor makes the decay tail a negative
    learning rate — AdamW then steps *up* the loss surface, and the
    degradation reads as ordinary end-of-training noise — and a floor above
    1 turns the "decay" into a ramp past the base LR."""

    @model_validator(mode="after")
    def _check_train_neg_pool_config(self) -> TrainConfig:
        """Sanity-check the pool knobs. They have sensible defaults that
        apply only under ``train_neg_resample == 'per_epoch_pool'``; in
        the other two modes the fields are ignored. We don't enforce
        them being unset in the non-pool modes, so a user can toggle
        ``train_neg_resample`` without touching the other two fields.

        ``train_neg_pool_factor`` must be a positive integer (pool size
        = factor × n_train_pos; a factor ≤ 0 makes no sense).
        ``train_neg_pool_refresh_every`` is bounded at its own schema.
        """
        if self.train_neg_pool_factor <= 0:
            raise ValueError(
                f"train_neg_pool_factor must be a positive integer, got "
                f"{self.train_neg_pool_factor}."
            )
        if (
            self.train_neg_resample == "per_epoch_pool"
            and self.train_neg_pool_factor < self.negatives_per_positive
        ):
            raise ValueError(
                f"train.train_neg_pool_factor={self.train_neg_pool_factor} holds fewer negatives "
                f"a positive than an epoch draws, train.negatives_per_positive="
                f"{self.negatives_per_positive}; raise the factor."
            )
        return self

    @model_validator(mode="after")
    def _check_stop_within_the_schedule(self) -> TrainConfig:
        if self.stop_epoch != "never" and self.stop_epoch > self.epochs:
            raise ValueError(
                f"train.stop_epoch={self.stop_epoch} is past train.epochs={self.epochs}, "
                'where the run ends anyway; drop the cap or write "never".'
            )
        return self

    def last_epoch(self) -> int:
        """The epoch a seed trains to: the cap where ``stop_epoch`` names one, else ``epochs``."""
        match self.stop_epoch:
            case "never":
                return self.epochs
            case int() as cap:
                return cap
            case unreachable:
                assert_never(unreachable)


TestGraphName = Literal["train", "train+valid"]
"""The graph the test queries read their structure from.

``train`` is the training graph, what validation always reads. ``train+valid`` adds
the validation edges to it for the test queries alone.
"""

_COLLAB_TRAIN_YEARS: Final = (1963, 2017)
"""The years ogbl-collab's training edges span, read from the split (2026-09-09);
validation is all 2018 and test all 2019. An ``edge_filter`` keeps something and
drops something only strictly inside the lower end and at or below the upper."""

_EDGE_FILTER = re.compile(r"^\s*year\s*>=\s*(\d{4})\s*$")
"""The one predicate ``edge_filter`` admits, whitespace free, which the validator
writes back as ``year>=YYYY``."""


@final
@dataclass(frozen=True, slots=True)
class EdgeYearMin:
    """A parsed ``edge_filter``: keep the edges dated at or after ``year``."""

    year: int

    @property
    def spelling(self) -> str:
        """The canonical form, what the record carries."""
        return f"year>={self.year}"


def parse_edge_filter(text: str) -> EdgeYearMin:
    """Parse an ``edge_filter`` against its one grammar, ``year>=YYYY``.

    Every reference spells the collab filter with ``>=`` and no other
    predicate, so that is the whole language: another comparator, another
    column or an unbounded year is refused rather than admitted as a second
    spelling of the same graph, or a different graph under a lookalike record.

    Raises:
        ValueError: the text is not ``year>=YYYY`` up to whitespace, or the
            year is outside ``(1963, 2017]``, where ``year>=1963`` drops no
            edge and is ``null`` spelled wrong and a year past 2017 keeps
            none.
    """
    found = _EDGE_FILTER.match(text)
    if found is None:
        raise ValueError(
            f"edge_filter {text!r} is not of the one admitted form 'year>=YYYY' "
            "(whitespace allowed around '>='; no other comparator or column)."
        )
    year = int(found.group(1))
    first, last = _COLLAB_TRAIN_YEARS
    if not first < year <= last:
        raise ValueError(
            f"edge_filter year {year} is outside ({first}, {last}]: ogbl-collab's training "
            f"edges span [{first}, {last}], so 'year>={first}' drops nothing and is null "
            f"spelled wrong, and a year past {last} keeps nothing."
        )
    return EdgeYearMin(year)


def attribute_classes(dataset_name: DatasetName) -> frozenset[TokenClass]:
    """The token classes whose attributes the dataset provides: a row per
    vertex on the Planetoid and the attributed OGB graphs, none on ogbl-ddi
    and the MPLP graphs. No dataset provides a row per edge; ogbl-collab's
    edge weight and year are what `DataConfig.edge_filter` and the records'
    readers (`VephormerConfig.edge_history` among them) read, not an
    attribute a token carries.

    Spelled per member, so a dataset added to `DatasetName` fails the static
    check here instead of inheriting a class it may not have.
    """
    match dataset_name:
        case (
            "cora"
            | "citeseer"
            | "pubmed"
            | "ogbl-collab"
            | "ogbl-ppa"
            | "ogbl-citation2"
            | "chameleon"
            | "squirrel"
            | "chameleon-filtered"
            | "squirrel-filtered"
        ):
            return frozenset({"v"})
        case (
            "ogbl-ddi" | "usair" | "ns" | "pb" | "yeast" | "celegans" | "power" | "router" | "ecoli"
        ):
            return frozenset()
        case unreachable:
            assert_never(unreachable)


def edge_years_recorded(dataset_name: DatasetName) -> bool:
    """Whether the split carries a year per training edge, which ``edge_filter``
    reads, and a weight beside it, which `VephormerConfig.edge_history` reads.

    Spelled per member rather than as a membership test, so a dataset added
    to `DatasetName` fails the static check here instead of inheriting
    "no years" and refusing a filter its split could serve.
    """
    match dataset_name:
        case "ogbl-collab":
            return True
        case (
            "cora"
            | "citeseer"
            | "pubmed"
            | "ogbl-ddi"
            | "ogbl-ppa"
            | "ogbl-citation2"
            | "usair"
            | "ns"
            | "pb"
            | "yeast"
            | "celegans"
            | "power"
            | "router"
            | "ecoli"
            | "chameleon"
            | "squirrel"
            | "chameleon-filtered"
            | "squirrel-filtered"
        ):
            return False
        case unreachable:
            assert_never(unreachable)


def valid_edges_admissible_at_test(dataset_name: DatasetName) -> bool:
    """Whether the benchmark lets the validation edges join the graph the
    test queries read.

    OGB's leaderboard rules allow it on ogbl-collab alone, whose split is by
    year, so the validation edges are history at test time; ogbl-ppa and
    ogbl-ddi split by protein species and drug group, where a validation edge
    is a held-out sample like a test edge, and ogbl-citation2 splits by year
    but is not granted the allowance. The Planetoid, MPLP and heterophilic
    splits are random.
    """
    match dataset_name:
        case "ogbl-collab":
            return True
        case (
            "cora"
            | "citeseer"
            | "pubmed"
            | "ogbl-ddi"
            | "ogbl-ppa"
            | "ogbl-citation2"
            | "usair"
            | "ns"
            | "pb"
            | "yeast"
            | "celegans"
            | "power"
            | "router"
            | "ecoli"
            | "chameleon"
            | "squirrel"
            | "chameleon-filtered"
            | "squirrel-filtered"
        ):
            return False
        case unreachable:
            assert_never(unreachable)


@final
class DataConfig(StrictModel):
    """The dataset, where it is read from, and the two ogbl-collab choices the
    benchmark leaves to each work: a filter on the edges the graph is built
    from, and the graph the test queries read."""

    dataset_name: DatasetName
    """Required: the dataset decides what a run computes, so omitting it must
    be an error rather than a silently different run of something else."""
    data_dir: str = "data"

    edge_filter: str | None = None
    """Keep only the edges satisfying this predicate on the split's per-edge
    columns, or ``None`` for every edge.

    One form is admitted, ``year>=YYYY``, and the validator writes it back in
    that spelling, so the record carries one string per graph
    (`parse_edge_filter` owns the grammar and the range). It applies to the
    training split, which is the graph every phase reads, at training and at
    evaluation alike; the validation and test edges are untouched, so a
    result is scored on the benchmark's own queries. Refused on a dataset
    whose split records no year (`edge_years_recorded`), and at the loader
    where it would keep or drop nothing.

    The cutoff is not the benchmark's but each work's, and the works
    disagree, so a comparison names the row it matches. Every one of them
    keeps an edge where ``year >= cutoff``, which is what the grammar spells.

    | work | cutoff | where it is spelled |
    |---|---|---|
    | SEAL (Zhang and Chen 2018; the ``SEAL_OGB`` code) | none | no year handling |
    | PLNLP (Wang et al. 2021) | 2010 | ``--year=2010`` in the README's collab commands; the flag is off by default |
    | ELPH and BUDDY (Chamberlain et al. 2023) | 2007 | ``--year 2007`` in the README's collab commands; the flag is off by default |
    | NCN and NCNC (Wang, Yang and Zhang 2024) | none | no year handling |
    | MPLP (Dong, Guo and Chawla 2024) | 2010 | ``--year=2010`` in the README's collab commands; the flag is off by default |
    | Refined-GAE (Ma et al. 2025) | 2011 | hard-coded in the collab loader |
    | PENCIL (Truong et al. 2026) | 2007 | hard-coded in the collab loader, after BUDDY |

    On ogbl-collab ``year>=2007`` keeps 69% of the training edges, ``year>=2010``
    56% and ``year>=2011`` 51% (2026-09-09)."""

    test_graph: TestGraphName = "train"
    """The graph the test queries read their structure from: the training
    graph, or the training graph with the validation edges added.

    ``train+valid`` adds the validation edges, unweighted and symmetrized, to
    the graph the test queries' features, tables and ball are read on;
    validation queries read the training graph either way, since a
    validation edge cannot be both a query and its own context. Refused
    where the benchmark does not allow it (`valid_edges_admissible_at_test`),
    which leaves ``train`` the only legal value on every dataset but
    ogbl-collab.

    On ogbl-collab nearly every reported number takes the allowance, so a
    comparison against one of them wants ``train+valid``; the rows that do
    not are the exception worth naming.

    | work | test graph | where it is spelled |
    |---|---|---|
    | SEAL (Zhang and Chen 2018; the ``SEAL_OGB`` code) | train+valid | ``--use_valedges_as_input``, which the README says to append to the final command |
    | PLNLP (Wang et al. 2021) | train+valid | ``--use_valedges_as_input=True`` in the README's collab commands |
    | ELPH and BUDDY (Chamberlain et al. 2023) | train+valid | unconditional for ogbl-collab in the loader |
    | NCN and NCNC (Wang, Yang and Zhang 2024) | train+valid | ``--use_valedges_as_input`` in the README's collab command |
    | MPLP (Dong, Guo and Chawla 2024) | train+valid | ``--use_valedges_as_input=True`` in the README's collab commands |
    | Refined-GAE (Ma et al. 2025) | train | ``--use_valid_as_input`` exists, off by default, and the README's collab command leaves it off |
    | PENCIL (Truong et al. 2026) | train+valid | unconditional for ogbl-collab in the loader |
    """

    heterophilic_protocol: HeterophilicProtocolName | None = None
    """The protocol a heterophilic graph is read under (`HeterophilicProtocolName`),
    and ``None`` on every other dataset, where there is no choice to make.

    Required on a heterophilic graph, since the two protocols read different
    graphs, splits and negatives, and refused elsewhere; ``disenlink`` is
    refused off `DISENLINK_DATASETS`.
    Under ``disenlink`` the split is a function of ``train.seed``, so seed k of
    every model reads split k."""

    heterophilic_split_seed: Annotated[int, Field(ge=0)] = 0
    """The seed of the split a heterophilic graph is read under
    ``heart_existing`` (`data.draw_heterophilic_split`), apart from
    ``train.seed``, so every seed of an arm ranks the same pairs.

    Seed 0 is the split every model read before the field, and the only value
    admitted off ``heart_existing``, where nothing reads it.
    A seed's split is drawn once and written under
    ``data/heterophilic/<graph>/`` beside seed 0's."""

    valid_train_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] | None = None
    """The fraction of the validation positives moved into the training
    positives and the training graph, or ``None`` for none; the positives
    left are the validation set, which selects the checkpoint and is scored
    as validation.

    The moved positives are a prefix of one permutation of the validation
    rows under a seed of their own (`data.VALID_TRAIN_SPLIT_SEED`), so every
    seed, process and resume moves the same ones, and a larger fraction's
    validation set is contained in a smaller one's. The bounds keep both
    parts non-empty: a fraction of 1 would leave nothing to select on.
    Validation's per-positive HeaRT negatives go with their positives; its
    shared benchmark pool stays whole. Requires ``test_graph: train+valid``,
    since a test graph without the validation edges would hold the moved
    ones and not the rest; refused where the benchmark does not allow
    validation edges into the model (`valid_edges_admissible_at_test`).

    OGB's rules let ogbl-collab's validation edges train the model once
    hyperparameters are fixed, and PLNLP's collab commands
    (``--use_valedges_as_input=True``) make them training positives outright,
    selecting on the validation it trained on; the split keeps a held-out part
    to select on instead."""

    train_slice: int | None = None
    """Train on the training rows of this year alone, over the graph of the
    rows before it (`data.slice_training`), or ``None`` to train on every row
    over the graph they form.

    The positives are that year's pairs between vertices the earlier rows
    already hold, which is how OGB drew ogbl-collab's validation and test
    pairs from the years after its training span, so a training query reads
    its graph as a held-out one does: a collaboration it repeats present, the
    co-authors of its own paper absent. Validation reads the training graph,
    and the test graph holds every training row and the validation rows.
    Requires rows with years (`edge_years_recorded`) and ``test_graph:
    train+valid``; refused beside ``valid_train_fraction``."""

    train_positives_from: int | None = None
    """Train on the training rows from this year on, over the graph every
    row forms (`data.recent_positives`), or ``None`` to train on every row.

    The graph, and so every feature, is unchanged; the loss reads the recent
    rows alone, whose endpoints publish near the end of the span as the
    held-out pairs of the years after it do. Requires rows with years
    (`edge_years_recorded`); refused beside ``train_slice`` and
    ``valid_train_fraction``."""

    tick_positives: dict[EvalSettingName, int] = Field(default_factory=dict)
    """How many positives of each split an eval tick scores for the settings
    named, the settings left out being scored whole.

    A tick is the positives times their negatives in ball queries, which on a
    large split is training epochs of compute per tick: HeaRT's 500 negatives
    a positive are 133M queries on ogbl-ddi, about sixty epochs, and
    ogbl-citation2's per-source banks of 1000 are 173M on the benchmark
    protocol, about three. Selection needs only a signal that ranks the
    epochs, so a setting whose pool costs more than the epoch it judges is
    sampled: the sample is drawn once per run from the split's positives
    under a fixed seed, so every seed of an arm and every resume select on
    the same queries, and a split with fewer positives than the count is
    taken whole. Each sampled positive keeps its own negatives where the
    negatives are per-positive, and the whole shared pool where they are one
    pool, which is what ranking against that pool means.

    The record then says which it holds: a sampled setting's tick rows are
    the sample's, and `results._aggregate_and_save_results` marks the primary
    ``pool: "sample"`` where the headline setting is one of them.
    `train-link --score` computes the whole pool at the selected checkpoint,
    the HeaRT setting today (`link_prediction.score`), so a sampled benchmark
    keeps a sample's headline until it is scored by hand."""

    @field_validator("tick_positives", mode="after")
    @classmethod
    def _check_tick_positives(cls, value: dict[str, int]) -> dict[str, int]:
        """A count that is not a positive count samples nothing."""
        for setting, count in value.items():
            if count < 1:
                raise ValueError(f"data.tick_positives[{setting!r}]={count} is not a count >= 1.")
        return value

    @field_validator("edge_filter", mode="after")
    @classmethod
    def _canonical_edge_filter(cls, value: str | None) -> str | None:
        """One spelling per graph: the record carries the parsed form."""
        return None if value is None else parse_edge_filter(value).spelling

    @model_validator(mode="after")
    def _check_edge_filter_has_years(self) -> DataConfig:
        """A year predicate on a split without years would be silently no filter."""
        if self.edge_filter is not None and not edge_years_recorded(self.dataset_name):
            raise ValueError(
                f"data.edge_filter={self.edge_filter!r} on {self.dataset_name!r}, whose split "
                "records no year per training edge; the filter is for ogbl-collab."
            )
        return self

    @model_validator(mode="after")
    def _check_test_graph_admissible(self) -> DataConfig:
        """Validation edges join the test graph only where the benchmark allows it."""
        if self.test_graph == "train+valid" and not valid_edges_admissible_at_test(
            self.dataset_name
        ):
            raise ValueError(
                f"data.test_graph='train+valid' on {self.dataset_name!r}, where the benchmark "
                "does not allow the validation edges into the test graph; OGB's rules grant "
                "that to ogbl-collab alone."
            )
        return self

    @model_validator(mode="after")
    def _check_valid_train_fraction(self) -> DataConfig:
        """Validation edges train the model only where the benchmark allows them
        in, and only beside a test graph that holds all of them."""
        if self.valid_train_fraction is None:
            return self
        if not valid_edges_admissible_at_test(self.dataset_name):
            raise ValueError(
                f"data.valid_train_fraction={self.valid_train_fraction} on {self.dataset_name!r}, "
                "where the benchmark does not allow the validation edges into the model; OGB's "
                "rules grant that to ogbl-collab alone."
            )
        if self.test_graph != "train+valid":
            raise ValueError(
                f"data.valid_train_fraction={self.valid_train_fraction} with "
                f"test_graph={self.test_graph!r}: the test graph would hold the moved validation "
                "edges and not the rest; set test_graph: train+valid."
            )
        return self

    @model_validator(mode="after")
    def _check_train_slice(self) -> DataConfig:
        """A slice reads the rows' years and hands the rows it leaves out of the
        training graph to the test graph."""
        if self.train_slice is None:
            return self
        if not edge_years_recorded(self.dataset_name):
            raise ValueError(
                f"data.train_slice={self.train_slice} on {self.dataset_name!r}, whose split "
                "records no year per row."
            )
        if self.test_graph != "train+valid":
            raise ValueError(
                f"data.train_slice={self.train_slice} with test_graph={self.test_graph!r}: the "
                "test graph would lack the rows of the slice year; set test_graph: train+valid."
            )
        if self.valid_train_fraction is not None:
            raise ValueError("data.train_slice beside data.valid_train_fraction; set one.")
        year_min = self.edge_year_min
        if year_min is not None and self.train_slice <= year_min:
            raise ValueError(
                f"data.train_slice={self.train_slice} at or before the edge filter's "
                f"{year_min}: the training graph would be empty."
            )
        return self

    @model_validator(mode="after")
    def _check_heterophilic_protocol(self) -> DataConfig:
        """A heterophilic graph names its protocol, and no other dataset has one;
        a split seed other than 0 is read under ``heart_existing`` alone."""
        protocol = self.heterophilic_protocol
        heterophilic = self.dataset_name in HETEROPHILIC_DATASETS
        if heterophilic and protocol is None:
            raise ValueError(
                f"data.heterophilic_protocol is unset on {self.dataset_name!r}; name one of "
                "'heart_existing' and 'disenlink'."
            )
        if not heterophilic and protocol is not None:
            raise ValueError(
                f"data.heterophilic_protocol={protocol!r} on {self.dataset_name!r}, which is "
                "not a heterophilic graph."
            )
        if protocol == "disenlink" and self.dataset_name not in DISENLINK_DATASETS:
            raise ValueError(
                f"data.heterophilic_protocol='disenlink' on {self.dataset_name!r}; DisenLink's "
                f"setting exists for {sorted(DISENLINK_DATASETS)} only."
            )
        if self.heterophilic_split_seed != 0 and protocol != "heart_existing":
            raise ValueError(
                f"data.heterophilic_split_seed={self.heterophilic_split_seed} on "
                f"{self.dataset_name!r} under heterophilic_protocol={protocol!r}; a split seed "
                "is read under 'heart_existing' alone."
            )
        return self

    @model_validator(mode="after")
    def _check_train_positives_from(self) -> DataConfig:
        """The rows' years decide which rows the loss reads."""
        year = self.train_positives_from
        if year is None:
            return self
        if not edge_years_recorded(self.dataset_name):
            raise ValueError(
                f"data.train_positives_from={year} on {self.dataset_name!r}, whose split "
                "records no year per row."
            )
        if self.train_slice is not None or self.valid_train_fraction is not None:
            raise ValueError(
                "data.train_positives_from beside data.train_slice or data.valid_train_fraction; "
                "set one."
            )
        return self

    @property
    def edge_year_min(self) -> int | None:
        """The parsed ``edge_filter``'s year, what the loader takes; ``None`` for no filter."""
        return None if self.edge_filter is None else parse_edge_filter(self.edge_filter).year


def sampled_settings(config: ExperimentConfig) -> list[EvalSettingName]:
    """Every setting whose eval tick scores a sample of its positives rather
    than its whole pool (`DataConfig.tick_positives`), in the config's order.

    These are the settings whose recorded number is the sample's and not the
    one a paper cites, so they are what `link_prediction.score.score_run`
    exists for, and an empty list means the record's ticks already carry the
    pools and scoring would recompute what it holds.
    """
    return [setting for setting in config.eval_settings if setting in config.data.tick_positives]


def _every_pair_cells_fit(dataset_name: DatasetName) -> bool:
    """Whether the query edge's cells at every ordered pair of the dataset's vertices fit
    a device, eight float32 cells a pair, the walk encodings through `P^3`, being 12 GB
    at pubmed's 19,717 vertices and 1.8 TB at ogbl-collab's 235,868."""
    match dataset_name:
        case (
            "cora"
            | "citeseer"
            | "pubmed"
            | "ogbl-ddi"
            | "usair"
            | "ns"
            | "pb"
            | "yeast"
            | "celegans"
            | "power"
            | "router"
            | "ecoli"
            | "chameleon"
            | "squirrel"
            | "chameleon-filtered"
            | "squirrel-filtered"
        ):
            return True
        case "ogbl-collab" | "ogbl-ppa" | "ogbl-citation2":
            return False
        case unreachable:
            assert_never(unreachable)


def metric_for_setting(dataset_name: DatasetName, setting: EvalSettingName) -> str:
    """Resolve the primary metric used for early stopping and headline reporting.

    The "primary" metric drives:
      * per-setting early stopping (a setting stagnates when its primary metric
        on the validation curve has not improved for ``train.early_stop_evals``
        evals — or its ``early_stop_epochs`` translated equivalent);
      * which test score is reported next to the model name in summary.txt;
      * which logger curve `results._aggregate_and_save_results` consults
        to pick the "best epoch" of a run.

    Defaults follow the convention that makes each setting's number directly
    comparable to its reference reporting:

      * ``heart``: MRR. HeaRT's per-positive K-hard-negative ranking (typical
        K=500) is exactly what MRR measures; Hits@K caps at 1 since K is
        small.
      * ``benchmark``: the per-OGBL-leaderboard Hits@K cutoff that OGB's
        ``Evaluator.eval(...)['hits@K']`` reports — the global-cutoff variant
        ``Hits@K_global`` from ``compute_mrr_and_hits_shared``. Citation2 uses
        MRR because OGB ships per-source 1000 negatives there (dim==3 path), so
        only the per-positive ranking metric is well-defined. Planetoid
        defaults to MRR.
    """
    if setting == "heart":
        return "MRR"
    # The match spells the MPLP names out rather than testing MPLP_DATASETS:
    # a dataset added to DatasetName then fails the static exhaustiveness
    # check here, forcing a metric decision instead of inheriting one.
    match dataset_name:
        case "ogbl-collab":
            return "Hits@50_global"
        case "ogbl-ddi":
            return "Hits@20_global"
        case "ogbl-ppa":
            return "Hits@100_global"
        case "ogbl-citation2":
            return "MRR"
        case "usair" | "ns" | "pb" | "yeast" | "celegans" | "power" | "router" | "ecoli":
            # MPLP Table 1 reports Hits@50 via OGB's Evaluator (global cutoff
            # over the shared random-negative pool) -- our ``Hits@50_global``
            # has the same semantics.
            return "Hits@50_global"
        case "cora" | "citeseer" | "pubmed":
            return "MRR"
        case "chameleon" | "squirrel" | "chameleon-filtered" | "squirrel-filtered":
            # Link-MoE's Table 10 reports MRR, stating an 85/5/10 split and
            # DisenLink's setting alone; under either protocol a positive is
            # ranked against its split's shared pool, as on Planetoid.
            return "MRR"
        case unreachable:
            assert_never(unreachable)


@final
class ExperimentConfig(StrictModel):
    """One link-prediction experiment: the model, the training loop, the
    dataset, the device, where the record is written, and which evaluation
    settings tick. Every ``train-link`` config resolves to this schema, and
    ``config.json`` records it."""

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_comet_switch(cls, data: object) -> object:
        """A record written while runs tracked to Comet carries ``comet_enabled``, which
        configures nothing now; dropped so such a record still resumes and reloads."""
        if isinstance(data, dict) and "comet_enabled" in data:
            return {key: value for key, value in data.items() if key != "comet_enabled"}
        return data

    model: VephormerConfig
    """The model, directly, as ``GraphExperimentConfig.model`` is.

    Vephormer is the only model here, so a wrapper naming which one -- a
    single-valued ``Literal`` beside a single sub-config -- described nothing
    a reader could act on while making every path one level deeper than the
    graph pipeline's. What the run is is recorded by ``run_name`` and by the
    class the driver builds, neither of which a config chooses.
    """
    train: TrainConfig = Field(default_factory=TrainConfig)
    data: DataConfig
    """Required, since it carries the dataset."""
    device: str = "cuda:0"
    output_dir: str
    """Where run directories are made; a launch fills it from the checkout's site where a config file names
    none (`placed`)."""
    eval_settings: list[EvalSettingName] = Field(default_factory=lambda: ["heart", "benchmark"])
    """Evaluation settings active for the run. Default is heart-first because
    HeaRT-paper numbers are the headline-of-interest in most of our work.

    Early stopping uses an AND policy across all gating settings —
    every gating setting must stagnate before training stops. See
    ``TrainConfig.early_stop_evals`` and ``early_stop_epochs`` (and
    their dict forms) for how to opt out of individual settings or
    set per-setting thresholds. The summary.txt/results.json headline
    picks "heart" when present regardless of order."""

    @model_validator(mode="after")
    def _check_eval_settings_distinct(self) -> ExperimentConfig:
        # A repeated setting would run its eval forward pass twice per tick
        # and feed the early stopper twice, halving effective patience.
        duplicated = {s for s in self.eval_settings if self.eval_settings.count(s) > 1}
        if duplicated:
            raise ValueError(
                f"eval_settings lists {sorted(duplicated)} more than once; got {self.eval_settings}."
            )
        return self

    def metric_for(self, setting: EvalSettingName) -> str:
        """The primary metric for a setting, from the dataset and the setting.

        There is no field to override it with. The metric a setting reports
        follows from that setting's negative layout and the dataset's
        leaderboard convention, both of which `metric_for_setting`
        already knows; a field would have been a second answer that has to be
        kept agreeing with the first, defaulting to a sentinel meaning "use
        the first one after all".
        """
        return metric_for_setting(self.data.dataset_name, setting)

    source_config_stem: str | None = None
    """Stem of the YAML config file this experiment was launched from
    (e.g. ``"vephormer_pubmed"`` for
    ``configs/lp/vephormer/vephormer_pubmed.yaml``).

    Auto-populated by the CLI entrypoint at launch time. Names a seed's
    run on the site's tracker and its group,
    so the runs of one model class do not collide on a generic name. Left
    ``None`` for code paths that construct the config programmatically
    rather than from a YAML file."""

    trackio_enabled: bool = True
    """Report each seed to the site's tracker as its ticks land (`site.Site.open_tracker`), where the
    site has one. Tests set this to ``False``."""
    compile: bool = True
    """Wrap the model with ``torch.compile`` before training.

    Default is True as a "simple and maintainable" perf win;
    set to False in the experiment YAML when compile is known to break or
    where compile-introduced numerical drift is unacceptable. There is no
    eager fallback: ``train._force_compile`` forces compilation with a warmup
    forward+backward and fails fast with an actionable error on any
    compile failure (a toolchain incompatibility, not a model/data bug),
    rather than silently degrading to eager."""
    matmul_precision: MatmulPrecisionName = "high"
    """Passed verbatim to ``torch.set_float32_matmul_precision`` at run
    start. PyTorch's official literal; the underlying numerical format
    each value maps to (per the PyTorch docs):

    - "highest" (the PyTorch default): strict 23-bit mantissa fp32
      matmul. Bit-exact fp32. Use for numerical regression tests and
      workloads where fp32 precision actually matters (linear solves,
      small matmuls where the TF32 kernel dispatch overhead dominates,
      etc.).
    - "high" (**our default**): TF32 on Ampere+ (incl. Ada / Blackwell).
      10-bit mantissa matmul, fp32 accumulate. ~1.5-3x speedup on large
      matmuls (Transformer attention QK/V, FFN). Well-tolerated by
      Transformer training.
    - "medium": allows bfloat16 matmul. Biggest speedup, largest
      precision drop. Enable only after measuring training stability on
      the target workload.

    Applied globally at the top of ``train.run_vephormer`` so every pipeline honors
    the same setting; the resolved value is saved in ``config.json`` with
    each run so you can tell after the fact which numerical path a given
    result was produced under."""

    @model_validator(mode="after")
    def _check_heart_unavailable(self) -> ExperimentConfig:
        """The MPLP and heterophilic graphs have no HeaRT hard negatives.

        Their splits are drawn locally (``data.load_mplp_mat``,
        ``data.load_heterophilic``), and HeaRT never published per-positive
        K-hard-negative samples for them. ``eval_settings: [heart]`` would
        silently fail downstream when the loader has no ``heart_*_pos_indices``
        to index. Catch it at config-validation time.
        """
        name = self.data.dataset_name
        if name in MPLP_DATASETS | HETEROPHILIC_DATASETS and "heart" in self.eval_settings:
            raise ValueError(
                f"Dataset {name!r} has no HeaRT hard negatives: its split is drawn "
                "here, not published. Set eval_settings: [benchmark]."
            )
        return self

    @model_validator(mode="after")
    def _check_attention_impl_batch_size(self) -> ExperimentConfig:
        """Reject ``attention_impl='mha'`` at batch sizes above the grid cap.

        Packed-QKV flash-SDPA returns ``cudaErrorInvalidValue`` under
        ``torch.compile`` for batch dims above the CUDA grid cap (65535),
        regardless of seq_len — a hard crash at the first step. Catch it at
        config time and point to the ``separate_qkv`` implementation, which
        routes through the efficient/math backends and handles any batch.
        ``eval_batch_size`` is checked too: eval chunks its forwards by
        exactly that value (``_evaluate`` → ``_chunked_forward``), so an
        oversized setting crashes identically at the first eval tick.
        """
        if self.model.attention_impl == "mha":
            for knob, value in (
                ("train.batch_size", self.train.batch_size),
                ("train.eval_batch_size", self.train.eval_batch_size),
            ):
                if value > 65535:
                    raise ValueError(
                        f"model.attention_impl='mha' with "
                        f"{knob}={value} (> 65535) will crash: packed-QKV "
                        f"flash-SDPA exceeds the CUDA grid cap under compile. "
                        f"Set model.attention_impl='separate_qkv' for "
                        f"large-batch configs (e.g. ogbl-ppa), or reduce {knob} "
                        f"to <= 65535."
                    )
        return self

    @model_validator(mode="after")
    def _check_setting_dict_keys(self) -> ExperimentConfig:
        """A per-setting dict must reference only active eval settings.

        Catches typos and silent dead-key configurations: a dict like
        ``early_stop_evals: {heart: 10}`` with ``eval_settings:
        [benchmark]`` would otherwise mean "no setting gates this knob",
        — almost never the intent, and ``tick_positives`` naming an inactive
        setting would likewise sample nothing while reading as a bounded tick.
        """
        active = set(self.eval_settings)
        for field, value in (
            ("train.early_stop_evals", self.train.early_stop_evals),
            ("train.early_stop_epochs", self.train.early_stop_epochs),
            ("data.tick_positives", self.data.tick_positives),
        ):
            if isinstance(value, dict):
                extra = set(value.keys()) - active
                if extra:
                    raise ValueError(
                        f"{field} has keys {sorted(extra)} that are not in "
                        f"eval_settings={sorted(active)}. Either drop the "
                        f"extra keys or add the settings to eval_settings."
                    )
        return self

    @model_validator(mode="after")
    def _check_eval_cadence_fits_epoch_budget(self) -> ExperimentConfig:
        """Every active setting must get at least one eval tick.

        A setting whose cadence ``epochs_per_eval * eval_multiplier``
        exceeds ``epochs`` never ticks: no best checkpoint is written, its
        early-stop counter never advances (which blocks the all-settings
        stop policy for the whole run), and the run "completes" with a
        ``results.json`` whose primary is null — hours of training with
        nothing to show, surfaced only by a post-hoc aggregation warning.
        """
        for setting in self.eval_settings:
            cadence = self.train.epochs_per_eval * self.train.eval_multiplier.get(setting, 1)
            if cadence > self.train.epochs:
                raise ValueError(
                    f"eval setting {setting!r} never ticks: epochs_per_eval "
                    f"({self.train.epochs_per_eval}) x eval_multiplier "
                    f"({self.train.eval_multiplier.get(setting, 1)}) = {cadence} "
                    f"exceeds train.epochs ({self.train.epochs}). Raise epochs, "
                    f"lower the cadence, or drop the setting from eval_settings."
                )
        return self

    @model_validator(mode="after")
    def _check_pair_records_on_a_whole_graph(self) -> ExperimentConfig:
        """A thinned graph drops rows whose records the count would still read."""
        dated = self.model.vertex_recency or self.model.context_recency
        reads_records = self.model.pair_records or dated or self.model.edge_history
        if reads_records and self.train.graph_dropout is not None:
            raise ValueError(
                "model.pair_records, model.vertex_recency and model.edge_history read the "
                "records of the graph a "
                "query reads, and train.graph_dropout thins that graph each epoch without its "
                "records; set one."
            )
        if self.model.pair_cosine and "v" not in attribute_classes(self.data.dataset_name):
            raise ValueError(
                f"model.pair_cosine reads the endpoints' attribute rows, which "
                f"{self.data.dataset_name!r} does not provide."
            )
        if dated and not edge_years_recorded(self.data.dataset_name):
            raise ValueError(
                f"model.vertex_recency and model.context_recency read the year of each record, which "
                f"{self.data.dataset_name!r} does not record."
            )
        if self.model.edge_history and not edge_years_recorded(self.data.dataset_name):
            raise ValueError(
                f"model.edge_history reads the year and the weight of each record, which "
                f"{self.data.dataset_name!r} does not record."
            )
        return self

    @model_validator(mode="after")
    def _check_neo_gnn_loss(self) -> ExperimentConfig:
        """Neo-GNN's scorer returns three probabilities in training, which its own objective
        reads and no other does."""
        neo_gnn = isinstance(self.model.pair_mlp, NeoGNNPair)
        if neo_gnn != (self.train.loss is TrainLossName.NEO_GNN):
            raise ValueError(
                f"train.loss={self.train.loss.value!r} with "
                f"{'' if neo_gnn else 'no '}Neo-GNN scorer; train.loss is 'neo_gnn' exactly "
                "where model.pair_mlp is Neo-GNN's."
            )
        return self

    @model_validator(mode="after")
    def _check_adjacency_loss(self) -> ExperimentConfig:
        """The dense reconstruction scores every pair by the graph autoencoder's decoder over
        the whole graph's GCN rows, one step an epoch: no other scorer forms a score matrix,
        a batch removed from the encoder's graph has no meaning when the batch is every pair,
        and a schedule or a tick counted in micro-batches would count steps that never run."""
        if self.train.loss is not TrainLossName.ADJACENCY_BCE:
            return self
        model, train = self.model, self.train
        gcn = model.attribute_gcn
        requirements = [
            (
                isinstance(model.pair_mlp, InnerProductPair) and model.layer_stack is None,
                "model.pair_mlp must be the inner product with no trunk",
            ),
            (
                isinstance(gcn, AttributeGCN) and gcn.batch_edges == "kept",
                "model.attribute_gcn must be a GCN with batch_edges: kept",
            ),
            (model.attribute_edge_lift is None, "model.attribute_edge_lift must be null"),
            (
                not (
                    isinstance(model.pair_mlp, InnerProductPair)
                    and model.pair_mlp.query_edge == "linear"
                )
                or _every_pair_cells_fit(self.data.dataset_name),
                (
                    "the query edge's walk encodings over every pair of "
                    f"{self.data.dataset_name!r}, n^2 rows of cells, fit no device, so its "
                    "pair_mlp.query_edge must be unread"
                ),
            ),
            (train.graph_dropout is None, "train.graph_dropout must be null"),
            (train.lr_schedule == "none", 'train.lr_schedule must be "none"'),
            (train.evals_per_epoch == 1, "train.evals_per_epoch must be 1"),
            (train.grad_accumulation == 1, "train.grad_accumulation must be 1"),
        ]
        problems = [message for met, message in requirements if not met]
        if problems:
            raise ValueError(
                "train.loss='adjacency_bce' reconstructs the adjacency from the inner product "
                "of every vertex's GCN row, one step an epoch: " + "; ".join(problems) + "."
            )
        return self

    @model_validator(mode="after")
    def _check_graph_dropout_redraws_negatives(self) -> ExperimentConfig:
        """A thinned graph is per epoch, so its negatives must be too.

        Under ``per_seed`` the negatives' features are computed once on the
        full graph, and an epoch's positives on the thinned one would then be
        read against negatives that never saw the deficit -- a distribution
        gap the model would learn as the label.
        """
        if self.train.graph_dropout is not None and self.train.train_neg_resample != "per_epoch":
            raise ValueError(
                "train.graph_dropout thins the training graph every epoch, so the negatives "
                "must be redrawn and featured on it every epoch: set train.train_neg_resample: "
                f'"per_epoch" (got {self.train.train_neg_resample!r}).'
            )
        return self

    @model_validator(mode="after")
    def _check_evals_per_epoch(self) -> ExperimentConfig:
        """Several ticks an epoch split one pass over the rows of one
        dataset; a mode that redraws the negatives between ticks has no pass
        to split, and a stop counted in epochs has no whole number of ticks."""
        ticks = self.train.evals_per_epoch
        if ticks == 1:
            return self
        if self.train.train_neg_resample != "per_seed":
            raise ValueError(
                f"train.evals_per_epoch={ticks} splits one pass over the rows, which stand "
                'still for a pass only under train.train_neg_resample: "per_seed" '
                f"(got {self.train.train_neg_resample!r})."
            )
        if self.train.epochs_per_eval != 1:
            raise ValueError(
                f"train.evals_per_epoch={ticks} and train.epochs_per_eval="
                f"{self.train.epochs_per_eval} space the ticks in opposite directions; "
                "leave one of them at 1."
            )
        if self.train.early_stop_epochs not in ("disabled", {}):
            raise ValueError(
                f"train.evals_per_epoch={ticks} takes its stop in ticks: set "
                "train.early_stop_evals and leave train.early_stop_epochs disabled."
            )
        return self

    @model_validator(mode="after")
    def _check_propagation_has_features_to_propagate(self) -> ExperimentConfig:
        """A propagation stage without the vertex attributes configures nothing.

        The stage smooths what the pathway carries, so with ``attributes: []``
        it would run and be discarded -- an ablation arm whose config claims a
        feature treatment its model never applies, which is exactly the record
        that reads as a different run than it was.
        """
        if self.model.attribute_propagation is not None and "v" not in self.model.attributes:
            raise ValueError(
                "model.attribute_propagation is set while model.attributes has no 'v', "
                "so the propagated attributes would be computed and discarded. Drop the "
                "propagation, or add 'v' to model.attributes."
            )
        return self

    @model_validator(mode="after")
    def _check_attributes_available(self) -> ExperimentConfig:
        """A class the dataset does not provide cannot be read.

        The raise in ``_build_model`` fires only in Phase 4 -- after the bundled
        feature precompute, which is hours at OGB scale -- so the table
        (`attribute_classes`) is consulted here at parse time instead.
        """
        available = attribute_classes(self.data.dataset_name)
        missing = self.model.attributes - available
        if missing:
            raise ValueError(
                f"model.attributes names {sorted(missing)} which {self.data.dataset_name!r} does "
                f"not provide; it provides {sorted(available) or 'no attributes'}."
            )
        return self


def placed(raw: Mapping[str, Any], output_root: str) -> dict[str, Any]:
    """A config as read from its files, its ``output_dir`` the task's folder under ``output_root`` where they name
    none, so one file writes wherever the checkout keeps its runs (`site.Site.output_root`)."""
    return {"output_dir": f"{output_root}/link_prediction", **raw}


def read_config(
    layers: Sequence[Path], overrides: Sequence[str], *, output_root: str
) -> ExperimentConfig:
    """A config from its files and dot-overrides (`vephormer_workbench.run.cli_common.resolve_config_dict`), placed under
    ``output_root`` where they name no output folder (`placed`)."""
    return ExperimentConfig(**placed(resolve_config_dict(layers, overrides), output_root))
