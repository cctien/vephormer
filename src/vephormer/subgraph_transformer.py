"""A transformer over a query's Levi ball, flat, with an optional
message-passing step per layer.

The three-token model's successor for link prediction: the query edge and its
endpoints as before, plus the Levi ball the query's context induces -- its
vertices, its incident edges, at extent 8 the edges among them, and at
extent 10 the second ring's vertices with the edges joining the rings -- and
a per-layer step that passes the hidden state over the ball's own Levi
graph::

    X   = [e_uv, u, v, w_1 .. w_c, (u,w_i)/(v,w_i) .., (w_i,w_j) .., x_1 .. x_r, (w_i,x_j) ..]   per query, flat over the batch
    for l in [1, L]:
        Z = FlatPreNormTransformerBlock_l(X, cu_seqlens)   # attention over the block's mask
        X = Z + P_l(D~^-1 (A~ + I) Z)                      # where the block names a step, over its relation
    logit = Head(HeadNorm(X[segment starts]))

Every token carries what its class carries. The endpoints and the query edge
arrive with their features computed per query; a ball vertex gathers the
same V inventory from a table over the vertices, an edge token the same E
inventory from a table over the edges, and each gathered row is carried onto
the query's canonical at the token (``link_prediction.context_tables``). The
two classes then read through the same two input projections and the same
two class embeddings whichever token they sit in; a ball vertex adds its
place in the query, the one thing an endpoint has by position instead.

The trunk is a stack of named blocks (``layer_stack`` and ``blocks``
in the schema): each block attends over the whole segment or over a
relation on the token set, and may be followed by a step over a relation;
the layout builds each relation the legend names once per batch, and a
block reads its own by name. The batch is one flat list with segment
offsets, so attention on the variable-length flash kernel and a step as a
scatter over a relation's edge list both cost the sum of the balls rather
than a rectangle padded to the largest. The ball excludes the other endpoint before anything is
counted, so the token set and the ranking that cuts it are train-eval
invariant by construction, and the operand is the Levi graph on the run's
canonical: the query token is joined to its endpoints on the additive
canonical and stands alone on the subtractive one, the same for every query
either way. The table rows are corrected per query, which is what
``is_edge`` is for.

The step is the component PENCIL's own ablation credits with most of its
margin -- 7.6 MRR on cora and 16.8 on pubmed against the same model without it
-- and it is what the commitment that PE work is feature work, not
architecture work, says should not be necessary. It is PENCIL's operator
and placement with a linear, zero-started projection in place of their
small random linear-GELU one, over this token set's relation rather than
their vertex-only subgraph without the target edge (``BlockSpec`` in the
schema carries the differences). The two are arms of one
comparison here, which is why the step is named per block rather than
always on.

Swap symmetry under ``u <-> v`` holds as in the three-token model: the two
endpoint tokens share a projection, what a ball vertex is told is symmetric
under the swap, every edge row and its correction are computed by one rule, attention
is permutation-equivariant within a segment, and the Levi graph is a
symmetric operator on a token set the swap maps to itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never, cast, final

import torch
from jaxtyping import Bool, Float, Int
from loguru import logger
from torch import Tensor, nn

from vephormer.attributes import (
    AttributeGCN,
    AttributeLightGCN,
    AttributeMPLPGCN,
    AttributeProjection,
    AttributeSAGE,
    AttributeSIGN,
    EdgeLift,
    ProjectionKind,
    batch_edge_weight,
    lazy_plus_correction,
)
from vephormer.endpoint_pass import (
    EditFactors,
    EndpointPass,
    QueryCell,
    QueryCellPlan,
    carry_entries,
    edit_factors,
    propagate_signal,
    query_cell_columns,
    run_endpoint_pass,
    truncate_pass,
)

# The imports from the task package: this model is a link query's, taking
# ``edges`` and ``is_edge``, so the set of token classes it can build and the
# tables those classes read are the link-prediction schema's to name. Nothing
# here is imported back, and the schema stays torch-free
# (``tests/test_cheap_imports.py``).
from vephormer.link_prediction.config import (
    AttributeGCN as AttributeGCNSpec,
    AttributeLightGCN as AttributeLightGCNSpec,
    AttributeMPLPGCN as AttributeMPLPGCNSpec,
    AttributeSAGE as AttributeSAGESpec,
    AttributeSIGN as AttributeSIGNSpec,
    BallExtent,
    BlockSpec,
    BUDDYPair,
    ContextSignal,
    ContextTokenSetName,
    FeatureGraphName,
    HadamardPairMLP,
    InnerProductPair,
    MPLPPair,
    NeoGNNPair,
    PairMLP,
    ProbeOperatorName,
    ProbesConfig,
    ReadoutName,
    ScalarEncodingName,
    SubgraphWalkFactorsSpec,
    SupergraphWalkFactorsSpec,
    TokenBudget,
    legal_relations,
)
from vephormer.link_prediction.context_tables import (
    TablePlan,
    carried_corrections,
    context_edge_quantities,
    correct_context_edge_rows,
    correct_edge_rows,
    correct_vertex_rows,
    incident_edge_quantities,
    ring_edge_quantities,
    ring_vertex_quantities,
    vertex_quantities,
)
from vephormer.link_prediction.features.canonical import (
    Canonical,
    canonical_delta,
    canonical_edge_present,
)
from vephormer.link_prediction.features.spec import VectorName
from vephormer.model import TokenInputProjection, reset_vertex_identity
from vephormer.pair_head import HadamardPairMLPHead, InnerProductPairHead, PairMLPHead
from vephormer.probe_factors import (
    ProbeFactors,
    ProbeState,
    SketchCell,
    SketchCellPlan,
    segment_pairs,
)
from vephormer.relation_factors import TokenGraphWalkFactors, token_relation_stack
from vephormer.relative_encoding import (
    EncodingReaders,
    FeatureKey,
    PairReader,
    SourceKey,
    selected_stack,
)
from vephormer.relative_schema import WalkSource
from vephormer.schema import EdgeLiftTerm, RelationName, TokenClass, check_block_name, resolve_trunk
from vephormer.structural_heads import BUDDYPairHead, MPLPPairHead, NeoGNNPairHead
from vephormer.subgraph_cells import LocalCell, evaluate_local_cells, local_graph, token_locals
from vephormer.subgraph_tokens import (
    VERTEX_QUERY_TOKENS,
    Ball,
    Cap,
    TokenLayout,
    assemble_tokens,
    edge_signals,
    levi_propagate,
    reference_token_count,
    ring_vertex_signals,
    sample_ball,
    signal_width,
    vertex_signals,
)
from vephormer.transformer import (
    Activation,
    FlatPreNormTransformerBlock,
    NormKind,
    PairBias,
    RelativeWalkInputs,
    make_norm,
    relative_walk_views,
    segment_positions,
)
from vephormer.two_hop import (
    RemoteStores,
    TwoHopPlacement,
    TwoHopRows,
    build_two_hop_rows,
    two_hop_digest,
)

_V_CLASS: int = 0
_E_CLASS: int = 1


def _padded_tokens(x: Float[Tensor, "N H"], layout: TokenLayout) -> Float[Tensor, "B S H"]:
    """The flat tokens in the padded layout the pair readers contract in.

    Padding rows stay zero; the attention masks them out of every logit, so
    what a reader computes there is discarded rather than merely small.
    """
    segment, position = segment_positions(layout.offsets)
    out = x.new_zeros(layout.offsets.numel() - 1, layout.max_len, x.size(-1))
    out[segment, position] = x
    return out


def _check_trunk(
    layer_stack: str | None,
    blocks: Sequence[BlockSpec],
    token_set: ContextTokenSetName,
    extent: BallExtent,
) -> tuple[tuple[BlockSpec, ...], frozenset[RelationName]]:
    """The schema's trunk checks re-asked of a model built by hand: the block
    each layer runs, and the relations the layout must build for them; none of
    either without a trunk."""
    if layer_stack is None:
        if blocks:
            raise ValueError(f"blocks {[b.name for b in blocks]} given with no layer_stack.")
        return (), frozenset()
    layers = resolve_trunk(layer_stack, blocks)
    legal = legal_relations(extent, token_set)
    wanted: set[RelationName] = set()
    for block in blocks:
        name = block.name
        check_block_name(name, block.mask)
        if block.mask != "all" and bool(block.relative_encoding):
            raise ValueError(
                f"block {name!r} carries factors under mask {block.mask!r}; the flat masked "
                "attention reads none."
            )
        if block.mask != "all":
            wanted.add(block.mask)
        if block.mpnn is not None:
            wanted.add(block.mpnn)
        for group in block.walk_groups:
            for feature in group.features:
                source = feature.source
                assert isinstance(source, WalkSource)
                wanted.add(source.construction.relation)
    if wanted - legal:
        raise ValueError(
            f"the legend names {sorted(wanted - legal)}, which {token_set!r} at extent {extent} "
            f"does not carry; it carries {sorted(legal)}."
        )
    return layers, frozenset(wanted)


PAIR_RECORD_BUCKETS: int = 5
"""The count of a query pair's records is read in buckets 0 to 3 and one for
4 or more; on ogbl-collab 0.97 of the training rows and of the test positives
fall below 4."""

RECENCY_GAPS: int = 11
"""An endpoint's recency is read as the years between the graph's last year
and the endpoint's, in buckets 0 to 9 and one for 10 or more, and a further
bucket for an endpoint with no record at all."""


def _pair_keys(edges: Int[Tensor, "B 2"], num_nodes: int) -> Int[Tensor, " B"]:
    low = torch.minimum(edges[:, 0], edges[:, 1]).to(torch.long)
    high = torch.maximum(edges[:, 0], edges[:, 1]).to(torch.long)
    return low * num_nodes + high


def record_state(
    records: Int[Tensor, "R 2"], years: Int[Tensor, " R"] | None, num_nodes: int
) -> dict[str, Tensor | None]:
    """A graph's records as the ball model reads them, `set_graph`'s entries.

    ``pair_records`` holds each record's unordered pair key, ``min * n + max``,
    sorted by key and then by year, repeats kept; ``record_years`` their years
    in that order and ``vertex_years`` per vertex its last year, its records
    in that year and its last year before it, 0 for none -- both ``None``
    where no years are given.
    """
    keys = _pair_keys(records, num_nodes)
    if years is None:
        return {"pair_records": torch.sort(keys).values, "record_years": None, "vertex_years": None}
    years = years.to(torch.long)
    by_year = torch.argsort(years, stable=True)
    order = by_year[torch.argsort(keys[by_year], stable=True)]
    ends = torch.cat([records[:, 0], records[:, 1]]).to(torch.long)
    when = torch.cat([years, years])
    last = torch.zeros(num_nodes, dtype=torch.long).scatter_reduce(0, ends, when, "amax")
    at_last = when == last[ends]
    in_last = torch.zeros(num_nodes, dtype=torch.long).index_add_(0, ends, at_last.to(torch.long))
    before = torch.zeros(num_nodes, dtype=torch.long).scatter_reduce(
        0, ends[~at_last], when[~at_last], "amax"
    )
    return {
        "pair_records": keys[order],
        "record_years": years[order],
        "vertex_years": torch.stack([last, in_last, before], dim=1),
    }


def count_pair_records(
    keys: Int[Tensor, " R"], edges: Int[Tensor, "B 2"], num_nodes: int
) -> Int[Tensor, " B"]:
    """How many of the sorted ``keys`` are each query's unordered pair."""
    query = _pair_keys(edges, num_nodes)
    return torch.searchsorted(keys, query, right=True) - torch.searchsorted(keys, query)


def endpoint_gap(
    vertex_years: Int[Tensor, "n 3"],
    endpoints: Int[Tensor, " B"],
    withheld_year: Int[Tensor, " B"],
    end_year: Int[Tensor, ""],
) -> tuple[Int[Tensor, " B"], Bool[Tensor, " B"]]:
    """The years from each endpoint's last record to ``end_year``, at least 0,
    and whether the endpoint has a record at all, where a record of
    ``withheld_year`` is withheld when it is the endpoint's only one in its
    last year (0 withholds nothing).
    The gap of an endpoint without a record is meaningless."""
    last, in_last, before = vertex_years[endpoints].unbind(1)
    last = torch.where((withheld_year == last) & (in_last == 1), before, last)
    return (end_year - last).clamp(min=0), last > 0


def recency_bucket(gap: Int[Tensor, " B"], present: Bool[Tensor, " B"]) -> Int[Tensor, " B"]:
    """The bucket `RECENCY_GAPS` reads a gap in, and the last for no record."""
    return torch.where(present, gap.clamp(max=RECENCY_GAPS - 1), RECENCY_GAPS)


def endpoint_recency(
    vertex_years: Int[Tensor, "n 3"],
    endpoints: Int[Tensor, " B"],
    withheld_year: Int[Tensor, " B"],
    end_year: Int[Tensor, ""],
) -> Int[Tensor, " B"]:
    """The recency bucket of each endpoint, `endpoint_gap` read by `recency_bucket`."""
    return recency_bucket(*endpoint_gap(vertex_years, endpoints, withheld_year, end_year))


def thermometer_edges(cap: int, top: float, count: int) -> tuple[float, ...]:
    """``count`` edges: the integers 0 to ``cap``, then geometric steps from
    ``cap`` to ``top``."""
    steps = count - cap - 1
    if steps < 1 or top <= cap:
        raise ValueError(f"no tail from cap {cap} to {top} in {count} edges.")
    return (
        *map(float, range(cap + 1)),
        *(cap * (top / cap) ** (i / steps) for i in range(1, steps + 1)),
    )


PAIR_RECORD_EDGES: tuple[float, ...] = thermometer_edges(PAIR_RECORD_BUCKETS - 1, 64.0, 16)
"""The thermometer's edges for a pair's record count: 0 to 4, the binned cap,
then geometric to 64.
ogbl-collab holds one row per pair and year over 1963 to 2018, so no count
reaches 64."""

RECENCY_EDGES: tuple[float, ...] = thermometer_edges(RECENCY_GAPS - 1, 64.0, 16)
"""The thermometer's edges for the years since a vertex's last record: 0 to
10, the binned cap, then geometric to 64.
ogbl-collab's rows span 1963 to 2018, so no gap reaches 64."""


@final
class ThermometerEncoding(nn.Module):
    r"""A linear map of the piecewise-linear encoding of a nonnegative quantity
    over fixed edges $b_0 < \dots < b_T$:
    $e_t = \operatorname{clamp}((x - b_t) / (b_{t+1} - b_t), 0, 1)$ for
    $t < T$, read as $W e + c$.

    At $x = b_k$ the encoding is $k$ ones, so at the integer edges the output
    is $c + \sum_{t < k} W_{:, t}$, an embedding table written as cumulative
    increments; between edges it interpolates, and past $b_T$ it saturates.
    $W$ and $c$ are zero at construction, but `SubgraphVephormer.reset_parameters`
    draws them at the ``nn.Linear`` default before every seed, so a trained
    model starts from that draw, unlike the binned tables, which start at zero.
    The encoding is computed in float32 and cast to the map's dtype.
    """

    def __init__(self, edges: Sequence[float], width: int):
        super().__init__()
        bounds = torch.tensor(edges, dtype=torch.float32)
        if bounds.dim() != 1 or bounds.numel() < 2 or not bool((bounds.diff() > 0).all()):
            raise ValueError(f"the edges must increase strictly; got {list(edges)}.")
        self.register_buffer("low", bounds[:-1], persistent=False)
        self.register_buffer("span", bounds.diff(), persistent=False)
        self.linear = nn.Linear(bounds.numel() - 1, width)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def encode(self, x: Int[Tensor, " B"]) -> Float[Tensor, "B T"]:
        return ((x.to(self.low.dtype).unsqueeze(-1) - self.low) / self.span).clamp(0.0, 1.0)

    def forward(self, x: Int[Tensor, " B"]) -> Float[Tensor, "B H"]:
        return self.linear(self.encode(x).to(self.linear.weight.dtype))


@final
class RecencyThermometer(nn.Module):
    """A gap read through `ThermometerEncoding` over `RECENCY_EDGES`, and a
    learned vector of its own for a vertex with no record, zero at
    initialization."""

    def __init__(self, width: int):
        super().__init__()
        self.gap = ThermometerEncoding(RECENCY_EDGES, width)
        self.absent = nn.Parameter(torch.zeros(width))

    def forward(self, gap: Int[Tensor, " B"], present: Bool[Tensor, " B"]) -> Float[Tensor, "B H"]:
        read = self.gap(gap)
        return torch.where(present.unsqueeze(-1), read, self.absent.to(read.dtype))


RecencyReader = nn.Embedding | RecencyThermometer
"""What reads a vertex's recency: the binned table, `recency_bucket`'s rows,
or the thermometer."""


def read_recency(
    reader: RecencyReader, gap: Int[Tensor, " B"], present: Bool[Tensor, " B"]
) -> Float[Tensor, "B H"]:
    match reader:
        case nn.Embedding():
            return reader(recency_bucket(gap, present))
        case RecencyThermometer():
            return reader(gap, present)
        case _:
            assert_never(reader)


PairRecordReader = nn.Embedding | ThermometerEncoding
"""What reads a pair's record count: the binned table at
`PAIR_RECORD_BUCKETS`, or the thermometer over `PAIR_RECORD_EDGES`."""


def read_pair_records(reader: PairRecordReader, count: Int[Tensor, " B"]) -> Float[Tensor, "B H"]:
    match reader:
        case nn.Embedding():
            return reader(count.clamp(0, PAIR_RECORD_BUCKETS - 1))
        case ThermometerEncoding():
            return reader(count.clamp(min=0))
        case _:
            assert_never(reader)


def _pair_record_reader(encoding: ScalarEncodingName, width: int) -> PairRecordReader:
    match encoding:
        case "binned":
            table = nn.Embedding(PAIR_RECORD_BUCKETS, width)
            nn.init.zeros_(table.weight)
            return table
        case "thermometer":
            return ThermometerEncoding(PAIR_RECORD_EDGES, width)
        case _:
            assert_never(encoding)


def _recency_reader(encoding: ScalarEncodingName, width: int) -> RecencyReader:
    match encoding:
        case "binned":
            table = nn.Embedding(RECENCY_GAPS + 1, width)
            nn.init.zeros_(table.weight)
            return table
        case "thermometer":
            return RecencyThermometer(width)
        case _:
            assert_never(encoding)


def edge_history_state(
    records: Int[Tensor, "R 2"],
    years: Int[Tensor, " R"],
    weights: Int[Tensor, " R"],
    num_nodes: int,
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
) -> dict[str, Tensor]:
    """A graph's rows as `pair_history` reads them, and its edges' histories,
    `set_graph`'s entries.

    ``history_keys`` holds each row's unordered pair key, sorted by key and
    then by year, so a pair's rows are one run whose last row is its latest;
    ``history_gaps`` each row's years before the graph's last year, in that
    order; ``history_weights`` the prefix sums of the rows' weights, one
    longer. ``edge_history`` is `pair_history` at every entry of the CSR
    ``(crow, col)``, so a token standing for an edge gathers its pair's by the
    entry's position.

    Raises:
        ValueError: where there are no rows, or where the CSR holds an edge
            no row is of, so that the rows are not the graph's.
    """
    if records.size(0) == 0:
        raise ValueError("an edge history of a graph without rows.")
    keys = _pair_keys(records, num_nodes)
    years = years.to(torch.long)
    by_year = torch.argsort(years, stable=True)
    order = by_year[torch.argsort(keys[by_year], stable=True)]
    state = {
        "history_keys": keys[order],
        "history_gaps": years.max() - years[order],
        "history_weights": torch.cat(
            [torch.zeros(1, dtype=torch.long), weights.to(torch.long)[order].cumsum(0)]
        ),
    }
    rows = torch.repeat_interleave(torch.arange(crow.numel() - 1), crow.diff().cpu())
    entries = torch.stack([rows.to(col.device), col], dim=1).cpu()
    table = pair_history(
        state["history_keys"],
        state["history_gaps"],
        state["history_weights"],
        _pair_keys(entries, num_nodes),
        torch.zeros(entries.size(0), dtype=torch.bool),
    )
    if bool((table[:, 0] == 0).any()):
        raise ValueError(
            f"{int((table[:, 0] == 0).sum())} of the graph's {entries.size(0)} CSR entries are of "
            "a pair no row is of: the rows and the graph disagree."
        )
    return {**state, "edge_history": table}


def pair_history(
    keys: Int[Tensor, " R"],
    gaps: Int[Tensor, " R"],
    weight_sums: Int[Tensor, " R_plus_1"],
    query: Int[Tensor, " B"],
    withheld: Bool[Tensor, " B"],
) -> Int[Tensor, "B 3"]:
    """Each queried pair key's rows among `edge_history_state`'s: their count,
    their summed weight and the gap of the latest, the latest withheld where
    ``withheld`` says so.
    The gap of a pair without a row is meaningless."""
    low = torch.searchsorted(keys, query)
    high = torch.searchsorted(keys, query, right=True)
    high = high - (withheld & (high > low)).to(high.dtype)
    latest = gaps[(high - 1).clamp(min=0)]
    return torch.stack([high - low, weight_sums[high] - weight_sums[low], latest], dim=1)


PAIR_WEIGHT_EDGES: tuple[float, ...] = thermometer_edges(8, 256.0, 16)
r"""The edges for a pair's summed weight: 0 to 8, then geometric to 256, read
in $\log(1 + x)$ (`EdgeHistoryEncoding`).
On ogbl-collab's training rows no pair's sum exceeds 84."""


@final
class EdgeHistoryEncoding(nn.Module):
    r"""A pair's history -- its row count $c$, summed weight $s$ and the gap
    $g$ of its latest row -- read as one linear map of three thermometers,
    $W [e_c(c), e_s(\log(1 + s)), e_g(g)] + b$, the sum of a map of each.

    $e_c$ is over `PAIR_RECORD_EDGES`, $e_g$ over `RECENCY_EDGES` and $e_s$
    over the $\log(1 + \cdot)$ of `PAIR_WEIGHT_EDGES`, each
    $\operatorname{clamp}((x - b_t) / (b_{t+1} - b_t), 0, 1)$ as in
    `ThermometerEncoding`. A pair with no row reads a learned vector of its
    own, which starts at zero.
    $W$ and $b$ are zero at construction, but `SubgraphVephormer.reset_parameters`
    draws them at the ``nn.Linear`` default before every seed, so a trained
    model starts from that random draw rather than from the model without the
    reading.
    The whole reading is float32, whatever the autocast around it.
    """

    def __init__(self, width: int):
        super().__init__()
        parts = (
            torch.tensor(PAIR_RECORD_EDGES, dtype=torch.float32),
            torch.tensor(PAIR_WEIGHT_EDGES, dtype=torch.float32).log1p(),
            torch.tensor(RECENCY_EDGES, dtype=torch.float32),
        )
        self.register_buffer("low", torch.cat([b[:-1] for b in parts]), persistent=False)
        self.register_buffer("span", torch.cat([b.diff() for b in parts]), persistent=False)
        self.register_buffer(
            "scalar",
            torch.cat([torch.full((b.numel() - 1,), i) for i, b in enumerate(parts)]),
            persistent=False,
        )
        self.linear = nn.Linear(int(self.low.numel()), width)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.absent = nn.Parameter(torch.zeros(width))

    def encode(self, history: Int[Tensor, "B 3"]) -> Float[Tensor, "B T"]:
        count, weight, gap = history.to(torch.float32).unbind(1)
        scalars = torch.stack([count, weight.log1p(), gap], dim=1)
        return ((scalars[:, self.scalar] - self.low) / self.span).clamp(0.0, 1.0)

    def forward(self, history: Int[Tensor, "B 3"]) -> Float[Tensor, "B H"]:
        with torch.autocast(device_type=history.device.type, enabled=False):
            read = self.linear(self.encode(history))
            return torch.where((history[:, 0] > 0).unsqueeze(-1), read, self.absent)


_FIT_CHUNK: int = 2048
"""Queries per chunk of the standardization fit: one ball draw and one
endpoint pass at a time, the batch a training step takes on a large graph."""


def query_keys(
    edges: Int[Tensor, "B 2"], is_edge: Bool[Tensor, " B"], num_nodes: int
) -> Int[Tensor, " B"]:
    """One key per ordered query and its edge bit, ``(u n + v) 2 + is_edge``:
    what a held query row is found by."""
    return (edges[:, 0].long() * num_nodes + edges[:, 1].long()) * 2 + is_edge.long()


def queries_of_keys(
    keys: Int[Tensor, " Q"], num_nodes: int
) -> tuple[Int[Tensor, "Q 2"], Bool[Tensor, " Q"]]:
    """The queries and edge bits `query_keys` encodes."""
    pair = torch.div(keys, 2, rounding_mode="floor")
    edges = torch.stack(
        [torch.div(pair, num_nodes, rounding_mode="floor"), pair % num_nodes], dim=1
    )
    return edges, (keys % 2).bool()


@final
@dataclass(frozen=True)
class HeldQueryRows:
    """The query's own tokens' query-frame rows over a fixed set of queries,
    computed once on the graph ``graph`` names: ``rows[i]`` is the row at the
    query ``keys[i]`` encodes, the u token's v-class columns, the v token's,
    then the query edge token's e-class columns, each class present where its
    projection is."""

    graph: Tensor
    """The ``adj_col`` the rows were computed on; any other graph misses."""
    keys: Int[Tensor, " Q"]
    """Ascending and distinct (`query_keys`)."""
    rows: Float[Tensor, "Q W"]


_HISTORY_STATE: tuple[str, ...] = (
    "history_keys",
    "history_gaps",
    "history_weights",
    "edge_history",
)
"""The graph state `edge_history_state` builds, in its order."""


Encoder = AttributeGCN | AttributeSAGE | AttributeLightGCN | AttributeMPLPGCN | AttributeSIGN
EncoderSpec = (
    AttributeGCNSpec
    | AttributeSAGESpec
    | AttributeLightGCNSpec
    | AttributeMPLPGCNSpec
    | AttributeSIGNSpec
)
PairHead = (
    PairMLPHead
    | HadamardPairMLPHead
    | InnerProductPairHead
    | MPLPPairHead
    | NeoGNNPairHead
    | BUDDYPairHead
)
PairSpec = PairMLP | HadamardPairMLP | InnerProductPair | MPLPPair | NeoGNNPair | BUDDYPair


def _attribute_gcn(
    spec: EncoderSpec,
    input_dim: int,
    hidden_dim: int,
    pre_norm: NormKind,
    dropout: float,
    vertex_count: int,
) -> Encoder:
    """The attribute encoder a spec names."""
    match spec:
        case AttributeGCNSpec():
            return AttributeGCN(
                input_dim,
                hidden_dim,
                spec.layers,
                pre_norm,
                dropout,
                spec.batch_edges,
                weight_init=spec.weight_init,
            )
        case AttributeSAGESpec():
            return AttributeSAGE(
                input_dim,
                hidden_dim,
                spec.layers,
                pre_norm,
                dropout,
                spec.batch_edges,
                weight_init=spec.weight_init,
            )
        case AttributeLightGCNSpec():
            return AttributeLightGCN(
                input_dim,
                hidden_dim,
                steps=spec.steps,
                pre_norm=pre_norm,
                step_norm=spec.step_norm,
                attribute_rows=spec.attribute_rows,
                batch_edges=spec.batch_edges,
                dropout=dropout,
                weight_init=spec.weight_init,
            )
        case AttributeMPLPGCNSpec():
            return AttributeMPLPGCN(
                input_dim,
                hidden_dim,
                vertex_count=vertex_count,
                convolution=spec.convolution,
                layers=spec.layers,
                inputs=spec.inputs,
                input_dropout=spec.input_dropout,
                dropout=dropout,
                batch_edges=spec.batch_edges,
                weight_init=spec.weight_init,
            )
        case AttributeSIGNSpec():
            return AttributeSIGN(input_dim, spec.sign_k)
        case unreachable:
            assert_never(unreachable)


def _pair_head(
    spec: PairSpec,
    hidden_dim: int,
    activation: Activation,
    dropout: float,
    head_norm: NormKind,
    encoder: Encoder | None,
) -> PairHead:
    """The trunk-free scorer a spec names; BUDDY's maps the rows ``encoder`` propagates."""
    match spec:
        case PairMLP():
            return PairMLPHead(
                hidden_dim=hidden_dim,
                terms=spec.terms,
                hidden_layers=spec.hidden_layers,
                width=spec.width,
                activation=activation,
                dropout=dropout,
                norm=head_norm,
            )
        case HadamardPairMLP():
            return HadamardPairMLPHead(
                hidden_dim=hidden_dim,
                terms=spec.terms,
                hidden_layers=spec.hidden_layers,
                hidden_norm=spec.hidden_norm,
                product_residual=spec.product_residual,
                activation=activation,
                dropout=dropout,
            )
        case InnerProductPair():
            return InnerProductPairHead(hidden_dim=hidden_dim, query_edge=spec.query_edge)
        case MPLPPair():
            return MPLPPairHead(
                hidden_dim=hidden_dim,
                signature_dim=spec.signature_dim,
                hub_degree=None if spec.hub_degree == "none" else spec.hub_degree,
                node_weight=spec.node_weight,
                dropout=dropout,
                label_dropout=spec.label_dropout,
                batchnorm_affine=spec.batchnorm_affine,
                query_edge=spec.query_edge,
            )
        case NeoGNNPair():
            return NeoGNNPairHead(
                hidden_dim=hidden_dim,
                terms=spec.terms,
                hidden_layers=spec.hidden_layers,
                width=spec.width,
                activation=activation,
                dropout=dropout,
                adjacency=spec.adjacency,
                beta=spec.beta,
                edge_dim=spec.edge_dim,
                node_dim=spec.node_dim,
                score_dim=spec.score_dim,
                structure_dtype=spec.structure_dtype,
            )
        case BUDDYPair():
            assert isinstance(encoder, AttributeSIGN)
            return BUDDYPairHead(
                hidden_dim=hidden_dim,
                hops=spec.hops,
                num_perm=spec.num_perm,
                use_zero_one=spec.use_zero_one,
                floor=spec.floor,
                normalized_counts=spec.normalized_counts,
                resource_allocation=spec.resource_allocation,
                label_dropout=spec.label_dropout,
                feature_dropout=spec.feature_dropout,
                node_features=(
                    "none" if not spec.use_feature else "linear" if encoder.sign_k == 0 else "sign"
                ),
                attribute_dim=encoder.input_dim,
                sign_k=encoder.sign_k,
                sign_dropout=spec.sign_dropout,
                query_edge=spec.query_edge,
            )
        case unreachable:
            assert_never(unreachable)


@final
class SubgraphVephormer(nn.Module):
    """Transformer over a query's flat Levi ball with an optional
    message-passing step per layer.

    The tables and plans are present exactly for the rows the token set
    gathers: the vertex table at extent 6 and up, the edge table with the
    incident-edge plan under ``v+e``, the context-edge plan from extent 8.
    At extent 10 the ring's vertices read the vertex plan and the ring
    edges the context-edge plan, each with the incidence a ring vertex has,
    which is none. A set and a table that disagree fail here rather than at
    the first gather.
    """

    def __init__(
        self,
        *,
        v_dim: int,
        e_dim: int,
        vertex_table: Tensor | None,
        vertex_plan: TablePlan | None,
        edge_table: Tensor | None,
        edge_row: Tensor | None,
        incident_plan: TablePlan | None,
        context_edge_plan: TablePlan | None,
        hidden_dim: int,
        num_heads: int,
        layer_stack: str | None,
        blocks: Sequence[BlockSpec],
        dropout: float,
        activation: Literal["gelu", "relu", "silu"],
        block_norm: Literal["layer_norm", "rms_norm", "none"],
        ffn_type: Literal["plain", "gated"],
        ffn_dim_mult: float,
        use_residual: bool,
        head_norm: Literal["layer_norm", "rms_norm", "none"],
        context_token_set: ContextTokenSetName,
        extent: BallExtent,
        cap: Cap,
        signals: tuple[ContextSignal, ...],
        adj_crow: Tensor,
        adj_col: Tensor,
        degree: Tensor,
        canonical: Canonical,
        v_mean: Tensor | None = None,
        v_std: Tensor | None = None,
        v_log1p_mask: Tensor | None = None,
        e_mean: Tensor | None = None,
        e_std: Tensor | None = None,
        e_log1p_mask: Tensor | None = None,
        vertex_attributes: Tensor | None = None,
        attribute_projection: ProjectionKind = "linear",
        attribute_pre_norm: Literal["layer_norm", "rms_norm", "none"] = "layer_norm",
        attribute_degrees: Tensor | None = None,
        attribute_depth_width: int = 0,
        edge_lift_terms: tuple[EdgeLiftTerm, ...] | None = None,
        vertex_identity_count: int | None = None,
        probes: ProbesConfig | None = None,
        two_hop_dir: Path | None = None,
        two_hop_remote: RemoteStores | None = None,
        two_hop_placement: TwoHopPlacement = "exact",
        query_cells: QueryCellPlan | None = None,
        sketch_cells: SketchCellPlan | None = None,
        ring_cap: Cap | None = None,
        records: dict[str, Tensor | None] | None = None,
        read_pair_count: bool = False,
        read_recency: bool = False,
        read_context_recency: bool = False,
        pair_records_encoding: ScalarEncodingName = "binned",
        recency_encoding: ScalarEncodingName = "binned",
        withhold_own_rows: bool = True,
        read_edge_history: bool = False,
        cosine_attributes: Tensor | None = None,
        readout: ReadoutName = "query_edge",
        token_budget: TokenBudget | None = None,
        feature_graph: FeatureGraphName = "graph",
        local_cells: dict[TokenClass, tuple[tuple[LocalCell, ...], tuple[LocalCell, ...]]]
        | None = None,
        pair_mlp: PairSpec | None = None,
        attribute_gcn: EncoderSpec | None = None,
    ):
        super().__init__()
        if (pair_mlp is None) != (layer_stack is not None):
            raise ValueError(
                f"the pair scorer stands in for the trunk, present exactly without one; got "
                f"layer_stack={layer_stack!r} and {'a' if pair_mlp is not None else 'no'} pair_mlp."
            )
        if (readout == "endpoint_pair") != (token_budget is not None):
            raise ValueError(
                f"the endpoint-pair readout and the token budget come together; got "
                f"readout={readout!r}, token_budget={token_budget!r}."
            )
        if (feature_graph == "subgraph") != (local_cells is not None):
            raise ValueError(
                f"the subgraph's cells are planned exactly under feature_graph='subgraph'; got "
                f"feature_graph={feature_graph!r} with "
                f"{'a' if local_cells is not None else 'no'} plan."
            )
        self.readout: ReadoutName = readout
        self.token_budget = token_budget
        self.feature_graph: FeatureGraphName = feature_graph
        self.local_cells = local_cells
        local = feature_graph == "subgraph"
        self.hidden_dim = hidden_dim
        # The plan is the legend read out along the stack: one spec per
        # depth, so the forward never indexes the legend by name.
        self.plan, self.wanted_relations = _check_trunk(
            layer_stack, blocks, context_token_set, extent
        )
        self.context_token_set = context_token_set
        self.extent = extent
        self.cap = cap
        if (ring_cap is not None) != (extent >= 10):
            raise ValueError(
                f"the ring cap is present exactly at extent 10; got extent={extent}, "
                f"ring_cap={ring_cap!r}."
            )
        self.ring_cap = ring_cap
        self.signals = signals
        self.canonical = canonical
        # The graph, so the ball is drawn per batch rather than stored per
        # query: a ball held for ogbl-ppa's negative bundle would be gigabytes,
        # where the draw is a row expansion over the batch's degrees and costs
        # nothing beside the forward it feeds. Non-persistent, as the feature
        # buffer is -- static dataset content, not learned state.
        self.register_buffer("adj_crow", adj_crow, persistent=False)
        self.register_buffer("adj_col", adj_col, persistent=False)
        self.register_buffer("degree", degree, persistent=False)
        # The graph's records as `record_state` lays them out, and the
        # readers of what a query reads of them, zero at construction; the
        # thermometers' linear maps are drawn at random by the per-seed reset.
        records = records or {}
        self.withhold_own_rows = withhold_own_rows
        self.pair_record_emb: PairRecordReader | None = None
        self.recency_emb: RecencyReader | None = None
        for name in ("pair_records", "record_years", "vertex_years"):
            value = records.get(name)
            if value is None:
                setattr(self, name, None)
                continue
            self.register_buffer(name, value, persistent=False)
        dated = read_recency or read_context_recency
        if (read_pair_count or dated) != (self.pair_records is not None) or (
            dated != (self.vertex_years is not None)
        ):
            raise ValueError(
                f"records {sorted(k for k, v in records.items() if v is not None)} against "
                f"read_pair_count={read_pair_count}, read_recency={read_recency}, "
                f"read_context_recency={read_context_recency}: the records "
                "are present exactly where something reads them, and the years where recency does."
            )
        if read_pair_count:
            self.pair_record_emb = _pair_record_reader(pair_records_encoding, hidden_dim)
        if read_recency:
            self.recency_emb = _recency_reader(recency_encoding, hidden_dim)
        self.context_recency_emb: RecencyReader | None = None
        if read_context_recency:
            self.context_recency_emb = _recency_reader(recency_encoding, hidden_dim)
        # Each edge token's own pair's history, `edge_history_state`'s entries.
        for name in _HISTORY_STATE:
            value = records.get(name)
            if value is None:
                setattr(self, name, None)
                continue
            self.register_buffer(name, value, persistent=False)
        held = [name for name in _HISTORY_STATE if getattr(self, name) is not None]
        if held != ([*_HISTORY_STATE] if read_edge_history else []):
            raise ValueError(
                f"edge history {held} against read_edge_history={read_edge_history}: the "
                "histories are present exactly where the edge tokens read them."
            )
        if read_edge_history and readout != "query_edge":
            raise ValueError(
                f"the edge tokens read their history, and readout={readout!r} has no edge token."
            )
        self.edge_history_emb: EdgeHistoryEncoding | None = (
            EdgeHistoryEncoding(hidden_dim) if read_edge_history else None
        )
        # Unit attribute rows, whose inner product at the query endpoints the
        # query's edge token reads through `cosine_input`.
        self.cosine_input: nn.Linear | None = None
        if cosine_attributes is None:
            self.cosine_attributes = None
        else:
            self.register_buffer("cosine_attributes", cosine_attributes, persistent=False)
            self.cosine_input = nn.Linear(1, hidden_dim)
            nn.init.zeros_(self.cosine_input.weight)
            nn.init.zeros_(self.cosine_input.bias)
        # Its own generator, so redrawing the ball does not consume the global
        # stream and shift dropout or the negative draw between arms.
        self._draw: torch.Generator | None = None
        # Present only under a corrected smoothing; their presence is what says
        # the endpoint rows are smoothed and need re-reading on G^+.
        self.attribute_depth_width = attribute_depth_width
        if attribute_degrees is None:
            self.attribute_degrees = None
        else:
            self.register_buffer("attribute_degrees", attribute_degrees, persistent=False)
        self.v_input = TokenInputProjection(v_dim, hidden_dim, v_mean, v_std, v_log1p_mask)
        # No edge is a token under the endpoint-pair readout, and a projection
        # no forward reaches is one a data-parallel reducer waits on forever.
        self.e_input: TokenInputProjection | None = (
            None
            if readout == "endpoint_pair"
            else TokenInputProjection(e_dim, hidden_dim, e_mean, e_std, e_log1p_mask)
        )

        # A cap of 0 keeps no ball vertex, so no context token reads a table
        # and the driver plans none; tables handed in at that cap are held
        # and read as at any other cap, over an empty ball.
        tables_given = any(
            given is not None
            for given in (
                vertex_table,
                vertex_plan,
                edge_table,
                edge_row,
                incident_plan,
                context_edge_plan,
            )
        )
        self.context_rows = local or cap != 0 or tables_given
        """Whether the context tokens' rows are formed: everywhere but under a
        cap of 0 holding no table, which has no context token to form them for."""
        self.vertex_plan: TablePlan | None
        self.incident_plan: TablePlan | None
        self.context_edge_plan: TablePlan | None
        if not self.context_rows:
            # A reader no forward reaches is one a data-parallel reducer
            # waits on forever.
            if signals or read_context_recency:
                raise ValueError(
                    f"context_signals={list(signals)!r} and read_context_recency="
                    f"{read_context_recency} read context tokens, which a cap of 0 has none of."
                )
            self.vertex_table = None  # type: ignore[assignment]
            self.edge_table = None  # type: ignore[assignment]
            self.edge_row = None  # type: ignore[assignment]
            self.vertex_plan = None
            self.incident_plan = None
            self.context_edge_plan = None
        else:
            if extent >= 6 and not local:
                if vertex_table is None or vertex_plan is None:
                    raise ValueError(
                        f"extent {extent} gives the ball's vertices the V inventory; the vertex table and its plan are needed."
                    )
                if vertex_table.shape != (degree.size(0), v_dim) or vertex_plan.width != v_dim:
                    raise ValueError(
                        f"vertex table {tuple(vertex_table.shape)} and plan of width "
                        f"{vertex_plan.width} against v_dim={v_dim} over {degree.size(0)} vertices."
                    )
                self.register_buffer("vertex_table", vertex_table, persistent=False)
                self.vertex_plan = vertex_plan
            else:
                if vertex_table is not None or vertex_plan is not None:
                    raise ValueError(
                        f"a vertex table at extent {extent} under feature_graph={feature_graph!r} "
                        "has no reader."
                    )
                self.vertex_table = None  # type: ignore[assignment]
                self.vertex_plan = None

            match context_token_set:
                case "v":
                    if edge_table is not None or edge_row is not None or incident_plan is not None:
                        raise ValueError('an edge table under context_token_set="v" has no reader.')
                    self.edge_table = None  # type: ignore[assignment]
                    self.edge_row = None  # type: ignore[assignment]
                    self.incident_plan = None
                case "v+e" if local:
                    if edge_table is not None or edge_row is not None or incident_plan is not None:
                        raise ValueError(
                            "an edge table under feature_graph='subgraph' has no reader."
                        )
                    self.edge_table = None  # type: ignore[assignment]
                    self.edge_row = None  # type: ignore[assignment]
                    self.incident_plan = None
                case "v+e":
                    if edge_table is None or edge_row is None or incident_plan is None:
                        raise ValueError(
                            'context_token_set="v+e" gives the edges the E inventory, which '
                            "needs the edge table, its CSR index and the incident-edge plan."
                        )
                    if edge_table.size(1) != e_dim or incident_plan.width != e_dim:
                        raise ValueError(
                            f"edge table {tuple(edge_table.shape)} and plan of width "
                            f"{incident_plan.width} against e_dim={e_dim}."
                        )
                    if edge_row.size(0) != adj_col.size(0) or int(
                        edge_row.max()
                    ) >= edge_table.size(0):
                        raise ValueError(
                            f"edge_row ({edge_row.size(0)} entries, max {int(edge_row.max())}) "
                            f"does not index the edge table ({edge_table.size(0)} rows) from a CSR "
                            f"of {adj_col.size(0)} entries."
                        )
                    self.register_buffer("edge_table", edge_table, persistent=False)
                    self.register_buffer("edge_row", edge_row, persistent=False)
                    self.incident_plan = incident_plan
                case unreachable:
                    assert_never(unreachable)
            if (context_edge_plan is not None) != (
                extent >= 8 and context_token_set == "v+e" and not local
            ):
                raise ValueError(
                    "the context-edge plan is present exactly from extent 8 with edge tokens; got "
                    f"extent={extent}, context_token_set={context_token_set!r}, "
                    f"plan={'present' if context_edge_plan is not None else 'absent'}."
                )
            if context_edge_plan is not None and context_edge_plan.width != e_dim:
                raise ValueError(
                    f"context-edge plan of width {context_edge_plan.width} against e_dim={e_dim}."
                )
            self.context_edge_plan = context_edge_plan

        # What a context token is told about its place in the query is the
        # one input it has that an endpoint does not, so it gets a projection
        # of its own and is added on. The classes are two: a ball vertex is a
        # V-token and an edge an E-token, sharing the class embedding with the
        # endpoints and the query edge, since a class embedding of their own
        # would make the query's tokens a special case of their class.
        # Built only where there is something to tell -- every member has a
        # reader at every extent, the incident edges at extent 4 -- since a
        # parameter no forward reaches is one a data-parallel reducer waits on
        # forever.
        self.context_input: nn.Linear | None = (
            nn.Linear(signal_width(signals, extent >= 10), hidden_dim) if signals else None
        )
        self.type_emb = nn.Parameter(torch.zeros(2, hidden_dim))

        # The edge tokens' attribute input, formed from the endpoints' embeddings.
        self.e_attribute_lift: EdgeLift | None = None
        if edge_lift_terms is not None:
            if vertex_attributes is None:
                raise ValueError(
                    "edge_lift_terms given without vertex_attributes; the lift reads the "
                    "endpoints' attribute embeddings, so there is nothing to lift."
                )
            self.e_attribute_lift = EdgeLift(hidden_dim, edge_lift_terms)

        self.v_attribute_input: AttributeProjection | None = None
        self.attribute_gcn: Encoder | None = None
        # An endpoint token is its encoder row with or without the class
        # embedding and the walk projection before the scorer.
        self.endpoint_class = attribute_gcn is None or attribute_gcn.endpoint_class
        if not self.endpoint_class and v_dim != 0:
            raise ValueError(
                f"an endpoint token without its class is its encoder row alone, and {v_dim} "
                "walk columns would be read by nothing."
            )
        if attribute_gcn is not None and (
            vertex_attributes is None or attribute_degrees is not None
        ):
            raise ValueError(
                "the attribute GCN encodes the raw vertex attributes, so it needs them and no "
                "corrected smoothing."
            )
        if vertex_attributes is not None and attribute_gcn is not None:
            self.register_buffer("vertex_attributes", vertex_attributes, persistent=False)
            self.attribute_gcn = _attribute_gcn(
                attribute_gcn,
                vertex_attributes.size(1),
                hidden_dim,
                attribute_pre_norm,
                dropout,
                vertex_attributes.size(0),
            )
        elif vertex_attributes is not None:
            self.register_buffer("vertex_attributes", vertex_attributes, persistent=False)
            self.v_attribute_input = AttributeProjection(
                input_dim=vertex_attributes.size(1),
                hidden_dim=hidden_dim,
                kind=attribute_projection,
                pre_norm=attribute_pre_norm,
                ffn_type=ffn_type,
                mlp_activation=activation,
            )
        else:
            self.vertex_attributes = None  # type: ignore[assignment]
        # A learned identity per vertex (``model.reset_vertex_identity``), read
        # by the endpoints and by every ball vertex alike.
        self.vertex_identity = (
            None
            if vertex_identity_count is None
            else nn.Embedding(vertex_identity_count, hidden_dim)
        )
        if self.vertex_identity is not None:
            reset_vertex_identity(self.vertex_identity)

        self.blocks = nn.ModuleList(
            FlatPreNormTransformerBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=round(hidden_dim * ffn_dim_mult),
                norm=block_norm,
                ffn_type=ffn_type,
                activation=activation,
                dropout=dropout,
                use_residual=use_residual,
                mask=spec.mask,
            )
            for spec in self.plan
        )
        # One projection per block carrying a step, placed as PENCIL's is, keyed by
        # depth. Zero-initialised so the stack starts exactly at the model
        # without the step and the arms differ by what training does with it
        # rather than by where they started.
        self.mpnn_proj = nn.ModuleDict(
            {
                str(depth): nn.Linear(hidden_dim, hidden_dim)
                for depth, spec in enumerate(self.plan)
                if spec.mpnn is not None
            }
        )
        for proj in self.mpnn_proj.values():
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

        # The probe factors widen the reading blocks' attention and hold a
        # sketch propagated on the graph buffers above, which `set_graph`
        # drops with the graph.
        self.reader_ids = tuple(
            tuple(
                position
                if index == 0
                else len(self.plan)
                + sum(max(0, len(previous.kernel_readers) - 1) for previous in self.plan[:position])
                + index
                - 1
                for index, _ in enumerate(spec.kernel_readers)
            )
            for position, spec in enumerate(self.plan)
        )
        self.kernel_readers = {
            key: reader
            for spec, keys in zip(self.plan, self.reader_ids, strict=True)
            for key, reader in zip(keys, spec.kernel_readers, strict=True)
        }
        readers = {
            key: reader
            for key, reader in self.kernel_readers.items()
            if isinstance(reader, SupergraphWalkFactorsSpec)
        }
        if readers and probes is None:
            raise ValueError(f"readers at {sorted(readers)} need a probe sketch.")
        self.probes: ProbeFactors | None = (
            None if probes is None else ProbeFactors(probes, readers, num_heads)
        )
        relation_readers = {
            key: reader
            for key, reader in self.kernel_readers.items()
            if isinstance(reader, SubgraphWalkFactorsSpec)
        }
        self.relation_factors: TokenGraphWalkFactors | None = (
            TokenGraphWalkFactors(relation_readers, num_heads) if relation_readers else None
        )
        # The ball's own walks go through the framework the graph trunk uses,
        # one reader set per expanded layer, so a link block reads what a
        # graph block reads. The sources are constants of the batch and are
        # built once for the deepest selection any layer makes of them.
        self.walk_encodings = nn.ModuleList(
            EncodingReaders(spec.walk_groups, num_heads, hidden_dim) for spec in self.plan
        )
        self.walk_feature_groups = tuple(
            dict.fromkeys(
                features for encoding in self.walk_encodings for features in encoding.features
            )
        )
        self.walk_view_features = frozenset(
            features for encoding in self.walk_encodings for features in encoding.view_features
        )
        depths: dict[SourceKey, int] = {}
        for features in self.walk_feature_groups:
            for feature in features:
                depths[feature.source] = max(depths.get(feature.source, 0), feature.stop)
        self.walk_source_depths = depths
        self.sketch_cells = sketch_cells
        """The inventories' cells read through the sketch, one contraction of
        the corrected probe stack each, through their own projection per
        class."""
        if sketch_cells is not None and probes is None:
            raise ValueError("cells are read through the sketch, and no probes are given.")
        self.v_sketch_input: TokenInputProjection | None = None
        self.e_sketch_input: TokenInputProjection | None = None
        if sketch_cells is not None:
            if sketch_cells.width("v"):
                self.v_sketch_input = TokenInputProjection(sketch_cells.width("v"), hidden_dim)
            if sketch_cells.width("e"):
                self.e_sketch_input = TokenInputProjection(sketch_cells.width("e"), hidden_dim)
        self.query_cells = query_cells
        """The inventories' query-frame walk cells, evaluated per batch from
        the endpoint pass and read through their own projection per class,
        beside the table row's; the sum of two linear maps being one linear
        map over the concatenation."""
        self.v_query_input: TokenInputProjection | None = None
        self.e_query_input: TokenInputProjection | None = None
        if query_cells is not None:
            if query_cells.width("v"):
                self.v_query_input = TokenInputProjection(query_cells.width("v"), hidden_dim)
            if query_cells.width("e") and readout == "query_edge":
                self.e_query_input = TokenInputProjection(query_cells.width("e"), hidden_dim)
        if local_cells is not None:
            for token_class, width in (("v", v_dim), ("e", e_dim)):
                table, frame = local_cells[token_class]
                query_width = 0 if query_cells is None else query_cells.width(token_class)
                if (
                    sum(c.width for c in table) != width
                    or sum(c.width for c in frame) != query_width
                ):
                    raise ValueError(
                        f"the subgraph's {token_class!r} cells are {sum(c.width for c in table)} "
                        f"and {sum(c.width for c in frame)} wide against the projections' "
                        f"{width} and {query_width}."
                    )
        self.two_hop_dir = two_hop_dir
        self.two_hop_remote = two_hop_remote
        self.two_hop_placement: TwoHopPlacement = two_hop_placement
        """Where the rows of ``M^2`` are memoized by the graph's digest; ``None``
        builds them in memory, or in a temporary directory where they do not
        fit the device."""
        self._two_hop: dict[ProbeOperatorName, TwoHopRows] = {}
        self._left_graph: (
            tuple[
                Tensor | None,
                dict[ProbeOperatorName, TwoHopRows],
                dict[tuple[ProbeOperatorName, VectorName], Tensor],
            ]
            | None
        ) = None
        """The graph `set_graph` last replaced, by its ``adj_col``, with what was held for it."""
        self._held_rows: dict[str, HeldQueryRows] = {}
        """The query-frame rows of fixed query sets, by name (`hold_query_rows`)."""
        self._signal_tables: dict[tuple[ProbeOperatorName, VectorName], Tensor] = {}
        """The propagated global signals at every vertex, ``(n, K)`` per
        ``(operator, signal)``, the right factor of a carried column against a
        global signal; per graph, as the two-hop rows are."""
        # The endpoint pair reads [h_u + h_v, h_u * h_v], symmetric in the
        # endpoints and holding the Hadamard readout.
        readout_dim = hidden_dim if readout == "query_edge" else 2 * hidden_dim
        self.pair_head: PairHead | None = None
        self.head_norm: nn.Module | None = None
        self.head: nn.Linear | None = None
        if pair_mlp is not None:
            if readout != "query_edge":
                raise ValueError(
                    f"the pair scorer reads the query's tokens, not readout={readout!r}."
                )
            self.pair_head = _pair_head(
                pair_mlp, hidden_dim, activation, dropout, head_norm, self.attribute_gcn
            )
        else:
            self.head_norm = make_norm(head_norm, readout_dim)
            self.head = nn.Linear(readout_dim, 1)
        self.last_coverage: float = 1.0
        """Mean fraction of the full ball the last forward kept, for the log."""

    def graph_state(self) -> dict[str, Tensor | None]:
        """The buffers that are the graph: the CSR, the degrees, the tables
        and the edge-row index. What `set_graph` takes back."""
        return {
            name: getattr(self, name)
            for name in (
                "adj_crow",
                "adj_col",
                "degree",
                "vertex_table",
                "edge_table",
                "edge_row",
                "pair_records",
                "record_years",
                "vertex_years",
                *_HISTORY_STATE,
            )
        }

    def set_graph(self, state: dict[str, Tensor | None]) -> None:
        """Replace the graph the ball is drawn on and the tables it reads.

        For training under ``train.graph_dropout``: the driver hands in the
        thinned graph's CSR, degrees and tables for an epoch and the full
        graph's back before evaluation. A table absent here must be absent
        there -- the plans decide which tables exist, and they do not change
        with the graph -- so a mismatch raises rather than reading a stale
        table against a new CSR.
        """
        current = self.graph_state()
        for name, value in state.items():
            if (current[name] is None) != (value is None):
                raise ValueError(
                    f"set_graph: {name} is {'absent' if value is None else 'present'} where the model has it {'absent' if current[name] is None else 'present'}."
                )
            if value is not None:
                setattr(self, name, value.to(current[name].device))
        # What the model holds per graph was built on the graph just
        # replaced; a swap that hands the same tensors back keeps it. The
        # rows of ``M^2`` and the signal tables are read by the tables' carry
        # with or without probes, and read against another graph's degrees
        # they yield non-finite entries rather than an error.
        graph_changed = any(
            state[name] is not current[name] for name in ("adj_crow", "adj_col", "degree")
        )
        if not graph_changed:
            return
        if self.probes is not None:
            self.probes.forget()
        # The graph just left keeps its rows beside it, so an evaluation that
        # alternates between two graphs builds each one's once; the tensor is
        # held with them, so its identity cannot be reused by another graph.
        held = self._left_graph
        self._left_graph = (current["adj_col"], self._two_hop, self._signal_tables)
        returning = held is not None and held[0] is self.adj_col
        self._two_hop, self._signal_tables = (
            (held[1], held[2]) if held is not None and returning else ({}, {})
        )

    def _context_input(self) -> nn.Linear:
        """The signals' projection, at a token that reads one."""
        if self.context_input is None:
            raise RuntimeError("a context token reads signals the model built no projection for.")
        return self.context_input

    def _training_draw(self, device: torch.device) -> torch.Generator:
        """The ball draw's own generator, seeded from the global stream.

        Its own rather than the global one, so redrawing the ball does not
        consume draws the dropout and the negative sampler would otherwise
        have taken -- an arm with a cap and an arm without would then see
        different negatives, and the comparison would carry that difference
        along with the one it is testing.

        Seeded from the global stream at first use, which the driver has
        already seeded per seed, so the draws differ across seeds and
        reproduce within one. Rebuilt when the device changes, since a
        generator belongs to one.
        """
        if self._draw is None or self._draw.device != device:
            self._draw = torch.Generator(device=device)
            self._draw.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        return self._draw

    def reset_parameters(self) -> None:
        """Re-initialize to the construction-time distribution, per seed.

        Same two-pass ordering as the three-token model's, and for the same
        reason its docstring gives: ``nn.MultiheadAttention`` owns an
        ``out_proj`` that ``modules()`` yields after its parent, so the plain
        modules go first and MHA's own initializer has the last word on the
        tensors it owns.

        The attribute encoder's maps are then started as its ``weight_init``
        names, since the first pass leaves them at the ``nn.Linear`` default.

        The step's projections are zeroed afterwards rather than left at
        the ``nn.Linear`` default the first pass gave them. Their being zero is
        the property that makes the arm with the step start exactly where the
        arm without it starts, and a seed that reset them to random would put
        the comparison's two arms at different initializations from seed two
        onward -- visible only as variance.

        Every parameter outside a linear map, a norm and an attention is put
        back at its construction value, since a process training several
        seeds in turn would otherwise start each from the last one's trained
        values. A linear map zeroed at construction -- the thermometers', the
        edge history's, the cosine's, a gated reader's key -- is drawn here at
        the ``nn.Linear`` default like every other, so the trained model
        starts from that draw rather than from zero.
        """
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm, nn.RMSNorm)):
                m.reset_parameters()
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                m._reset_parameters()
        if self.attribute_gcn is not None:
            self.attribute_gcn.apply_weight_init()
        if isinstance(self.pair_head, (MPLPPairHead, NeoGNNPairHead, BUDDYPairHead)):
            self.pair_head.reset_parameters()
        with torch.no_grad():
            self.type_emb.zero_()
            for proj in self.mpnn_proj.values():
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
            for reader in (self.pair_record_emb, self.recency_emb, self.context_recency_emb):
                match reader:
                    case None:
                        pass  # the model does not read it
                    case nn.Embedding():
                        reader.weight.zero_()
                    case RecencyThermometer():
                        reader.absent.zero_()
                    case ThermometerEncoding():
                        pass  # a `nn.Linear` alone, which the first pass drew
                    case _:
                        assert_never(reader)
            if self.edge_history_emb is not None:
                self.edge_history_emb.absent.zero_()
        for m in self.modules():
            if isinstance(m, PairReader):
                m.reset_start()
        if self.vertex_identity is not None:
            reset_vertex_identity(self.vertex_identity)
        if self.probes is not None:
            self.probes.reset_parameters()
        if self.relation_factors is not None:
            self.relation_factors.reset_parameters()
        # Dropped so the next seed reseeds it from the reseeded global stream.
        self._draw = None

    def _token_endpoints(
        self, edges: Tensor, ball: Ball, layout: TokenLayout, starts: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Each token's two endpoint vertices, equal at a vertex token, and its
        query -- the one reading of the layout the probe rows are gathered by."""
        total = layout.total
        device = edges.device
        va = torch.zeros(total, dtype=torch.long, device=device)
        vb = torch.zeros(total, dtype=torch.long, device=device)
        query = torch.zeros(total, dtype=torch.long, device=device)
        n_queries = edges.size(0)
        which = torch.arange(n_queries, device=device)
        u, v = edges[:, 0], edges[:, 1]
        placed = [(layout.u_pos, (u, u)), (layout.v_pos, (v, v))]
        if layout.e_pos is not None:
            placed.append((layout.e_pos, (u, v)))
        for position, (a, b) in placed:
            va = va.index_put((starts + position,), a)
            vb = vb.index_put((starts + position,), b)
            query = query.index_put((starts + position,), which)
        if layout.context_token.numel():
            va = va.index_put((layout.context_token,), ball.vertex)
            vb = vb.index_put((layout.context_token,), ball.vertex)
            query = query.index_put((layout.context_token,), ball.query)
        if layout.incident_token.numel():
            inc_query = ball.query[layout.incident_context]
            endpoint = edges[inc_query, layout.incident_side]
            va = va.index_put((layout.incident_token,), endpoint)
            vb = vb.index_put((layout.incident_token,), ball.vertex[layout.incident_context])
            query = query.index_put((layout.incident_token,), inc_query)
        if layout.induced_token.numel():
            va = va.index_put((layout.induced_token,), ball.vertex[ball.pair_i])
            vb = vb.index_put((layout.induced_token,), ball.vertex[ball.pair_j])
            query = query.index_put((layout.induced_token,), ball.query[ball.pair_i])
        ring = ball.ring
        if ring is not None and layout.ring_token.numel():
            va = va.index_put((layout.ring_token,), ring.vertex)
            vb = vb.index_put((layout.ring_token,), ring.vertex)
            query = query.index_put((layout.ring_token,), ring.query)
        if ring is not None and layout.ring_edge_token.numel():
            va = va.index_put((layout.ring_edge_token,), ball.vertex[ring.edge_w])
            vb = vb.index_put((layout.ring_edge_token,), ring.vertex[ring.edge_x])
            query = query.index_put((layout.ring_edge_token,), ring.edge_query)
        return va, vb, query

    def pass_depths(self) -> dict[ProbeOperatorName, int]:
        """The endpoint passes a forward runs, one per operator, each to the
        deepest depth its consumers need: the sketch's correction on the
        sketch's operator, the query-frame cells on theirs."""
        depths: dict[ProbeOperatorName, int] = {}
        if self.feature_graph == "subgraph":
            return depths
        if self.probes is not None:
            depths[self.probes.cfg.operator] = self.probes.cfg.depth
        if self.query_cells is not None:
            for operator, depth in self.query_cells.depths.items():
                depths[operator] = max(depths.get(operator, 1), depth)
        for plan in (self.vertex_plan, self.incident_plan, self.context_edge_plan):
            if plan is None:
                continue
            for operator, depth in plan.carried_depths.items():
                depths[operator] = max(depths.get(operator, 1), depth)
        return depths

    @torch.compiler.disable
    def two_hop_rows(self, operator: ProbeOperatorName) -> TwoHopRows:
        """The rows of ``M^2`` on ``operator`` for the graph held, built or
        read at first use and kept until `set_graph` replaces the graph.
        Outside the compiled graph, being a build or a file read on a miss
        and a lookup otherwise."""
        if operator not in self._two_hop:
            store = (
                None
                if self.two_hop_dir is None
                else self.two_hop_dir / two_hop_digest(self.adj_crow, self.adj_col, operator)
            )
            self._two_hop[operator] = build_two_hop_rows(
                self.adj_crow,
                self.adj_col,
                self.degree,
                operator,
                self.degree.device,
                store,
                self.two_hop_remote,
                placement=self.two_hop_placement,
            )
        return self._two_hop[operator]

    def prepare_two_hop(self) -> None:
        """Build or read the rows now rather than at the first forward: the
        driver's call under the main process first, so one process writes
        the store and the rest read it. Nothing without a pass to run."""
        for operator in self.pass_depths():
            self.two_hop_rows(operator)
        self.signal_tables()

    @torch.compiler.disable
    def signal_tables(self) -> dict[tuple[ProbeOperatorName, VectorName], Tensor]:
        """The signal tables the plans' carried columns read, built at first
        use for the graph held and dropped with it."""
        depths = self.pass_depths()
        for plan in (self.vertex_plan, self.incident_plan, self.context_edge_plan):
            if plan is None:
                continue
            for key in plan.signal_tables:
                if key not in self._signal_tables:
                    operator, signal = key
                    self._signal_tables[key] = propagate_signal(
                        self.adj_crow, self.adj_col, self.degree, operator, signal, depths[operator]
                    )
        return self._signal_tables

    @torch.compiler.disable
    def endpoint_passes(
        self, edges: Tensor, va: Tensor, vb: Tensor, query: Tensor
    ) -> dict[ProbeOperatorName, EndpointPass]:
        """This forward's passes, one per operator, in fp32."""
        with torch.autocast(device_type=edges.device.type, enabled=False):
            return {
                operator: run_endpoint_pass(
                    edges,
                    va,
                    vb,
                    query,
                    self.adj_crow,
                    self.adj_col,
                    self.degree,
                    operator,
                    depth,
                    self.two_hop_rows(operator),
                )
                for operator, depth in self.pass_depths().items()
            }

    def _query_columns(
        self,
        passes: dict[ProbeOperatorName, EndpointPass],
        factors: dict[ProbeOperatorName, EditFactors],
        query: Tensor,
    ) -> dict[ProbeOperatorName, Tensor]:
        """Every token's carried entries per operator, ``(T, K, 2)``, the
        entries on the canonical graph the query-frame cells read."""
        with torch.autocast(device_type=query.device.type, enabled=False):
            return {
                operator: carry_entries(computed, factors[operator], query)
                for operator, computed in passes.items()
            }

    def _query_cell_rows(
        self, carried: dict[ProbeOperatorName, Tensor], token_class: TokenClass, index: Tensor
    ) -> Tensor:
        """The class's query-frame columns at the tokens ``index`` names, in
        the inventory's order, before standardization."""
        assert self.query_cells is not None
        n = self.degree.numel()
        return torch.cat(
            [
                query_cell_columns(carried[cell.operator][index], cell, n)
                for cell in self.query_cells.cells(token_class)
            ],
            dim=1,
        )

    def _class_tokens(self, layout: TokenLayout, starts: Tensor) -> tuple[Tensor, Tensor]:
        """The V-class and the E-class token indices of the batch."""
        v_index = torch.cat(
            [starts + layout.u_pos, starts + layout.v_pos, layout.context_token, layout.ring_token]
        )
        query_edge = [] if layout.e_pos is None else [starts + layout.e_pos]
        e_index = torch.cat(
            [*query_edge, layout.incident_token, layout.induced_token, layout.ring_edge_token]
        )
        return v_index, e_index

    def _draw_tokens(
        self, edges: Tensor, is_edge: Tensor, generator: torch.Generator | None
    ) -> tuple[Ball, TokenLayout]:
        """The batch's ball and its token layout: under a token budget the
        vertex-only set, held to the reference set's count query by query."""
        n_nodes = self.degree.size(0)
        budget = (
            None
            if self.token_budget is None
            else reference_token_count(
                edges,
                self.adj_crow,
                self.adj_col,
                n_nodes,
                self.token_budget.extent,
                self.token_budget.context_cap,
            )
            - VERTEX_QUERY_TOKENS
        )
        ball = sample_ball(
            edges,
            self.adj_crow,
            self.adj_col,
            n_nodes,
            self.cap,
            generator,
            ring_cap=self.ring_cap,
            budget=budget,
        )
        layout = assemble_tokens(
            ball,
            self.extent,
            self.context_token_set == "v+e",
            edges.size(0),
            canonical_edge_present(is_edge, self.canonical),
            self.wanted_relations,
            query_edge_token=self.readout == "query_edge",
        )
        return ball, layout

    def _local_rows(
        self, edges: Tensor, is_edge: Tensor, ball: Ball, layout: TokenLayout
    ) -> dict[tuple[TokenClass, Literal["table", "query"]], Tensor]:
        """Every token's cells on its query's subgraph, one ``(total, width)``
        block per class and frame, zero at the tokens of the other class."""
        assert self.local_cells is not None
        vertex_only = self.readout == "endpoint_pair"
        graph = local_graph(
            ball,
            canonical_edge_present(is_edge, self.canonical),
            induced=vertex_only or self.extent >= 8,
            ring=vertex_only,
            crow=self.adj_crow,
            col=self.adj_col,
            n_nodes=self.degree.size(0),
        )
        a, b, query = token_locals(ball, layout, graph)
        starts = layout.offsets[:-1]
        v_index, e_index = self._class_tokens(layout, starts)
        rows: dict[tuple[TokenClass, Literal["table", "query"]], Tensor] = {}
        for token_class, index in (("v", v_index), ("e", e_index)):
            for frame, cells in zip(("table", "query"), self.local_cells[token_class], strict=True):
                width = sum(cell.width for cell in cells)
                block = torch.zeros(layout.total, width, dtype=torch.float32, device=edges.device)
                if width and index.numel():
                    block[index] = evaluate_local_cells(
                        graph, a[index], b[index], query[index], cells
                    )
                rows[(token_class, frame)] = block
        return rows

    @torch.no_grad()
    def fit_standardization(self, edges: Tensor, is_edge: Tensor) -> list[str]:
        """Fit the standardization buffers of the cells the model evaluates
        per batch, the query-frame cells and the sketched ones, on a sample
        of queries at evaluation's deterministic draw and sketch: per cell,
        ``zscore`` takes the sample's mean and deviation,
        ``signed_log1p_zscore`` the same after the signed log, ``identity``
        nothing. The sample goes through in chunks of `_FIT_CHUNK` queries,
        each a ball draw and a pass, with the moments accumulated in
        float64; on ogbl-ppa the whole sample at once is a hundred thousand
        balls. Returns one summary per block, for the log."""
        partitions: list[
            tuple[
                Literal["query", "sketch", "table"],
                TokenClass,
                TokenInputProjection | None,
                tuple[QueryCell, ...] | tuple[SketchCell, ...] | tuple[LocalCell, ...],
            ]
        ] = []
        if self.local_cells is not None:
            # Every cell is the subgraph's, the table frame's included, whose
            # statistics the bundle's graph does not have.
            for token_class, table, query_projection in (
                ("v", self.v_input, self.v_query_input),
                ("e", self.e_input, self.e_query_input),
            ):
                table_cells, query_cells = self.local_cells[token_class]
                partitions.append(("table", token_class, table, table_cells))
                partitions.append(("query", token_class, query_projection, query_cells))
        elif self.query_cells is not None:
            partitions.append(("query", "v", self.v_query_input, self.query_cells.cells("v")))
            partitions.append(("query", "e", self.e_query_input, self.query_cells.cells("e")))
        if self.sketch_cells is not None:
            partitions.append(("sketch", "v", self.v_sketch_input, self.sketch_cells.cells("v")))
            partitions.append(("sketch", "e", self.e_sketch_input, self.sketch_cells.cells("e")))
        partitions = [p for p in partitions if p[2] is not None]
        if not partitions:
            raise RuntimeError("no per-batch cells are configured.")
        was_training = self.training
        self.eval()
        count = [0 for _ in partitions]
        total = [
            torch.zeros(projection.input_dim, dtype=torch.float64, device=edges.device)
            for _, _, projection, _ in partitions
            if projection is not None
        ]
        square = [torch.zeros_like(t) for t in total]

        def chunk_sums(lo: int, hi: int) -> list[tuple[int, Tensor, Tensor]]:
            sums: list[tuple[int, Tensor, Tensor]] = [(0, t, t) for t in total]
            chunk = edges[lo:hi]
            chunk_is_edge = is_edge[lo:hi]
            delta = canonical_delta(chunk_is_edge, self.canonical)
            ball, layout = self._draw_tokens(chunk, chunk_is_edge, None)
            starts = layout.offsets[:-1]
            if self.local_cells is not None:
                local = self._local_rows(chunk, chunk_is_edge, ball, layout)
                v_index, e_index = self._class_tokens(layout, starts)
                for slot, (partition, token_class, _, _) in enumerate(partitions):
                    assert partition != "sketch"
                    index = v_index if token_class == "v" else e_index
                    rows64 = local[(token_class, partition)][index].to(torch.float64)
                    sums[slot] = (rows64.size(0), rows64.sum(dim=0), (rows64 * rows64).sum(dim=0))
                return sums
            va, vb, query = self._token_endpoints(chunk, ball, layout, starts)
            passes = self.endpoint_passes(chunk, va, vb, query)
            chunk_factors = {
                operator: edit_factors(computed, chunk, delta, self.degree)
                for operator, computed in passes.items()
            }
            carried = (
                self._query_columns(passes, chunk_factors, query)
                if self.query_cells is not None
                else {}
            )
            state = (
                self.probe_state(chunk, delta, va, vb, query, passes[self.probes.cfg.operator])
                if self.probes is not None and self.sketch_cells is not None
                else None
            )
            v_index, e_index = self._class_tokens(layout, starts)
            for slot, (partition, token_class, _, cells) in enumerate(partitions):
                index = v_index if token_class == "v" else e_index
                match partition:
                    case "query":
                        rows = self._query_cell_rows(carried, token_class, index)
                    case "table":
                        raise RuntimeError("the table frame is fitted on the subgraph alone.")
                    case "sketch":
                        assert state is not None and self.probes is not None
                        assert all(isinstance(cell, SketchCell) for cell in cells)
                        rows = self.probes.sketch_cell_rows(
                            state, cast(tuple[SketchCell, ...], cells), chunk, self.degree.numel()
                        )[index]
                    case unreachable:
                        assert_never(unreachable)
                offset = 0
                for cell in cells:
                    cols = slice(offset, offset + cell.width)
                    offset += cell.width
                    if cell.standardize == "signed_log1p_zscore":
                        block = rows[:, cols]
                        rows[:, cols] = torch.sign(block) * torch.log1p(block.abs())
                rows64 = rows.to(torch.float64)
                sums[slot] = (rows64.size(0), rows64.sum(dim=0), (rows64 * rows64).sum(dim=0))
            return sums

        # A chunk that runs the device out of memory is split in two and both
        # halves retried: the draw is the deterministic top of the ball by mass
        # (no generator), so a split changes only the order of a float64 sum,
        # and a chunk's sums are added only once all of it has gone through.
        pending = [
            (lo, min(lo + _FIT_CHUNK, edges.size(0))) for lo in range(0, edges.size(0), _FIT_CHUNK)
        ][::-1]
        while pending:
            lo, hi = pending.pop()
            try:
                sums = chunk_sums(lo, hi)
            except torch.OutOfMemoryError:
                if hi - lo == 1:
                    raise
                torch.cuda.empty_cache()
                mid = (lo + hi) // 2
                logger.warning(
                    f"Standardization fit: {hi - lo} queries ran the device out of memory; "
                    f"split into {mid - lo} and {hi - mid}"
                )
                pending.extend([(mid, hi), (lo, mid)])
                continue
            for slot, (rows, row_sum, row_square) in enumerate(sums):
                count[slot] += rows
                total[slot] += row_sum
                square[slot] += row_square
        summaries: list[str] = []
        for slot, (partition, token_class, projection, cells) in enumerate(partitions):
            assert projection is not None
            n = count[slot]
            mean_all = total[slot] / n
            variance = (square[slot] / n - mean_all * mean_all).clamp_min(0.0)
            std_all = (variance * n / max(n - 1, 1)).sqrt()
            offset = 0
            for cell in cells:
                cols = slice(offset, offset + cell.width)
                offset += cell.width
                match cell.standardize:
                    case "identity":
                        summaries.append(f"{partition}/{token_class}:{cell.label}=identity")
                        continue
                    case "signed_log1p_zscore":
                        projection.log1p_mask[cols] = 1.0
                    case "zscore":
                        pass
                    case unreachable:
                        assert_never(unreachable)
                mu = mean_all[cols].to(torch.float32)
                sigma = std_all[cols].to(torch.float32).clamp_min(1e-6)
                projection.mean[cols] = mu
                projection.std[cols] = sigma
                summaries.append(
                    f"{partition}/{token_class}:{cell.label}={cell.standardize}"
                    f"[mu=[{mu.min().item():.2f}, {mu.max().item():.2f}], "
                    f"sigma=[{sigma.min().item():.2f}, {sigma.max().item():.2f}]]"
                )
            projection._refresh_standardize_active()
        self.train(was_training)
        return summaries

    def probe_state(
        self,
        edges: Tensor,
        delta: Tensor,
        va: Tensor,
        vb: Tensor,
        query: Tensor,
        computed: EndpointPass,
    ) -> ProbeState:
        """This forward's reading of the sketch, in fp32 whatever the autocast
        around the forward: the held stack where the mode and the cadence
        keep one, gathered at the tokens and edited per query through the
        pass ``computed`` on the probes' operator."""
        if self.probes is None:
            raise RuntimeError("no probe factors are configured.")
        with torch.autocast(device_type=edges.device.type, enabled=False):
            stack = self.probes.probe_stack(
                self.adj_crow, self.adj_col, self.degree, edges.device, self.training
            )
            return self.probes.prepare(
                stack,
                self.two_hop_rows(self.probes.cfg.operator),
                edges,
                delta,
                va,
                vb,
                query,
                self.adj_crow,
                self.adj_col,
                self.degree,
                computed=truncate_pass(computed, self.probes.cfg.depth),
            )

    def _read_records(
        self,
        edges: Int[Tensor, "B 2"],
        is_edge: Bool[Tensor, " B"],
        x_e: Tensor | None,
        x_u: Tensor,
        x_v: Tensor,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        """Add what the query's tokens read of the graph's records.

        Without a query-edge token the pair's count, a fact of the pair, goes to
        both endpoints alike.

        A training query is a record of the graph it reads, a positive its
        own row, which is withheld (unless ``withhold_own_rows`` is off, where
        the training positives are rows the training graph does not hold): from its pair's count, and from an
        endpoint's recency where it is the endpoint's one row of its last
        year -- the pair's latest row standing for the query's own where the
        pair has several. A held-out query is no record of its graph. The
        ball's draw keys the same distinction on the mode.
        """
        assert self.pair_records is not None
        n = self.degree.size(0)
        own = is_edge if self.training and self.withhold_own_rows else torch.zeros_like(is_edge)
        count = count_pair_records(self.pair_records, edges, n)
        if self.pair_record_emb is not None:
            withheld = count - own.to(count.dtype)
            read = read_pair_records(self.pair_record_emb, withheld)
            if x_e is None:
                x_u, x_v = x_u + read, x_v + read
            else:
                x_e = x_e + read
        if self.recency_emb is not None:
            assert self.record_years is not None and self.vertex_years is not None
            latest = torch.searchsorted(self.pair_records, _pair_keys(edges, n), right=True) - 1
            pair_year = self.record_years[latest.clamp(min=0)]
            withheld_year = torch.where(own & (count > 0), pair_year, torch.zeros_like(pair_year))
            end_year = self.vertex_years[:, 0].max()
            x_u = x_u + read_recency(
                self.recency_emb,
                *endpoint_gap(self.vertex_years, edges[:, 0], withheld_year, end_year),
            )
            x_v = x_v + read_recency(
                self.recency_emb,
                *endpoint_gap(self.vertex_years, edges[:, 1], withheld_year, end_year),
            )
        return x_e, x_u, x_v

    def edge_token_history(
        self,
        edges: Int[Tensor, "B 2"],
        is_edge: Bool[Tensor, " B"],
        ball: Ball,
        layout: TokenLayout,
    ) -> tuple[Int[Tensor, " T"], Int[Tensor, "T 3"]]:
        """Every edge token of the layout and its own pair's `pair_history`.

        The query's edge token reads its pair's rows, a training positive's
        own row withheld as `_read_records` withholds it from the count, the
        pair's latest row standing for it. A context edge token gathers its
        edge's from the graph's table by the CSR position the draw recorded,
        with nothing withheld, since the ball holds no edge of the query's
        own pair.
        """
        assert layout.e_pos is not None and self.edge_history is not None
        assert self.history_keys is not None and self.history_gaps is not None
        assert self.history_weights is not None
        own = is_edge if self.training and self.withhold_own_rows else torch.zeros_like(is_edge)
        query = pair_history(
            self.history_keys,
            self.history_gaps,
            self.history_weights,
            _pair_keys(edges, self.degree.size(0)),
            own,
        )
        tokens = [layout.offsets[:-1] + layout.e_pos]
        positions: list[Tensor] = []
        if self.context_token_set == "v+e":
            tokens.append(layout.incident_token)
            positions.append(ball.position[layout.incident_context, layout.incident_side])
            if self.extent >= 8:
                tokens.append(layout.induced_token)
                positions.append(ball.pair_position)
            if ball.ring is not None:
                tokens.append(layout.ring_edge_token)
                positions.append(ball.ring.edge_position)
        context = self.edge_history[torch.cat(positions)] if positions else query[:0]
        return torch.cat(tokens), torch.cat([query, context])

    def _context_recency(self, vertex: Int[Tensor, " C"]) -> Tensor | None:
        """What a context token standing for or reaching ``vertex`` reads of its
        recency, where the model reads it. Nothing is withheld: the query's own
        row joins the query's endpoints, which no context token stands for."""
        if self.context_recency_emb is None:
            return None
        assert self.vertex_years is not None
        none = torch.zeros_like(vertex)
        end_year = self.vertex_years[:, 0].max()
        return read_recency(
            self.context_recency_emb, *endpoint_gap(self.vertex_years, vertex, none, end_year)
        )

    def _encode_attributes(
        self, edges: Int[Tensor, "B 2"], is_edge: Bool[Tensor, " B"]
    ) -> Float[Tensor, "N H"] | None:
        """Every vertex's GCN embedding, or ``None`` where the projection reads
        the attributes; the encoder is told the batch's pairs the graph holds."""
        gcn = self.attribute_gcn
        if gcn is None:
            return None
        held = torch.where(is_edge.unsqueeze(-1), edges, -1)
        return gcn(self.vertex_attributes, self.adj_crow, self.adj_col, held)

    def _attribute_embedding(self, vertex: Tensor, encoded: Tensor | None) -> Tensor:
        """The attribute embedding of the vertices named, the GCN's row where it
        encodes them and the projection's otherwise."""
        if encoded is not None:
            return encoded[vertex]
        assert self.v_attribute_input is not None
        return self.v_attribute_input(self.vertex_attributes[vertex])

    def _inner_product_head(self) -> InnerProductPairHead:
        """The graph autoencoder's decoder, the one scorer whose score over every pair is a
        matrix product of the vertices' rows, read with no trunk and from a GCN over the
        whole graph."""
        if not isinstance(self.pair_head, InnerProductPairHead) or len(self.blocks):
            raise RuntimeError("only the inner product with no trunk scores every pair at once.")
        if not isinstance(self.attribute_gcn, AttributeGCN) or self.attribute_gcn.batch_edges != (
            "kept"
        ):
            raise RuntimeError("every pair's score reads a GCN over the whole graph held.")
        return self.pair_head

    def vertex_rows(self) -> Float[Tensor, "N H"]:
        r"""Every vertex's GCN row $z$ over the graph held, in float32: the rows the inner
        product reads at every query, $s_{uv} = \langle z_u, z_v \rangle$ plus the query
        edge's term, which `query_edge_cells` and `query_edge_affine` give."""
        self._inner_product_head()
        gcn = self.attribute_gcn
        assert gcn is not None
        nothing_held = self.adj_col.new_full((1, 2), -1)
        return gcn(self.vertex_attributes, self.adj_crow, self.adj_col, nothing_held).float()

    def _check_query_edge_cells_alone(self) -> TokenInputProjection:
        """The projection of the query edge's query-frame cells, where nothing else the
        forward adds reaches the query edge's token but its class constants."""
        head = self._inner_product_head()
        if head.edge is None:
            raise RuntimeError("the inner product reads no query edge here.")
        others = {
            "a table row": self.e_input is None or self.e_input.input_dim != 0,
            "the pair's records": self.pair_records is not None,
            "the attributes' cosine": self.cosine_input is not None,
            "the attribute lift": self.e_attribute_lift is not None,
            "the edge history": self.edge_history_emb is not None,
            "a sketch": self.sketch_cells is not None,
            "the subgraph's cells": self.local_cells is not None,
        }
        read = [name for name, present in others.items() if present]
        if read or self.e_query_input is None:
            raise RuntimeError(
                "the query edge's term over every pair is an affine map of its query-frame "
                f"cells alone, and its token also reads {read or 'no query-frame cell'}."
            )
        return self.e_query_input

    @torch.no_grad()
    def query_edge_cells(
        self, edges: Int[Tensor, "B 2"], is_edge: Bool[Tensor, " B"]
    ) -> Float[Tensor, "B W"]:
        """The query edge token's query-frame cells at each query, standardized as its
        projection reads them, on the canonical the forward carries them onto: what
        `fit_standardization` evaluates, at evaluation's draw."""
        projection = self._check_query_edge_cells_alone()
        delta = canonical_delta(is_edge, self.canonical)
        ball, layout = self._draw_tokens(edges, is_edge, None)
        assert layout.e_pos is not None
        starts = layout.offsets[:-1]
        va, vb, query = self._token_endpoints(edges, ball, layout, starts)
        passes = self.endpoint_passes(edges, va, vb, query)
        with torch.autocast(device_type=edges.device.type, enabled=False):
            factors = {
                operator: edit_factors(computed, edges, delta, self.degree)
                for operator, computed in passes.items()
            }
            carried = self._query_columns(passes, factors, query)
            rows = self._query_cell_rows(carried, "e", starts + layout.e_pos)
            return projection.standardize(rows.float())

    def query_edge_affine(self) -> tuple[Float[Tensor, " W"], Float[Tensor, ""]]:
        r"""The inner product's query-edge term $w^\top h_e + b$ as the affine map
        $a^\top c + a_0$ of the standardized cells $c$ `query_edge_cells` gives, the token
        being $h_e = W_q c + b_q + b_e + t_E$, its cells' projection, its table projection's
        bias over no column and its class row; in float32, differentiable in every one."""
        projection = self._check_query_edge_cells_alone()
        head = self._inner_product_head()
        assert head.edge is not None and self.e_input is not None
        weight = head.edge.weight.float().squeeze(0)
        constant = (
            projection.linear.bias + self.e_input.linear.bias + self.type_emb[_E_CLASS]
        ).float()
        return projection.linear.weight.float().t() @ weight, weight @ constant + head.edge.bias[0]

    def query_rows_alone(self) -> bool:
        """Whether the endpoint pass feeds nothing but the query's own tokens'
        query-frame cells: an empty ball (a cap of 0, no ring, no budget), no
        probe or sketch, no carried table column and the cells read on the
        graph. A query's rows are then a function of the graph, the query and
        its edge bit alone -- no parameter, no draw, no standardization, which
        the projection applies after -- so they may be computed once per query
        set and held (`hold_query_rows`)."""
        return (
            self.query_cells is not None
            and self.feature_graph == "graph"
            and self.cap == 0
            and self.ring_cap is None
            and self.token_budget is None
            and self.probes is None
            and self.sketch_cells is None
            and all(
                plan is None or not plan.carried_depths
                for plan in (self.vertex_plan, self.incident_plan, self.context_edge_plan)
            )
        )

    def query_row_width(self) -> int:
        """The width of a held row: twice the v-class query cells where a
        projection reads them, and the e-class ones where one reads them."""
        assert self.query_cells is not None
        v = 2 * self.query_cells.width("v") if self.v_query_input is not None else 0
        e = self.query_cells.width("e") if self.e_query_input is not None else 0
        return v + e

    @torch.no_grad()
    def query_token_rows(
        self, edges: Int[Tensor, "B 2"], is_edge: Bool[Tensor, " B"]
    ) -> Float[Tensor, "B W"]:
        """The query's own tokens' query-frame rows at each query, before
        standardization, as a forward computes them: the rows `HeldQueryRows`
        holds. Only where `query_rows_alone`."""
        if not self.query_rows_alone():
            raise RuntimeError("the endpoint pass feeds more than the query's own tokens here.")
        delta = canonical_delta(is_edge, self.canonical)
        ball, layout = self._draw_tokens(edges, is_edge, None)
        starts = layout.offsets[:-1]
        va, vb, query = self._token_endpoints(edges, ball, layout, starts)
        passes = self.endpoint_passes(edges, va, vb, query)
        with torch.autocast(device_type=edges.device.type, enabled=False):
            factors = {
                operator: edit_factors(computed, edges, delta, self.degree)
                for operator, computed in passes.items()
            }
            carried = self._query_columns(passes, factors, query)
            parts: list[Tensor] = []
            if self.v_query_input is not None:
                parts.append(self._query_cell_rows(carried, "v", starts + layout.u_pos))
                parts.append(self._query_cell_rows(carried, "v", starts + layout.v_pos))
            if self.e_query_input is not None:
                assert layout.e_pos is not None
                parts.append(self._query_cell_rows(carried, "e", starts + layout.e_pos))
            return torch.cat(parts, dim=1)

    def hold_query_rows(self, name: str, held: HeldQueryRows) -> None:
        """Hold the rows of one fixed query set under ``name``, replacing what
        that name held; a forward whose every query some held set on the
        current graph names reads them in place of the endpoint pass, and any
        other forward runs the pass."""
        if not self.query_rows_alone():
            raise RuntimeError("the endpoint pass feeds more than the query's own tokens here.")
        if held.rows.size(1) != self.query_row_width():
            raise ValueError(
                f"held rows are {held.rows.size(1)} wide where the model reads "
                f"{self.query_row_width()}."
            )
        self._held_rows[name] = held

    def release_query_rows(self, name: str) -> None:
        self._held_rows.pop(name, None)

    @torch.compiler.disable
    def _held_query_rows(
        self, edges: Int[Tensor, "B 2"], is_edge: Bool[Tensor, " B"]
    ) -> dict[TokenClass, Tensor] | None:
        """The batch's held rows per class, in `_class_tokens`' order, or
        ``None`` where some query is held on the current graph by no set."""
        if not self._held_rows or not edges.size(0):
            return None
        keys = query_keys(edges, is_edge, self.degree.numel())
        rows: Tensor | None = None
        found = torch.zeros_like(keys, dtype=torch.bool)
        for held in self._held_rows.values():
            if held.graph is not self.adj_col:
                continue
            at = torch.searchsorted(held.keys, keys).clamp_max(held.keys.numel() - 1)
            hit = (held.keys[at] == keys) & ~found
            gathered = held.rows[at]
            rows = gathered if rows is None else torch.where(hit[:, None], gathered, rows)
            found |= hit
        if rows is None or not bool(found.all()):
            return None
        assert self.query_cells is not None
        out: dict[TokenClass, Tensor] = {}
        v = self.query_cells.width("v") if self.v_query_input is not None else 0
        if v:
            out["v"] = torch.cat([rows[:, :v], rows[:, v : 2 * v]], dim=0)
        if self.e_query_input is not None:
            out["e"] = rows[:, 2 * v :]
        return out

    def forward(
        self,
        phi_u: Float[Tensor, "B Dv"],
        phi_v: Float[Tensor, "B Dv"],
        phi_e: Float[Tensor, "B De"],
        edges: Int[Tensor, "B 2"],
        is_edge: Bool[Tensor, " B"],
    ) -> Float[Tensor, "B ..."]:
        # Which vertices survive a ball larger than the cap is a weighted draw
        # during training and the top of the list at evaluation, so a query
        # is not shown the same cut every epoch and evaluation carries no
        # seed. The ball excludes the query's other endpoint, so a training
        # positive and a held-out query draw the same set.
        generator = self._training_draw(edges.device) if self.training else None
        n_queries = edges.size(0)
        # The query's signed edit, which every gathered row is corrected by;
        # the ball itself is drawn on G with the other endpoint excluded and
        # so is the same set on either canonical.
        delta = canonical_delta(is_edge, self.canonical)
        ball, layout = self._draw_tokens(edges, is_edge, generator)
        self.last_coverage = float(ball.coverage.mean()) if n_queries else 1.0
        starts = layout.offsets[:-1]
        # On the subgraph every token's cells are its query's subgraph's, the
        # query's own tokens' included, in place of the bundle's and the tables'.
        local = (
            None
            if self.feature_graph == "graph"
            else self._local_rows(edges, is_edge, ball, layout)
        )
        if local is not None:
            phi_u = local[("v", "table")][starts + layout.u_pos]
            phi_v = local[("v", "table")][starts + layout.v_pos]
            if layout.e_pos is not None:
                phi_e = local[("e", "table")][starts + layout.e_pos]

        x_u = (
            self.v_input(phi_u) + self.type_emb[_V_CLASS]
            if self.endpoint_class
            else phi_u.new_zeros(n_queries, self.hidden_dim)
        )
        x_v = (
            self.v_input(phi_v) + self.type_emb[_V_CLASS]
            if self.endpoint_class
            else phi_v.new_zeros(n_queries, self.hidden_dim)
        )
        x_e: Tensor | None = None
        if self.e_input is not None:
            x_e = self.e_input(phi_e) + self.type_emb[_E_CLASS]
        if self.pair_records is not None:
            x_e, x_u, x_v = self._read_records(edges, is_edge, x_e, x_u, x_v)
        if self.cosine_input is not None:
            assert self.cosine_attributes is not None and x_e is not None
            cosine = (
                self.cosine_attributes[edges[:, 0]] * self.cosine_attributes[edges[:, 1]]
            ).sum(-1, keepdim=True)
            x_e = x_e + self.cosine_input(cosine.to(x_e.dtype))
        a_u: Tensor | None = None
        a_v: Tensor | None = None
        # Every vertex's GCN embedding at once, gathered at the endpoints and
        # at the ball's vertices alike.
        encoded = self._encode_attributes(edges, is_edge)
        # BUDDY's rows are its propagated attributes, which its predictor alone maps.
        if encoded is not None and not isinstance(self.attribute_gcn, AttributeSIGN):
            a_u = encoded[edges[:, 0]].to(x_u.dtype)
            a_v = encoded[edges[:, 1]].to(x_u.dtype)
            x_u = x_u + a_u
            x_v = x_v + a_v
            if self.e_attribute_lift is not None:
                assert x_e is not None
                x_e = x_e + self.e_attribute_lift(a_u, a_v)
        if self.v_attribute_input is not None:
            raw_u = self.vertex_attributes[edges[:, 0]]
            raw_v = self.vertex_attributes[edges[:, 1]]
            if self.attribute_degrees is not None:
                # Only the two endpoint rows are corrected, and that is exact
                # rather than partial at the depths this pairing allows.
                # Adding (u, v) changes the degrees of u and v and nothing
                # else, so a ball vertex's own neighbourhood average is
                # untouched at depth 1; it would first move at depth 2, where
                # w's neighbours include an endpoint whose row has changed --
                # which is why the schema caps the window here.
                width = self.attribute_depth_width
                su = raw_u.view(-1, raw_u.size(1) // width, width)
                sv = raw_v.view(-1, raw_v.size(1) // width, width)
                du = self.attribute_degrees[edges[:, 0]]
                dv = self.attribute_degrees[edges[:, 1]]
                raw_u = lazy_plus_correction(su, sv, du, dv, is_edge).reshape(raw_u.shape)
                raw_v = lazy_plus_correction(sv, su, dv, du, is_edge).reshape(raw_v.shape)
            a_u = self.v_attribute_input(raw_u)
            a_v = self.v_attribute_input(raw_v)
            x_u = x_u + a_u
            x_v = x_v + a_v
            if self.e_attribute_lift is not None:
                assert x_e is not None
                x_e = x_e + self.e_attribute_lift(a_u, a_v)
        if self.vertex_identity is not None:
            x_u = x_u + self.vertex_identity(edges[:, 0])
            x_v = x_v + self.vertex_identity(edges[:, 1])

        x = torch.zeros(layout.total, self.hidden_dim, dtype=x_u.dtype, device=x_u.device)
        if x_e is not None:
            assert layout.e_pos is not None
            x = x.index_put((starts + layout.e_pos,), x_e)
        x = x.index_put((starts + layout.u_pos,), x_u)
        x = x.index_put((starts + layout.v_pos,), x_v)

        # The endpoint passes, one per operator, ahead of everything that
        # reads them: the tables' carried columns, the query cells, the sketch.
        # Where every query's rows are held, the pass has no other reader.
        held = None if local is not None else self._held_query_rows(edges, is_edge)
        depths = self.pass_depths() if held is None else {}
        passes: dict[ProbeOperatorName, EndpointPass] = {}
        factors: dict[ProbeOperatorName, EditFactors] = {}
        if depths:
            va, vb, query = self._token_endpoints(edges, ball, layout, starts)
            passes = self.endpoint_passes(edges, va, vb, query)
            with torch.autocast(device_type=x.device.type, enabled=False):
                factors = {
                    operator: edit_factors(computed, edges, delta, self.degree)
                    for operator, computed in passes.items()
                }

        def carried_for(plan: TablePlan, index: Tensor, rows: Tensor) -> Tensor | None:
            if not plan.carried:
                return None
            with torch.autocast(device_type=x.device.type, enabled=False):
                return carried_corrections(
                    plan,
                    passes,
                    factors,
                    index,
                    va,
                    vb,
                    query,
                    edges,
                    self.degree,
                    rows,
                    delta,
                    self.signal_tables(),
                )

        # The ball vertices' attribute embeddings, formed once: the context
        # vertex tokens read them from extent 6, and the lift at every context
        # edge token gathers them, so no edge gathers a raw row. The ring's
        # vertices likewise, for their own tokens and the ring edges' lift.
        ring = ball.ring
        a_w = (
            self._attribute_embedding(ball.vertex, encoded)
            if self.vertex_attributes is not None
            and (self.e_attribute_lift is not None or layout.context_token.numel())
            else None
        )
        a_x = (
            self._attribute_embedding(ring.vertex, encoded)
            if self.vertex_attributes is not None and ring is not None
            else None
        )
        if self.extent >= 6 and self.context_rows:
            if local is not None:
                rows = local[("v", "table")][layout.context_token]
            else:
                assert self.vertex_plan is not None
                stored = self.vertex_table[ball.vertex]
                rows = correct_vertex_rows(
                    stored,
                    self.vertex_plan,
                    vertex_quantities(
                        edges, ball.query, ball.vertex, ball.bits, self.degree, delta
                    ),
                    carried_for(self.vertex_plan, layout.context_token, stored),
                )
            x_c = self.v_input(rows) + self.type_emb[_V_CLASS]
            recency = self._context_recency(ball.vertex)
            if recency is not None:
                x_c = x_c + recency
            if self.signals:
                x_c = x_c + self._context_input()(vertex_signals(ball, self.signals))
            if a_w is not None:
                x_c = x_c + a_w
            if self.vertex_identity is not None:
                x_c = x_c + self.vertex_identity(ball.vertex)
            x = x.index_put((layout.context_token,), x_c.to(x.dtype))

        told = edge_signals(ball, layout, self.signals) if self.signals else None
        if self.context_token_set == "v+e" and self.context_rows:
            assert self.e_input is not None
            if local is not None:
                rows = local[("e", "table")][layout.incident_token]
            else:
                assert self.incident_plan is not None
                position = ball.position[layout.incident_context, layout.incident_side]
                stored = self.edge_table[self.edge_row[position]]
                rows = correct_edge_rows(
                    stored,
                    self.incident_plan,
                    incident_edge_quantities(
                        edges,
                        ball.query,
                        ball.vertex,
                        ball.bits,
                        layout.incident_context,
                        layout.incident_side,
                        self.degree,
                        delta,
                    ),
                    carried_for(self.incident_plan, layout.incident_token, stored),
                )
            x_incident = self.e_input(rows) + self.type_emb[_E_CLASS]
            # An incident edge joins an endpoint to a ball vertex, and reads the
            # ball vertex's recency, the endpoint's being the endpoint token's.
            recency = self._context_recency(ball.vertex[layout.incident_context])
            if recency is not None:
                x_incident = x_incident + recency
            if told is not None:
                x_incident = x_incident + self._context_input()(told[0])
            x = x.index_put((layout.incident_token,), x_incident.to(x.dtype))
        if self.extent >= 8 and self.context_token_set == "v+e" and self.context_rows:
            assert self.e_input is not None
            if local is not None:
                rows = local[("e", "table")][layout.induced_token]
            else:
                assert self.context_edge_plan is not None
                stored = self.edge_table[self.edge_row[ball.pair_position]]
                rows = correct_context_edge_rows(
                    stored,
                    self.context_edge_plan,
                    context_edge_quantities(
                        edges,
                        ball.query,
                        ball.vertex,
                        ball.bits,
                        ball.pair_i,
                        ball.pair_j,
                        self.degree,
                        delta,
                    ),
                    carried_for(self.context_edge_plan, layout.induced_token, stored),
                )
            x_induced = self.e_input(rows) + self.type_emb[_E_CLASS]
            if told is not None:
                x_induced = x_induced + self._context_input()(told[1])
            x = x.index_put((layout.induced_token,), x_induced.to(x.dtype))
        if ring is not None and self.context_rows:
            # A ring vertex is a vertex token adjacent to no endpoint, and a
            # ring edge a context edge whose far vertex has no incidence: the
            # same two plans read their rows, at those quantities.
            if local is not None:
                rows = local[("v", "table")][layout.ring_token]
            else:
                assert self.vertex_plan is not None
                stored = self.vertex_table[ring.vertex]
                rows = correct_vertex_rows(
                    stored,
                    self.vertex_plan,
                    ring_vertex_quantities(edges, ring.query, ring.vertex, self.degree, delta),
                    carried_for(self.vertex_plan, layout.ring_token, stored),
                )
            x_ring = self.v_input(rows) + self.type_emb[_V_CLASS]
            if self.signals:
                x_ring = x_ring + self._context_input()(ring_vertex_signals(ring, self.signals))
            if a_x is not None:
                x_ring = x_ring + a_x
            if self.vertex_identity is not None:
                x_ring = x_ring + self.vertex_identity(ring.vertex)
            x = x.index_put((layout.ring_token,), x_ring.to(x.dtype))
        if ring is not None and self.context_token_set == "v+e" and self.context_rows:
            if local is not None:
                raise ValueError("the subgraph's cells are not evaluated at ring edges.")
            assert self.context_edge_plan is not None and self.e_input is not None
            stored = self.edge_table[self.edge_row[ring.edge_position]]
            rows = correct_context_edge_rows(
                stored,
                self.context_edge_plan,
                ring_edge_quantities(
                    edges,
                    ball.query,
                    ball.vertex,
                    ball.bits,
                    ring.vertex,
                    ring.edge_w,
                    ring.edge_x,
                    self.degree,
                    delta,
                ),
                carried_for(self.context_edge_plan, layout.ring_edge_token, stored),
            )
            x_ring_edge = self.e_input(rows) + self.type_emb[_E_CLASS]
            if told is not None:
                x_ring_edge = x_ring_edge + self._context_input()(told[2])
            x = x.index_put((layout.ring_edge_token,), x_ring_edge.to(x.dtype))

        if self.e_attribute_lift is not None:
            assert a_u is not None and a_v is not None and a_w is not None
            # An incident edge joins the endpoint of its side to a ball vertex,
            # an induced edge two ball vertices, a ring edge a ball vertex to a
            # ring vertex; every operand is an embedding already formed, so an
            # edge costs two gathers and the lift.
            if layout.incident_token.numel():
                near = torch.stack((a_u, a_v), dim=1)[
                    ball.query[layout.incident_context], layout.incident_side
                ]
                lifted = self.e_attribute_lift(near, a_w[layout.incident_context])
                x = x.index_add(0, layout.incident_token, lifted.to(x.dtype))
            if layout.induced_token.numel():
                lifted = self.e_attribute_lift(a_w[ball.pair_i], a_w[ball.pair_j])
                x = x.index_add(0, layout.induced_token, lifted.to(x.dtype))
            if ring is not None and layout.ring_edge_token.numel():
                assert a_x is not None
                lifted = self.e_attribute_lift(a_w[ring.edge_w], a_x[ring.edge_x])
                x = x.index_add(0, layout.ring_edge_token, lifted.to(x.dtype))
        if self.edge_history_emb is not None:
            tokens, history = self.edge_token_history(edges, is_edge, ball, layout)
            x = x.index_add(0, tokens, self.edge_history_emb(history).to(x.dtype))

        cu_seqlens = layout.offsets.to(torch.int32)
        if self.query_cells is not None:
            carried = (
                None
                if local is not None or held is not None
                else self._query_columns(passes, factors, query)
            )
            v_index, e_index = self._class_tokens(layout, starts)
            for token_class, index, projection in (
                ("v", v_index, self.v_query_input),
                ("e", e_index, self.e_query_input),
            ):
                if projection is None:
                    continue
                if local is not None:
                    rows = local[(token_class, "query")][index]
                elif held is not None:
                    rows = held[token_class]
                else:
                    assert carried is not None
                    rows = self._query_cell_rows(carried, token_class, index)
                x = x.index_add(0, index, projection(rows.to(x.dtype)).to(x.dtype))
        # A sketch rides the flash kernel as factors; the exact kernel is
        # ``n`` wide and goes through the pair list.
        state = (
            None
            if self.probes is None
            else self.probe_state(edges, delta, va, vb, query, passes[self.probes.cfg.operator])
        )
        pair_src, pair_dst = (
            segment_pairs(layout.offsets) if state is not None and state.exact else (None, None)
        )
        if self.sketch_cells is not None:
            assert state is not None and self.probes is not None
            v_index, e_index = self._class_tokens(layout, starts)
            for token_class, index, projection in (
                ("v", v_index, self.v_sketch_input),
                ("e", e_index, self.e_sketch_input),
            ):
                if projection is None:
                    continue
                with torch.autocast(device_type=x.device.type, enabled=False):
                    rows = self.probes.sketch_cell_rows(
                        state, self.sketch_cells.cells(token_class), edges, self.degree.numel()
                    )[index]
                x = x.index_add(0, index, projection(rows.to(x.dtype)).to(x.dtype))
        # The relations' powers per segment, constants of the batch shared
        # by every block reading one.
        stacks = None if self.relation_factors is None else self.relation_factors.stacks(layout)
        # The shared framework's sources, built once to the deepest selection
        # any layer makes of each and sliced per group, as the graph trunk
        # builds them; the views are the two layouts a query or key table
        # contracts against.
        walk_stacks: dict[tuple[FeatureKey, ...], Tensor] = {}
        walk_views: dict[tuple[FeatureKey, ...], tuple[Tensor, Tensor]] = {}
        if self.walk_feature_groups:
            with torch.no_grad():
                sources = {
                    key: token_relation_stack(
                        layout, key.relation, key.walk, key.weighting, stop - 1
                    )
                    for key, stop in self.walk_source_depths.items()
                }
                walk_stacks = {
                    features: selected_stack(features, sources)
                    for features in self.walk_feature_groups
                }
                walk_views = {
                    features: relative_walk_views(stack)
                    if features in self.walk_view_features
                    else (stack.permute(0, 2, 1, 3), stack.permute(0, 3, 1, 2))
                    for features, stack in walk_stacks.items()
                }
        for depth, (block, spec) in enumerate(zip(self.blocks, self.plan, strict=True)):
            pairs = None
            factors = None
            relative: tuple[RelativeWalkInputs, ...] = ()
            dense_bias = None
            biases = []
            pair_terms = []
            factor_terms = []
            for reader_id in self.reader_ids[depth]:
                reader = self.kernel_readers[reader_id]
                if isinstance(reader, SubgraphWalkFactorsSpec):
                    assert self.relation_factors is not None and stacks is not None
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        biases.append(self.relation_factors.dense_bias(reader_id, stacks))
                if state is not None and isinstance(reader, SupergraphWalkFactorsSpec):
                    assert self.probes is not None
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        if state.exact:
                            assert pair_src is not None and pair_dst is not None
                            pair_terms.append(
                                self.probes.pair_bias(reader_id, state, pair_src, pair_dst)
                            )
                        else:
                            factor_terms.append(self.probes.flash_factors(reader_id, state))
            encoding = self.walk_encodings[depth]
            if len(encoding.groups):
                tokens = _padded_tokens(x, layout)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    kernel, readings = encoding.read(
                        block.attn_norm(tokens) if encoding.needs_content else tokens,
                        walk_stacks,
                        walk_views,
                    )
                if kernel is not None:
                    biases.append(kernel)
                relative = readings
            if biases:
                dense_bias = sum(biases[1:], biases[0])
            if pair_terms:
                assert pair_src is not None and pair_dst is not None
                pairs = PairBias(pair_src, pair_dst, sum(pair_terms[1:], pair_terms[0]))
            if factor_terms:
                factors = (
                    factor_terms[0]
                    if len(factor_terms) == 1
                    else (
                        torch.cat([term[0] for term in factor_terms], dim=-1),
                        torch.cat([term[1] for term in factor_terms], dim=-1),
                    )
                )
            masked = None if spec.mask == "all" else layout.relations[spec.mask]
            z = block(
                x,
                cu_seqlens,
                layout.max_len,
                None if masked is None else masked.src,
                None if masked is None else masked.dst,
                pairs,
                factors,
                dense_bias,
                relative,
            )
            x = (
                z
                if spec.mpnn is None
                else z + self.mpnn_proj[str(depth)](levi_propagate(z, layout.relations[spec.mpnn]))
            )
        if isinstance(self.pair_head, InnerProductPairHead):
            assert layout.e_pos is not None and encoded is not None
            return self.pair_head(
                encoded[edges[:, 0]], encoded[edges[:, 1]], x[starts + layout.e_pos]
            )
        if isinstance(self.pair_head, MPLPPairHead):
            assert layout.e_pos is not None and encoded is not None
            assert isinstance(self.attribute_gcn, AttributeMPLPGCN)
            held = torch.where(is_edge.unsqueeze(-1), edges, -1)
            weight = batch_edge_weight(
                self.adj_crow, self.adj_col, held, self.attribute_gcn.batch_edges, self.training
            )
            return self.pair_head(
                encoded,
                self.adj_crow,
                self.adj_col,
                torch.ones(self.adj_col.numel(), device=edges.device) if weight is None else weight,
                edges,
                x[starts + layout.e_pos],
            )
        if isinstance(self.pair_head, BUDDYPairHead):
            assert layout.e_pos is not None and encoded is not None
            return self.pair_head(
                encoded, self.adj_crow, self.adj_col, edges, x[starts + layout.e_pos]
            )
        if isinstance(self.pair_head, NeoGNNPairHead):
            assert layout.e_pos is not None and encoded is not None
            return self.pair_head(
                encoded[edges[:, 0]],
                encoded[edges[:, 1]],
                x[starts + layout.e_pos],
                self.adj_crow,
                self.adj_col,
                edges,
            )
        if self.pair_head is not None:
            assert layout.e_pos is not None
            return self.pair_head(
                x[starts + layout.u_pos], x[starts + layout.v_pos], x[starts + layout.e_pos]
            )
        assert self.head is not None and self.head_norm is not None
        if layout.e_pos is not None:
            read = x[starts + layout.e_pos]
        else:
            h_u, h_v = x[starts + layout.u_pos], x[starts + layout.v_pos]
            read = torch.cat([h_u + h_v, h_u * h_v], dim=-1)
        return self.head(self.head_norm(read)).squeeze(-1)
