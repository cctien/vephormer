r"""Walk cells evaluated on the subgraph a query's tokens define, and on nothing
outside it: the local encoding, ``model.feature_graph: subgraph``.

The subgraph of a query is a graph of its own, with the query edge joined as
the canonical joins it. Its vertices are the endpoints, the kept ball and, for
the vertex-only token set, the kept ring. Its edges are those of the graph
among them for the vertex-only set, which induces its subgraph; and under
``v+e`` the token set's own, the incident edges and, from extent 8, the edges
among the ball's vertices -- at extent 4 the star of the edges incident to an
endpoint, with the neighbours as its leaves. The degrees, the walk matrix
$P = D^{-1} A$ and the vertex count $n$ of ``log1p_n`` are the subgraph's.

Each query's subgraph is held dense, padded to the largest of a chunk of
queries, and its powers $P^k$ are taken by batched products; the cells are
entries of those powers at the tokens' local vertices
(`link_prediction.config.SubgraphReading`):

- a vertex's return, $(P^k)_{ww}$;
- an edge's, $(P^k)_{ab} / d_b$, symmetric in the edge by reversibility;
- a token's entries to the query endpoints at its sensor, $(P^k)_{wc}$ at a
  vertex and $((P^k)_{ac} + (P^k)_{bc}) / 2$ at an edge, for $c \in \{u, v\}$,
  read as the ``query.u`` or ``query.v`` column or their unordered pair.

The local vertex order within a query is ``u``, ``v``, the ball in its flat
order, then the ring in its flat order.
"""

from dataclasses import dataclass
from typing import Final, assert_never, final

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from vephormer.endpoint_pass import lexicographic_pair
from vephormer.link_prediction.config import SubgraphReading, subgraph_reading
from vephormer.link_prediction.features.spec import (
    FeaturesConfig,
    PostName,
    StandardizeName,
    WalkSpec,
    resolve_spec,
)
from vephormer.schema import TokenClass
from vephormer.subgraph_tokens import Ball, TokenLayout, induced_pairs

_DENSE_ELEMENTS: Final = 1 << 24
"""The most padded adjacency entries a chunk of queries holds at once, each
power of the walk matrix the same again: 64 MiB in fp32 per power."""


@final
@dataclass(frozen=True)
class LocalCell:
    """One cell as the subgraph evaluates it: a reading over the exponents
    ``[start, stop)`` through a post."""

    reading: SubgraphReading
    start: int
    stop: int
    post: PostName
    standardize: StandardizeName
    label: str

    @property
    def width(self) -> int:
        return (2 if self.reading == "query_pair" else 1) * (self.stop - self.start)


def plan_local_cells(
    features: FeaturesConfig, token_class: TokenClass
) -> tuple[tuple[LocalCell, ...], tuple[LocalCell, ...]]:
    """The class's table-frame and query-frame cells in the inventory's
    order, the layout the token's two projections read."""

    def cell(spec: WalkSpec) -> LocalCell:
        return LocalCell(
            subgraph_reading(spec, token_class),
            spec.exponents.start,
            spec.exponents.stop,
            spec.post,
            spec.standardize,
            resolve_spec(spec, token_class),
        )

    table = []
    for spec in features.table_specs(token_class):
        if not isinstance(spec, WalkSpec):
            raise TypeError(f"the subgraph evaluates walk cells alone; got {spec!r}.")
        table.append(cell(spec))
    return tuple(table), tuple(cell(spec) for spec in features.query_specs(token_class))


@final
@dataclass(frozen=True)
class LocalGraph:
    """A batch's subgraphs, flat: query ``q`` owns the local vertices
    ``offsets[q]`` to ``offsets[q + 1]``, and every edge is one ``(src, dst)``
    pair of flat local indices within one query, listed once."""

    offsets: Int[Tensor, " B_plus_1"]
    src: Int[Tensor, " L"]
    dst: Int[Tensor, " L"]


def local_graph(
    ball: Ball,
    query_edge_present: Bool[Tensor, " B"],
    *,
    induced: bool,
    ring: bool,
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
) -> LocalGraph:
    """The subgraphs of a batch: the endpoints, the kept ball and, with
    ``ring``, the kept ring as vertices; the query edge where the canonical
    holds it and the incident edges always; with ``induced``, the edges among
    the ball's vertices; and with ``ring``, the ring's edges to the ball and
    among its own vertices, so the subgraph is the one its vertices induce."""
    device = ball.vertex.device
    n_queries = query_edge_present.numel()
    ball_count = ball.counts
    ring_count = (
        ball.ring.counts
        if ring and ball.ring is not None
        else torch.zeros(n_queries, dtype=torch.long, device=device)
    )
    if ring and ball.ring is None:
        raise ValueError("the vertex-only subgraph reads the ring, and the ball holds none.")
    size = 2 + ball_count + ring_count
    offsets = torch.zeros(n_queries + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(size, 0)
    start = offsets[:-1]
    ball_local = start[ball.query] + 2 + _within(ball.query, ball.offsets)

    holding = torch.nonzero(query_edge_present).squeeze(1)
    src = [start[holding]]
    dst = [start[holding] + 1]
    index, side = torch.nonzero(ball.bits, as_tuple=True)
    src.append(start[ball.query[index]] + side)
    dst.append(ball_local[index])
    if induced:
        src.append(ball_local[ball.pair_i])
        dst.append(ball_local[ball.pair_j])
    if ring:
        assert ball.ring is not None
        r = ball.ring
        ring_local = start[r.query] + 2 + ball_count[r.query] + _within(r.query, r.offsets)
        src.append(ball_local[r.edge_w])
        dst.append(ring_local[r.edge_x])
        among_i, among_j, _ = induced_pairs(r.query, r.vertex, crow, col, n_nodes)
        src.append(ring_local[among_i])
        dst.append(ring_local[among_j])
    return LocalGraph(offsets, torch.cat(src), torch.cat(dst))


def _within(query: Int[Tensor, " N"], offsets: Int[Tensor, " B_plus_1"]) -> Int[Tensor, " N"]:
    """Each entry's position within its query's segment."""
    return torch.arange(query.numel(), device=query.device) - offsets[query]


def token_locals(
    ball: Ball, layout: TokenLayout, graph: LocalGraph
) -> tuple[Int[Tensor, " T"], Int[Tensor, " T"], Int[Tensor, " T"]]:
    """Every token's two local vertices, equal at a vertex token, as flat
    local indices, and its query: the endpoints at their own, the query edge
    at both, a ball or ring vertex at its own, an incident edge at its
    endpoint and its ball vertex, an induced edge at its two ball vertices."""
    device = ball.vertex.device
    n_queries = graph.offsets.numel() - 1
    total = layout.total
    starts = layout.offsets[:-1]
    local_start = graph.offsets[:-1]
    which = torch.arange(n_queries, device=device)
    a = torch.zeros(total, dtype=torch.long, device=device)
    b = torch.zeros(total, dtype=torch.long, device=device)
    query = torch.zeros(total, dtype=torch.long, device=device)
    placed = [
        (layout.u_pos, local_start, local_start),
        (layout.v_pos, local_start + 1, local_start + 1),
    ]
    if layout.e_pos is not None:
        placed.append((layout.e_pos, local_start, local_start + 1))
    for position, first, second in placed:
        a[starts + position] = first
        b[starts + position] = second
        query[starts + position] = which
    ball_local = local_start[ball.query] + 2 + _within(ball.query, ball.offsets)
    if layout.context_token.numel():
        a[layout.context_token] = ball_local
        b[layout.context_token] = ball_local
        query[layout.context_token] = ball.query
    if layout.incident_token.numel():
        inc_query = ball.query[layout.incident_context]
        a[layout.incident_token] = local_start[inc_query] + layout.incident_side
        b[layout.incident_token] = ball_local[layout.incident_context]
        query[layout.incident_token] = inc_query
    if layout.induced_token.numel():
        a[layout.induced_token] = ball_local[ball.pair_i]
        b[layout.induced_token] = ball_local[ball.pair_j]
        query[layout.induced_token] = ball.query[ball.pair_i]
    if layout.ring_edge_token.numel():
        raise ValueError("the subgraph's cells are not evaluated at ring edges.")
    if layout.ring_token.numel():
        assert ball.ring is not None
        r = ball.ring
        ring_local = local_start[r.query] + 2 + ball.counts[r.query] + _within(r.query, r.offsets)
        a[layout.ring_token] = ring_local
        b[layout.ring_token] = ring_local
        query[layout.ring_token] = r.query
    return a, b, query


@torch.compiler.disable
@torch.no_grad()
def evaluate_local_cells(
    graph: LocalGraph,
    a: Int[Tensor, " T"],
    b: Int[Tensor, " T"],
    query: Int[Tensor, " T"],
    cells: tuple[LocalCell, ...],
) -> Float[Tensor, "T width"]:
    """The cells' columns at the tokens ``(a, b, query)`` name, in fp32, each
    query's subgraph held dense with every other query's in its chunk."""
    width = sum(cell.width for cell in cells)
    out = torch.zeros(a.numel(), width, dtype=torch.float32, device=a.device)
    if not cells or a.numel() == 0:
        return out
    depth = max(cell.stop for cell in cells)
    size = graph.offsets[1:] - graph.offsets[:-1]
    sizes = size.tolist()
    edge_query = torch.searchsorted(graph.offsets, graph.src, right=True) - 1
    with torch.autocast(device_type=a.device.type, enabled=False):
        q0 = 0
        while q0 < len(sizes):
            q1, largest = q0, 0
            while q1 < len(sizes):
                grown = max(largest, sizes[q1])
                if q1 > q0 and (q1 - q0 + 1) * grown * grown > _DENSE_ELEMENTS:
                    break
                largest, q1 = grown, q1 + 1
            tokens = torch.nonzero((query >= q0) & (query < q1)).squeeze(1)
            in_chunk = torch.nonzero((edge_query >= q0) & (edge_query < q1)).squeeze(1)
            out[tokens] = _chunk_cells(
                graph,
                q0,
                q1,
                largest,
                depth,
                edge_query[in_chunk],
                in_chunk,
                a[tokens],
                b[tokens],
                query[tokens],
                cells,
                width,
            )
            q0 = q1
    return out


def _chunk_cells(
    graph: LocalGraph,
    q0: int,
    q1: int,
    m: int,
    depth: int,
    edge_query: Int[Tensor, " L"],
    edge_index: Int[Tensor, " L"],
    a: Int[Tensor, " T"],
    b: Int[Tensor, " T"],
    query: Int[Tensor, " T"],
    cells: tuple[LocalCell, ...],
    width: int,
) -> Float[Tensor, "T width"]:
    """One chunk's subgraphs dense, their powers through ``depth - 1``, and
    the cells read off them."""
    device = a.device
    start = graph.offsets[:-1]
    adjacency = torch.zeros(q1 - q0, m, m, dtype=torch.float32, device=device)
    row = edge_query - q0
    i = graph.src[edge_index] - start[edge_query]
    j = graph.dst[edge_index] - start[edge_query]
    adjacency[row, i, j] = 1.0
    adjacency[row, j, i] = 1.0
    degree = adjacency.sum(dim=2)
    walk = adjacency / degree.clamp_min(1.0)[:, :, None]
    powers = [torch.eye(m, device=device).expand(q1 - q0, m, m)]
    for _ in range(1, depth):
        powers.append(torch.bmm(powers[-1], walk))
    stack = torch.stack(powers)  # (depth, chunk, m, m)
    local_q = query - q0
    la = a - start[query]
    lb = b - start[query]
    n = (graph.offsets[query + 1] - start[query]).to(torch.float32)[:, None]

    def entries(row_vertex: Tensor, column: Tensor | int) -> Float[Tensor, "T depth"]:
        return stack[:, local_q, row_vertex, column].T

    columns: list[Tensor] = []
    for cell in cells:
        window = slice(cell.start, cell.stop)
        match cell.reading:
            case "vertex_return":
                columns.append(_post(entries(la, la)[:, window], cell.post, n))
            case "edge_return":
                d_b = degree[local_q, lb].clamp_min(1.0)[:, None]
                columns.append(_post((entries(la, lb) / d_b)[:, window], cell.post, n))
            case "query_u" | "query_v" | "query_pair":
                to_u = 0.5 * (entries(la, 0) + entries(lb, 0))[:, window]
                to_v = 0.5 * (entries(la, 1) + entries(lb, 1))[:, window]
                to_u, to_v = _post(to_u, cell.post, n), _post(to_v, cell.post, n)
                match cell.reading:
                    case "query_u":
                        columns.append(to_u)
                    case "query_v":
                        columns.append(to_v)
                    case "query_pair":
                        first, second = lexicographic_pair(to_u, to_v)
                        columns.extend([first, second])
            case unreachable:
                assert_never(unreachable)
    result = torch.cat(columns, dim=1)
    assert result.size(1) == width
    return result


def _post(x: Float[Tensor, "T k"], post: PostName, n: Float[Tensor, "T 1"]) -> Float[Tensor, "T k"]:
    """The cell's post, ``log1p_n`` at the subgraph's own vertex count."""
    match post:
        case PostName.NONE:
            return x
        case PostName.LOG1P_N:
            return torch.log1p(n * x.clamp_min(0.0))
    raise ValueError(f"the subgraph's cells read posts 'none' and 'log1p_n'; got {post!r}.")
