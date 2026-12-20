"""A query's Levi ball: the sampled context, flat, and the token set built on it.

A query ``(u, v)`` gets the one-hop ball ``N(u) u N(v)`` minus the endpoints,
the same set on every canonical since the edit touches the pair alone, with
two bits per vertex saying which endpoint it came from, the CSR position of
each such incidence, and the edges among the ball's vertices. The token set
is the Levi graph of the induced subgraph: every vertex and every edge of it
a token, reaching as far as the extent says, the query edge among them on
every canonical and an edge of the subgraph only where the canonical holds
it. The relations a trunk names on those tokens -- ``base``, ``incidence``,
``line`` and their union -- are built here as edge lists, once per batch
and only where asked. Everything
is flat -- one list per batch with segment offsets -- so a batch costs the sum
of its balls rather than a rectangle padded to the largest.

When a ball exceeds the cap it is cut by return mass, the probability of the
closed walks from the query edge through each vertex, which ranks common
neighbours first and private ones by resource allocation without a rule; the
écrit derives it. The cut is a weighted draw during training and the top of
the list at evaluation. A cap of ``"whole"`` never cuts: the token set is then
a function of the graph and the query alone, with no draw at training and no
coverage below one.

At extent 10 the ball grows a second ring: every neighbour of a kept ball
vertex outside the ball and the query, and the edges joining the two rings.
The ring is drawn from the kept ball, so a ring vertex always has a surviving
parent, and it is cut under a cap of its own by its length-ten return, the
walk out through a parent and back, since its mass carries one more inverse
degree than a ball vertex's and a single ranked list would cut the whole ring
of a hub before any of its ball. Edges among ring vertices are length twelve
and are not tokens.

Everything here is per query and computed once, at tokenization. The ball is
train-eval invariant by construction: the other endpoint is excluded before
anything is counted, so a training positive and a held-out query draw the
same set, the same bits and the same mass; the ring reads only edges and
degrees the query's edit does not touch, so the same holds of it.
"""

from dataclasses import dataclass
from typing import Final, Literal, assert_never, final

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from vephormer.link_prediction.config import BallExtent, ContextSignal
from vephormer.link_prediction.sparse.csr import chunk_bounds, csr_row_ids, expand_csr_rows
from vephormer.schema import RelationName

E_POS: Final = 0
U_POS: Final = 1
V_POS: Final = 2
QUERY_TOKENS: Final = 3
"""Token order within a query's segment: the query edge, its two endpoints,
then the ball's vertices, its incident edges, its induced edges, the ring's
vertices, the ring edges. Fixed rather than configurable because the
readout, the class embeddings and the Levi edge list all index it, and three
readings of "where is u?" that can disagree is the kind of error that trains
and reports."""

VERTEX_U_POS: Final = 0
VERTEX_V_POS: Final = 1
VERTEX_QUERY_TOKENS: Final = 2
"""Token order within a query's segment when the query has no edge token, the
vertex-only token set: its two endpoints, then the ball's vertices and the
ring's."""


Cap = int | Literal["whole"]
"""How many vertices of a ring a query keeps: a count, or the whole ring."""


@final
@dataclass(frozen=True)
class Ring:
    """One batch's second rings, flat over the batch, drawn from the kept
    ball.

    ``offsets`` cuts the flat ring axis into one segment per query, in query
    order, and ``query`` repeats the segment id per entry; each query's
    vertices ascend. A ring edge ``(w, x)`` is ``edge_w``, the flat ball index
    of ``w``, against ``edge_x``, the flat ring index of ``x``, in ball order;
    ``edge_position`` is the CSR position of the entry ``(vertex[w], x)`` in
    ``w``'s row. ``mass`` is each ring vertex's length-ten return, the sum of
    its edges' terms; ``parent_mass`` the same sum at each ball vertex over
    its ring edges, the fourth term of its return mass; ``edge_mass`` each
    ring edge's own term. ``coverage`` is the fraction of each query's full
    ring the cap kept.
    """

    offsets: Int[Tensor, " B_plus_1"]
    query: Int[Tensor, " R"]
    vertex: Int[Tensor, " R"]
    edge_w: Int[Tensor, " L"]
    edge_x: Int[Tensor, " L"]
    edge_position: Int[Tensor, " L"]
    mass: Float[Tensor, " R"]
    parent_mass: Float[Tensor, " C"]
    edge_mass: Float[Tensor, " L"]
    coverage: Float[Tensor, " B"]

    @property
    def counts(self) -> Int[Tensor, " B"]:
        return self.offsets[1:] - self.offsets[:-1]

    @property
    def edge_query(self) -> Int[Tensor, " L"]:
        return self.query[self.edge_x]


@final
@dataclass(frozen=True)
class Ball:
    """One batch's balls, flat over the batch.

    ``offsets`` cuts the flat context axis into one segment per query, in
    query order; ``query`` repeats the segment id per entry. ``bits[i]`` is
    ``(w in N(u), w in N(v))`` and ``position[i]`` the CSR position of each
    such incidence, ``-1`` where the bit is unset. The pairs are the edges
    among the ball's vertices, as flat context indices of one query with
    ``pair_i < pair_j``, and ``pair_position`` the CSR position of the entry
    ``(vertex[pair_i], vertex[pair_j])``. ``coverage`` is the fraction of each
    query's full ball the cap kept, for the record. ``ring`` is the second
    ring where the draw was asked for one, and ``None`` otherwise.
    """

    offsets: Int[Tensor, " B_plus_1"]
    query: Int[Tensor, " C"]
    vertex: Int[Tensor, " C"]
    bits: Bool[Tensor, "C 2"]
    position: Int[Tensor, "C 2"]
    pair_i: Int[Tensor, " P"]
    pair_j: Int[Tensor, " P"]
    pair_position: Int[Tensor, " P"]
    mass: Float[Tensor, "C 3"]
    pair_mass: Float[Tensor, " P"]
    coverage: Float[Tensor, " B"]
    ring: Ring | None = None

    @property
    def counts(self) -> Int[Tensor, " B"]:
        return self.offsets[1:] - self.offsets[:-1]


def _segment_rank(query: Int[Tensor, " C"], key: Float[Tensor, " C"]) -> Int[Tensor, " C"]:
    """Rank of each entry within its query, by descending key; ``query`` is
    sorted, as the ball's is."""
    n = query.size(0)
    by_key = torch.argsort(key, descending=True, stable=True)
    order = by_key[torch.argsort(query[by_key], stable=True)]
    starts = torch.searchsorted(query, query)
    rank = torch.empty(n, dtype=torch.long, device=query.device)
    rank[order] = torch.arange(n, device=query.device) - starts[order]
    return rank


def _keep_top(
    query: Int[Tensor, " C"],
    mass: Float[Tensor, " C"],
    cap: Cap | Int[Tensor, " B"],
    generator: torch.Generator | None,
) -> Bool[Tensor, " C"]:
    """Which entries survive a cap of ``cap`` per query: every one under
    ``"whole"``, which draws nothing, and a cap of its own per query where
    ``cap`` is a tensor indexed by query.

    Drawn without replacement in proportion to ``mass`` when ``generator`` is
    given -- the Gumbel-top-k form, one noise per entry -- and the top of the
    list by mass otherwise, so evaluation is reproducible without a seed.
    """
    if cap == "whole":
        return torch.ones(query.shape, dtype=torch.bool, device=query.device)
    if generator is None:
        key = mass
    else:
        uniform = torch.rand(mass.shape, device=mass.device, generator=generator)
        gumbel = -torch.log(-torch.log(uniform.clamp(1e-12, 1.0 - 1e-12)))
        key = torch.log(mass.clamp_min(1e-30)) + gumbel
    rank = _segment_rank(query, key)
    return rank < (cap if isinstance(cap, int) else cap[query])


_PAIR_SEARCH_ENTRIES: Final = 1 << 26
"""CSR entries the pair search expands at once, bounding each of its live
tensors to about half a gigabyte. The search is linear in the kept ball
vertices' degrees, which on a dense graph is the whole cost of the draw:
ogbl-ddi's 800 kept vertices at a mean degree of 500 are 400k entries a
query, and a batch of a few thousand queries expands to billions."""


def induced_pairs(
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
) -> tuple[Int[Tensor, " P"], Int[Tensor, " P"], Int[Tensor, " P"]]:
    """The edges among each query's ball vertices, by expanding every ball
    vertex's CSR row and matching the neighbours against the ball.

    Linear in the ball vertices' degrees rather than quadratic in the ball:
    the ball's ``(query, vertex)`` keys are sorted, so one ``searchsorted``
    places every neighbour. The expansion goes in consecutive slices of the
    ball holding at most `_PAIR_SEARCH_ENTRIES` entries each, so its memory
    is bounded whatever the batch and the degrees. Each edge is returned
    once, ``pair_i < pair_j``, with the CSR position of the entry in
    ``vertex[pair_i]``'s row.
    """
    device = vertex.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if vertex.numel() == 0:
        return empty, empty, empty
    ball_keys = query * n_nodes + vertex
    lengths = crow[vertex + 1] - crow[vertex]
    found_i: list[Tensor] = []
    found_j: list[Tensor] = []
    found_position: list[Tensor] = []
    for lo, hi in chunk_bounds(lengths, _PAIR_SEARCH_ENTRIES):
        row_of, flat = expand_csr_rows(crow, vertex[lo:hi])
        if row_of.numel() == 0:
            continue
        row_of = row_of + lo
        keys = query[row_of] * n_nodes + col[flat]
        pos = torch.searchsorted(ball_keys, keys).clamp_max(ball_keys.size(0) - 1)
        hit = (ball_keys[pos] == keys) & (row_of < pos)
        found_i.append(row_of[hit])
        found_j.append(pos[hit])
        found_position.append(flat[hit])
    if not found_i:
        return empty, empty, empty
    return torch.cat(found_i), torch.cat(found_j), torch.cat(found_position)


def _ring_edges(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
) -> tuple[
    Int[Tensor, " R"], Int[Tensor, " R"], Int[Tensor, " L"], Int[Tensor, " L"], Int[Tensor, " L"]
]:
    """The second ring of each query's kept ball, ``(ring_query, ring_vertex,
    edge_w, edge_x, edge_position)``: every neighbour ``x`` of a ball vertex
    ``w`` that is neither in the ball nor a query endpoint, each such ``(w,
    x)`` an edge, by expanding every ball vertex's CSR row and matching the
    neighbours against the ball, as `induced_pairs` does, and keeping the
    misses instead of the hits.

    ``u`` and ``v`` are excluded by name, since ``u`` is a neighbour of every
    ``w`` on its side; nothing else touches the query, so the ring is the
    same set on every canonical. The ring is in query order with each
    query's vertices ascending, and the edges in ball order.
    """
    device = vertex.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if vertex.numel() == 0:
        return empty, empty, empty, empty, empty
    ball_keys = query * n_nodes + vertex
    lengths = crow[vertex + 1] - crow[vertex]
    found_w: list[Tensor] = []
    found_key: list[Tensor] = []
    found_position: list[Tensor] = []
    for lo, hi in chunk_bounds(lengths, _PAIR_SEARCH_ENTRIES):
        row_of, flat = expand_csr_rows(crow, vertex[lo:hi])
        if row_of.numel() == 0:
            continue
        row_of = row_of + lo
        x = col[flat]
        q = query[row_of]
        keys = q * n_nodes + x
        pos = torch.searchsorted(ball_keys, keys).clamp_max(ball_keys.size(0) - 1)
        in_ball = ball_keys[pos] == keys
        is_endpoint = (x == edges[q, 0]) | (x == edges[q, 1])
        keep = ~in_ball & ~is_endpoint
        found_w.append(row_of[keep])
        found_key.append(keys[keep])
        found_position.append(flat[keep])
    if not found_w:
        return empty, empty, empty, empty, empty
    edge_w = torch.cat(found_w)
    keys = torch.cat(found_key)
    uniq, edge_x = torch.unique(keys, return_inverse=True)
    return uniq // n_nodes, uniq % n_nodes, edge_w, edge_x, torch.cat(found_position)


def ring_mass_terms(
    bits: Bool[Tensor, "C 2"],
    degree_w: Float[Tensor, " C"],
    degree_x: Float[Tensor, " R"],
    edge_w: Int[Tensor, " L"],
    edge_x: Int[Tensor, " L"],
) -> tuple[Float[Tensor, " R"], Float[Tensor, " C"], Float[Tensor, " L"]]:
    r"""The length-ten return of each ring vertex, as its edges' terms: the
    walk from an endpoint through a ball vertex ``w`` to ``x`` and back,
    $([w \sim u] + [w \sim v]) / (d_w^2 d_x)$ per ring edge, with the query's
    own degree factor dropped as `return_mass_terms` drops it. Returns the
    sum at each ring vertex, the sum at each ball vertex over its ring edges,
    and each edge's own term. Reads the bits and the degrees of vertices that
    are not endpoints, none of which the query's edit moves."""
    sides = (bits[:, 0].to(degree_w.dtype) + bits[:, 1].to(degree_w.dtype))[edge_w]
    inv_w = torch.where(degree_w > 0, 1.0 / degree_w.clamp_min(1.0), torch.zeros_like(degree_w))
    inv_x = torch.where(degree_x > 0, 1.0 / degree_x.clamp_min(1.0), torch.zeros_like(degree_x))
    edge_mass = sides * inv_w[edge_w] * inv_w[edge_w] * inv_x[edge_x]
    mass = torch.zeros_like(degree_x).index_add(0, edge_x, edge_mass)
    parent_mass = torch.zeros_like(degree_w).index_add(0, edge_w, edge_mass)
    return mass, parent_mass, edge_mass


def _empty_ring(n_queries: int, n_ball: int, device: torch.device) -> Ring:
    empty = torch.zeros(0, dtype=torch.long, device=device)
    return Ring(
        torch.zeros(n_queries + 1, dtype=torch.long, device=device),
        empty,
        empty,
        empty,
        empty,
        empty,
        torch.zeros(0, dtype=torch.float32, device=device),
        torch.zeros(n_ball, dtype=torch.float32, device=device),
        torch.zeros(0, dtype=torch.float32, device=device),
        torch.ones(n_queries, dtype=torch.float32, device=device),
    )


def _sample_ring(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    n_nodes: int,
    cap: Cap | Int[Tensor, " B"],
    generator: torch.Generator | None,
) -> Ring:
    """The second ring of the kept ball, cut to ``cap`` vertices per query by
    its length-ten return where it exceeds it, and the edges to the kept
    ring; the masses are those of what was kept."""
    device = vertex.device
    n_queries = edges.size(0)
    ring_query, ring_vertex, edge_w, edge_x, edge_position = _ring_edges(
        edges, query, vertex, crow, col, n_nodes
    )
    if ring_query.numel() == 0:
        return _empty_ring(n_queries, vertex.numel(), device)
    full_count = torch.bincount(ring_query, minlength=n_queries)
    mass, _, _ = ring_mass_terms(bits, degree[vertex], degree[ring_vertex], edge_w, edge_x)
    keep = _keep_top(ring_query, mass, cap, generator)
    ring_query, ring_vertex = ring_query[keep], ring_vertex[keep]
    new_index = torch.cumsum(keep.to(torch.long), 0) - 1
    edge_keep = keep[edge_x]
    edge_w, edge_x, edge_position = (
        edge_w[edge_keep],
        new_index[edge_x[edge_keep]],
        edge_position[edge_keep],
    )
    mass, parent_mass, edge_mass = ring_mass_terms(
        bits, degree[vertex], degree[ring_vertex], edge_w, edge_x
    )
    count = torch.bincount(ring_query, minlength=n_queries)
    offsets = torch.zeros(n_queries + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(count, 0)
    coverage = torch.where(
        full_count > 0,
        count.to(torch.float32) / full_count.clamp_min(1).to(torch.float32),
        torch.ones(n_queries, dtype=torch.float32, device=device),
    )
    return Ring(
        offsets,
        ring_query,
        ring_vertex,
        edge_w,
        edge_x,
        edge_position,
        mass,
        parent_mass,
        edge_mass,
        coverage,
    )


def _budgeted_ring(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    n_nodes: int,
    room: Int[Tensor, " B"],
    generator: torch.Generator | None,
) -> Ring:
    """The second ring cut to ``room`` vertices per query, drawn only from the
    balls of the queries with room left, since a ring is a row expansion over
    the ball's degrees and a hub's ball fills a budget before its ring is
    read. The ring's edges index the whole kept ball, as `_sample_ring`'s do."""
    room = room.clamp_min(0)
    open_ball = torch.nonzero(room[query] > 0).squeeze(1)
    ring = _sample_ring(
        edges,
        query[open_ball],
        vertex[open_ball],
        bits[open_ball],
        crow,
        col,
        degree,
        n_nodes,
        room,
        generator,
    )
    parent_mass = torch.zeros(vertex.numel(), dtype=ring.parent_mass.dtype, device=vertex.device)
    parent_mass[open_ball] = ring.parent_mass
    return Ring(
        ring.offsets,
        ring.query,
        ring.vertex,
        open_ball[ring.edge_w],
        ring.edge_x,
        ring.edge_position,
        ring.mass,
        parent_mass,
        ring.edge_mass,
        ring.coverage,
    )


def return_mass_terms(
    bits: Bool[Tensor, "C 2"],
    degree_w: Float[Tensor, " C"],
    pair_i: Int[Tensor, " P"],
    pair_j: Int[Tensor, " P"],
) -> tuple[Float[Tensor, "C 3"], Float[Tensor, " P"]]:
    """The return mass ``m(w)`` of each ball vertex, as its three terms:
    backtracking through ``w`` from each
    endpoint it is adjacent to, the cycle through both when it is a common
    neighbour, and the walks through each induced edge to the other side --
    all with the query's own degree factors dropped, being constant within a
    query. Also each induced edge's own term, which it contributes to both
    its ends."""
    a = bits[:, 0].to(degree_w.dtype)
    b = bits[:, 1].to(degree_w.dtype)
    inv_d = torch.where(degree_w > 0, 1.0 / degree_w.clamp_min(1.0), torch.zeros_like(degree_w))
    back = (a + b) * inv_d
    cycle = a * b * inv_d
    induced = torch.zeros_like(back)
    through = torch.zeros(pair_i.numel(), dtype=degree_w.dtype, device=degree_w.device)
    if pair_i.numel():
        through = (a[pair_i] * b[pair_j] + b[pair_i] * a[pair_j]) * inv_d[pair_i] * inv_d[pair_j]
        induced = induced.index_add(0, pair_i, through).index_add(0, pair_j, through)
    return torch.stack([back, cycle, induced], dim=1), through


def return_mass(
    bits: Bool[Tensor, "C 2"],
    degree_w: Float[Tensor, " C"],
    pair_i: Int[Tensor, " P"],
    pair_j: Int[Tensor, " P"],
) -> Float[Tensor, " C"]:
    """The return mass of each ball vertex: the sum of
    `return_mass_terms`."""
    terms, _ = return_mass_terms(bits, degree_w, pair_i, pair_j)
    return terms.sum(1)


def _csr_on(
    crow: Int[Tensor, " n_plus_1"], col: Int[Tensor, " nnz"], device: torch.device
) -> tuple[Int[Tensor, " n_plus_1"], Int[Tensor, " nnz"]]:
    """The graph where the queries are and in the width the packing needs:
    a narrower ``col`` would overflow the ``query * n_nodes + vertex`` key."""
    return crow.to(device), col.to(device).to(torch.long)


def _ball_incidences(
    edges: Int[Tensor, "B 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
) -> tuple[
    Int[Tensor, " C"],
    Int[Tensor, " C"],
    Bool[Tensor, "C 2"],
    Int[Tensor, "C 2"],
    Int[Tensor, " B"],
]:
    """Every query's uncut ball: ``(query, vertex, bits, position, count)``,
    the vertices of ``N(u) u N(v)`` minus the endpoints with their side bits
    and CSR positions, and how many each query has.

    The one owner of the union, so the cut ball `sample_ball` returns and the
    uncut census `ball_census` reports cannot disagree about what the ball is.
    ``query`` ascends and each query's vertices ascend within it, which the
    pair search relies on.
    """
    device = edges.device
    n_queries = edges.size(0)
    crow, col = _csr_on(crow, col, device)
    u = edges[:, 0].to(torch.long)
    v = edges[:, 1].to(torch.long)

    rows: list[Tensor] = []
    nbrs: list[Tensor] = []
    sides: list[Tensor] = []
    flats: list[Tensor] = []
    for side, (seed, other) in enumerate(((u, v), (v, u))):
        row_of, flat = expand_csr_rows(crow, seed)
        if row_of.numel() == 0:
            continue
        nbr = col[flat]
        keep = nbr != other[row_of]  # the other endpoint has its own token
        rows.append(row_of[keep])
        nbrs.append(nbr[keep])
        flats.append(flat[keep])
        sides.append(torch.full_like(rows[-1], side))
    if not rows:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return (
            empty,
            empty,
            torch.zeros((0, 2), dtype=torch.bool, device=device),
            torch.full((0, 2), -1, dtype=torch.long, device=device),
            torch.zeros(n_queries, dtype=torch.long, device=device),
        )

    row_of = torch.cat(rows)
    nbr = torch.cat(nbrs)
    side_of = torch.cat(sides)
    flat_of = torch.cat(flats)

    # Collapse (query, neighbour) duplicates -- a common neighbour appears once
    # per endpoint -- keeping the union of the side bits and each side's
    # position. ``unique`` returns sorted keys, so the ball is in query order
    # and each query's vertices ascend.
    key = row_of * n_nodes + nbr
    uniq, inverse = torch.unique(key, return_inverse=True)
    bits = torch.zeros((uniq.size(0), 2), dtype=torch.bool, device=device)
    bits[inverse, side_of] = True
    position = torch.full((uniq.size(0), 2), -1, dtype=torch.long, device=device)
    position[inverse, side_of] = flat_of
    query = uniq // n_nodes
    return query, uniq % n_nodes, bits, position, torch.bincount(query, minlength=n_queries)


def ball_census(
    edges: Int[Tensor, "B 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
) -> tuple[Int[Tensor, " B"], Int[Tensor, " B"]]:
    """Each query's uncut ball as two counts: its vertices, and its
    incidences to the query endpoints, which are its incident edges.

    The ball no cap has touched, so it is what a cap is read against: the
    vertex count is the ``|B|`` `config.VephormerConfig.context_cap` bounds,
    and the incidences are the context tokens at extent 4, two for a common
    neighbour and one for a private one. The induced pairs are not counted,
    since finding them is the expensive half of the draw and no extent below
    8 reads them.
    """
    query, _, bits, _, count = _ball_incidences(edges, crow, col, n_nodes)
    incidences = torch.zeros(edges.size(0), dtype=torch.long, device=edges.device)
    incidences.index_add_(0, query, bits.sum(dim=1).to(torch.long))
    return count, incidences


def reference_token_count(
    edges: Int[Tensor, "B 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
    extent: Literal[4, 6, 8],
    cap: Cap,
) -> Int[Tensor, " B"]:
    """Each query's token count under the vertex-and-edge token set at
    ``extent`` and ``cap``, at evaluation's deterministic draw: the query's
    three tokens, the incident edges, the ball's vertices from extent 6 and
    the edges among them from extent 8. The budget a vertex-only token set is
    held under, so it never holds more tokens than that set on any query."""
    ball = sample_ball(edges, crow, col, n_nodes, cap, None)
    n_queries = edges.size(0)
    count = torch.full((n_queries,), QUERY_TOKENS, dtype=torch.long, device=ball.vertex.device)
    count = count.index_add(0, ball.query, ball.bits.sum(dim=1).to(torch.long))
    if extent >= 6:
        count = count + ball.counts
    if extent >= 8:
        count = count + torch.bincount(ball.query[ball.pair_i], minlength=n_queries)
    return count


def _check_cap(name: str, cap: Cap) -> None:
    if cap != "whole" and cap < 0:
        raise ValueError(f'{name} must be >= 0 or "whole", got {cap}.')


def sample_ball(
    edges: Int[Tensor, "B 2"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    n_nodes: int,
    cap: Cap,
    generator: torch.Generator | None = None,
    ring_cap: Cap | None = None,
    budget: Int[Tensor, " B"] | None = None,
) -> Ball:
    """The balls of a batch of queries, cut to ``cap`` vertices each by
    return mass where they exceed it, and with ``ring_cap`` given the second
    ring of each kept ball beside it, cut to that many by its own return.

    A ``budget`` is the most vertices a query keeps over the ball and the ring
    together, under caps of ``"whole"``: the ball's top ``budget`` by return
    mass, then the ring's top by its own return for what the ball left, so a
    vertex of the ring is kept only where the ball is exhausted. A ring is
    drawn only for the queries whose budget the ball leaves room in.

    The cut is in two stages so a hub cannot make the pair search
    quadratic in its degree: the two terms of the mass that need only the
    bits and the degrees keep at most ``2 * cap`` vertices, the induced
    pairs are found among those, and the full mass keeps ``cap``. A ball that
    fits is never cut, and its coverage is one; under ``"whole"`` no ball is.
    The ring is drawn after the cut, from what survived it.
    """
    _check_cap("cap", cap)
    if ring_cap is not None:
        _check_cap("ring_cap", ring_cap)
    if budget is not None and (cap != "whole" or ring_cap != "whole"):
        raise ValueError(
            f"a budget cuts the ball and the ring together, under caps of 'whole'; got "
            f"cap={cap!r}, ring_cap={ring_cap!r}."
        )
    device = edges.device
    n_queries = edges.size(0)
    crow, col = _csr_on(crow, col, device)
    degree = (crow[1:] - crow[:-1]).to(torch.float32)

    query, vertex, bits, position, full_count = _ball_incidences(edges, crow, col, n_nodes)
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if query.numel() == 0:
        return Ball(
            torch.zeros(n_queries + 1, dtype=torch.long, device=device),
            empty,
            empty,
            torch.zeros((0, 2), dtype=torch.bool, device=device),
            torch.full((0, 2), -1, dtype=torch.long, device=device),
            empty,
            empty,
            empty,
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
            torch.ones(n_queries, dtype=torch.float32, device=device),
            None if ring_cap is None else _empty_ring(n_queries, 0, device),
        )

    ball_cap: Cap | Int[Tensor, " B"] = cap if budget is None else budget.to(torch.long)
    first_cap: Cap | Int[Tensor, " B"] = "whole" if isinstance(ball_cap, str) else 2 * ball_cap
    keep = _keep_top(query, return_mass(bits, degree[vertex], empty, empty), first_cap, generator)
    query, vertex, bits, position = query[keep], vertex[keep], bits[keep], position[keep]
    pair_i, pair_j, pair_position = induced_pairs(query, vertex, crow, col, n_nodes)
    keep = _keep_top(query, return_mass(bits, degree[vertex], pair_i, pair_j), ball_cap, generator)
    query, vertex, bits, position = query[keep], vertex[keep], bits[keep], position[keep]
    new_index = torch.cumsum(keep.to(torch.long), 0) - 1
    pair_keep = keep[pair_i] & keep[pair_j]
    pair_i, pair_j, pair_position = (
        new_index[pair_i[pair_keep]],
        new_index[pair_j[pair_keep]],
        pair_position[pair_keep],
    )
    # The mass of what was kept, over the pairs that survived with it: what
    # the tokens carry as their role, so it is the mass of the ball they see.
    mass, pair_mass = return_mass_terms(bits, degree[vertex], pair_i, pair_j)

    count = torch.bincount(query, minlength=n_queries)
    offsets = torch.zeros(n_queries + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(count, 0)
    coverage = torch.where(
        full_count > 0,
        count.to(torch.float32) / full_count.clamp_min(1).to(torch.float32),
        torch.ones(n_queries, dtype=torch.float32, device=device),
    )
    ring = (
        None
        if ring_cap is None
        else _sample_ring(
            edges, query, vertex, bits, crow, col, degree, n_nodes, ring_cap, generator
        )
        if budget is None
        else _budgeted_ring(
            edges, query, vertex, bits, crow, col, degree, n_nodes, budget - count, generator
        )
    )
    return Ball(
        offsets,
        query,
        vertex,
        bits,
        position,
        pair_i,
        pair_j,
        pair_position,
        mass,
        pair_mass,
        coverage,
        ring,
    )


def endpoint_incidence(bits: Bool[Tensor, "C 2"]) -> Float[Tensor, "C 2"]:
    """A ball vertex's incidence to the query: a common neighbour, or a
    neighbour of exactly one endpoint (``config.ContextSignal``).

    The labeling trick's zero-one labels, which is what makes the
    common-neighbour family recoverable from the token set at all.
    Everything else a ball vertex
    carries is the V inventory the endpoints carry, gathered from the vertex
    table (``link_prediction.context_tables``); the role is the one thing a
    context token has that an endpoint does not, as the endpoints' positions
    are theirs. Symmetrized rather than the ordered pair: a projection over
    the ordered pair holds different weights for "neighbour of u only" and
    "neighbour of v only", which name the same thing under a query the task
    does not orient, and that is the whole of the model's ``u <-> v``
    invariance on this token class.
    """
    both = bits[:, 0] & bits[:, 1]
    one = bits[:, 0] ^ bits[:, 1]
    return torch.stack([both, one], dim=-1).to(torch.float32)


@final
@dataclass(frozen=True)
class Relation:
    """One relation on a batch's tokens as a symmetric edge list: every
    adjacency in both directions, no self-loops, and each token's degree in
    it, a property of the layout computed here so a trunk propagating over
    it holds no data-dependent shape."""

    src: Int[Tensor, " L"]
    dst: Int[Tensor, " L"]
    degree: Float[Tensor, " N"]


@final
@dataclass(frozen=True)
class TokenLayout:
    """Where each of a batch's tokens sits in the flat sequence, and the
    relations the trunk asked for over them.

    Segments are ``offsets``; within a query the order is
    `QUERY_TOKENS`, then the ball's vertices (absent at extent 4),
    then the incident edges, then the induced edges (from extent 8), then
    the ring's vertices and the ring edges (at extent 10).
    ``incident_*`` enumerate the incident edges by ball index and side, in
    that order; ``ring_token`` and ``ring_edge_token`` follow the ring's own
    order. ``relations`` holds one `Relation` per name
    `assemble_tokens` was asked for, and nothing else: a trunk reads its
    mask's and its step's relation by name and never recomputes a join.
    """

    offsets: Int[Tensor, " B_plus_1"]
    total: int
    max_len: int
    context_token: Int[Tensor, " C"]
    incident_token: Int[Tensor, " I"]
    incident_context: Int[Tensor, " I"]
    incident_side: Int[Tensor, " I"]
    induced_token: Int[Tensor, " P"]
    ring_token: Int[Tensor, " R"]
    ring_edge_token: Int[Tensor, " L"]
    relations: dict[RelationName, Relation]
    u_pos: int
    v_pos: int
    e_pos: int | None
    """The endpoints' and the query edge's positions within a segment;
    ``e_pos`` is ``None`` where the query has no edge token."""


def _within_segment(query: Int[Tensor, " N"], n_queries: int) -> Int[Tensor, " N"]:
    """Position of each entry within its query's run; ``query`` is sorted."""
    starts = torch.searchsorted(query, query)
    return torch.arange(query.size(0), device=query.device) - starts


def _pairs_within_groups(
    key: Int[Tensor, " N"], token: Int[Tensor, " N"]
) -> tuple[Int[Tensor, " L"], Int[Tensor, " L"]]:
    """Every unordered pair of tokens sharing a key, one direction each:
    the line-graph relation's kernel, quadratic in each group's size."""
    if key.numel() == 0:
        return key, token
    order = torch.argsort(key, stable=True)
    key, token = key[order], token[order]
    _, counts = torch.unique_consecutive(key, return_counts=True)
    group_count = torch.repeat_interleave(counts, counts)
    index = torch.arange(key.numel(), device=key.device)
    position = index - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    partners = group_count - 1 - position
    first = torch.repeat_interleave(index, partners)
    run_start = torch.repeat_interleave(torch.cumsum(partners, 0) - partners, partners)
    second = first + 1 + torch.arange(first.numel(), device=key.device) - run_start
    return token[first], token[second]


def _symmetric(src: list[Tensor], dst: list[Tensor], total: int, device: torch.device) -> Relation:
    empty = torch.zeros(0, dtype=torch.long, device=device)
    fwd = torch.cat(src) if src else empty
    bwd = torch.cat(dst) if dst else empty
    both_src = torch.cat([fwd, bwd])
    both_dst = torch.cat([bwd, fwd])
    degree = torch.bincount(both_dst, minlength=total).to(torch.float32)
    return Relation(both_src, both_dst, degree)


def assemble_tokens(
    ball: Ball,
    extent: BallExtent,
    edge_tokens: bool,
    n_queries: int,
    query_edge_present: Bool[Tensor, " B"],
    wanted: frozenset[RelationName],
    query_edge_token: bool = True,
) -> TokenLayout:
    """The token layout of a batch at one extent, with the relations in
    ``wanted`` built over it.

    The extent is the longest closed walk through the query edge whose Levi
    nodes are tokens: 4 admits the incident edges, 6 the ball's vertices, 8
    the edges among them, 10 the second ring's vertices and the edges
    joining the two rings, the ladder. With ``edge_tokens`` off -- the class
    ablation, extent 6 alone -- no edge but the query's is a token.

    The subgraph the relations are read on is the one the vertex set induces
    in the canonical graph: every incident and induced edge, every ring
    edge, and the query
    edge only where ``query_edge_present`` says the canonical holds it. So
    ``base`` joins ``u`` to ``v`` and ``incidence`` the query token to its
    endpoints on exactly those queries, and elsewhere the query token has
    no neighbour in any relation -- a propagation step or a masked layer
    reads the graph the corrected rows describe. ``base`` is vertex-vertex
    adjacency in that subgraph, the pairs among the ball's vertices included
    whether or not the edges are tokens; ``incidence`` is the Levi graph of
    the subgraph's tokens, an edge token joined to its endpoint tokens and,
    at extent 4 where the ball's vertices are not tokens, to the other edge
    at a common neighbour through it; ``line`` joins two edge tokens sharing
    a vertex of the subgraph, quadratic in the edges at each; ``total`` is
    the union of the three. Every join but the query edge's is on ``G``.
    """
    if not query_edge_token:
        if edge_tokens or extent < 6:
            raise ValueError(
                "a token set without the query edge's token is vertices alone, from extent 6; "
                f"got extent {extent} with edge_tokens={edge_tokens}."
            )
        if wanted:
            raise ValueError(
                f"the vertex-only token set builds no relation; {sorted(wanted)} was asked for."
            )
    elif not edge_tokens and extent != 6:
        raise ValueError(
            f"withholding the edge tokens is the extent-6 ablation, not extent {extent}."
        )
    query_tokens = QUERY_TOKENS if query_edge_token else VERTEX_QUERY_TOKENS
    u_pos = U_POS if query_edge_token else VERTEX_U_POS
    v_pos = V_POS if query_edge_token else VERTEX_V_POS
    if query_edge_present.shape != (n_queries,):
        raise ValueError(
            f"query_edge_present has shape {tuple(query_edge_present.shape)} against "
            f"{n_queries} queries."
        )
    has_ring = extent >= 10
    if has_ring != (ball.ring is not None):
        raise ValueError(
            f"extent {extent} {'reads' if has_ring else 'reads no'} second ring and the ball "
            f"{'holds none' if ball.ring is None else 'holds one'}: the draw and the layout "
            "disagree about the rung."
        )
    device = ball.vertex.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    context_count = ball.counts
    has_vertices = extent >= 6
    has_induced = extent >= 8 and edge_tokens
    ring = ball.ring if has_ring else _empty_ring(n_queries, ball.vertex.numel(), device)

    if edge_tokens:
        inc_index, inc_side = torch.nonzero(ball.bits, as_tuple=True)  # sorted by ball index
    else:
        inc_index, inc_side = empty, empty
    inc_query = ball.query[inc_index]
    incident_count = torch.bincount(inc_query, minlength=n_queries)
    pair_query = ball.query[ball.pair_i] if has_induced else empty
    induced_count = torch.bincount(pair_query, minlength=n_queries)
    ring_count = ring.counts
    ring_edge_query = ring.edge_query if edge_tokens else empty
    ring_edge_count = torch.bincount(ring_edge_query, minlength=n_queries)

    length = query_tokens + incident_count + induced_count + ring_count + ring_edge_count
    if has_vertices:
        length = length + context_count
    offsets = torch.zeros(n_queries + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(length, 0)
    total = int(offsets[-1])
    max_len = int(length.max()) if n_queries else 0

    vertex_start = offsets[:-1] + query_tokens
    incident_start = vertex_start + (context_count if has_vertices else 0)
    induced_start = incident_start + incident_count
    ring_start = induced_start + induced_count
    ring_edge_start = ring_start + ring_count

    context_token = (
        vertex_start[ball.query] + _within_segment(ball.query, n_queries) if has_vertices else empty
    )
    incident_token = incident_start[inc_query] + _within_segment(inc_query, n_queries)
    induced_token = (
        induced_start[pair_query] + _within_segment(pair_query, n_queries) if has_induced else empty
    )
    ring_token = ring_start[ring.query] + _within_segment(ring.query, n_queries)
    ring_edge_token = ring_edge_start[ring_edge_query] + _within_segment(ring_edge_query, n_queries)
    starts = offsets[:-1]
    holding = starts[query_edge_present]
    inc_endpoint = starts[inc_query] + u_pos + inc_side

    def base() -> Relation:
        src: list[Tensor] = [holding + U_POS]
        dst: list[Tensor] = [holding + V_POS]
        if has_vertices:
            vertex_index, vertex_side = torch.nonzero(ball.bits, as_tuple=True)
            src.append(starts[ball.query[vertex_index]] + U_POS + vertex_side)
            dst.append(context_token[vertex_index])
            src.append(context_token[ball.pair_i])
            dst.append(context_token[ball.pair_j])
            src.append(context_token[ring.edge_w])
            dst.append(ring_token[ring.edge_x])
        return _symmetric(src, dst, total, device)

    def incidence() -> Relation:
        src: list[Tensor] = [holding + E_POS, holding + E_POS]
        dst: list[Tensor] = [holding + U_POS, holding + V_POS]
        if edge_tokens:
            src.append(incident_token)
            dst.append(inc_endpoint)
            if has_vertices:
                src.append(incident_token)
                dst.append(context_token[inc_index])
            else:
                # A common neighbour's two incident edges share the vertex
                # that is not a token here, so they are joined through it.
                both = ball.bits[:, 0] & ball.bits[:, 1]
                first = torch.searchsorted(inc_index, torch.nonzero(both).squeeze(1))
                src.append(incident_token[first])
                dst.append(incident_token[first + 1])
            if has_induced:
                src.extend([induced_token, induced_token])
                dst.extend([context_token[ball.pair_i], context_token[ball.pair_j]])
            src.extend([ring_edge_token, ring_edge_token])
            dst.extend([context_token[ring.edge_w], ring_token[ring.edge_x]])
        return _symmetric(src, dst, total, device)

    def line() -> Relation:
        if not edge_tokens:
            return _symmetric([], [], total, device)
        # Keys name a vertex of the subgraph per query: 2q and 2q + 1 the
        # endpoints, 2B + i the ball vertex at flat index i, and past those
        # the ring vertex at flat ring index j.
        ball_key = 2 * n_queries
        ring_key = ball_key + ball.vertex.numel()
        holding_query = torch.nonzero(query_edge_present).squeeze(1)
        keys = [2 * holding_query, 2 * holding_query + 1]
        tokens = [holding + E_POS, holding + E_POS]
        keys.append(2 * inc_query + inc_side)
        tokens.append(incident_token)
        keys.append(ball_key + inc_index)
        tokens.append(incident_token)
        if has_induced:
            keys.extend([ball_key + ball.pair_i, ball_key + ball.pair_j])
            tokens.extend([induced_token, induced_token])
        keys.extend([ball_key + ring.edge_w, ring_key + ring.edge_x])
        tokens.extend([ring_edge_token, ring_edge_token])
        src, dst = _pairs_within_groups(torch.cat(keys), torch.cat(tokens))
        return _symmetric([src], [dst], total, device)

    relations: dict[RelationName, Relation] = {}
    parts = wanted | ({"base", "incidence", "line"} if "total" in wanted else frozenset())
    if "base" in parts:
        relations["base"] = base()
    if "incidence" in parts:
        relations["incidence"] = incidence()
    if "line" in parts:
        relations["line"] = line()
    if "total" in wanted:
        members = [relations[name] for name in ("base", "incidence", "line")]
        relations["total"] = Relation(
            torch.cat([m.src for m in members]),
            torch.cat([m.dst for m in members]),
            members[0].degree + members[1].degree + members[2].degree,
        )
    for name in ("base", "incidence", "line"):
        if name not in wanted:
            relations.pop(name, None)
    return TokenLayout(
        offsets,
        total,
        max_len,
        context_token,
        incident_token,
        inc_index,
        inc_side,
        induced_token,
        ring_token,
        ring_edge_token,
        relations,
        u_pos,
        v_pos,
        E_POS if query_edge_token else None,
    )


def levi_propagate(z: Float[Tensor, "N H"], relation: Relation) -> Float[Tensor, "N H"]:
    """``D~^-1 (A~ + I) Z`` over the flat token set, the operand a step
    propagates: each token averages itself with its neighbours in the
    relation.

    The self-loop keeps a token with no neighbour from being erased by the
    propagation and makes every row sum at least one, so the normalization
    never divides by zero. The degree comes from the layout rather than a
    count here, so a compiled trunk holds no operator whose output shape
    depends on data.
    """
    aggregated = torch.zeros_like(z).index_add(0, relation.dst, z[relation.src])
    return (z + aggregated) / (1.0 + relation.degree.to(z.dtype)).unsqueeze(1)


def ball_edge_count(crow: Int[Tensor, " n_plus_1"], col: Int[Tensor, " nnz"]) -> int:
    """The number of undirected edges, for sizing; ``csr_row_ids`` gives the
    row of every entry."""
    return int((csr_row_ids(crow) < col.to(torch.long)).sum())


def _signal_width(signal: ContextSignal, ring: bool) -> int:
    match signal:
        case ContextSignal.ENDPOINT_INCIDENCE:
            return 2
        case ContextSignal.RETURN_MASS:
            return 4 if ring else 3
        case unreachable:
            assert_never(unreachable)


def signal_width(signals: tuple[ContextSignal, ...], ring: bool) -> int:
    """How many numbers `vertex_signals`, `ring_vertex_signals` and
    `edge_signals` return per token; with a ``ring`` the return mass carries
    its fourth term, the length-ten walks through the ring edges."""
    return sum(_signal_width(signal, ring) for signal in signals)


def vertex_signals(ball: Ball, signals: tuple[ContextSignal, ...]) -> Float[Tensor, "C R"]:
    """What a ball vertex is told about its place in the query: the named
    members, each read at the vertex, concatenated in the order given."""
    parts = []
    for signal in signals:
        match signal:
            case ContextSignal.ENDPOINT_INCIDENCE:
                parts.append(endpoint_incidence(ball.bits))
            case ContextSignal.RETURN_MASS:
                parts.append(
                    ball.mass
                    if ball.ring is None
                    else torch.cat([ball.mass, ball.ring.parent_mass[:, None]], dim=1)
                )
            case unreachable:
                assert_never(unreachable)
    return torch.cat(parts, dim=1)


def ring_vertex_signals(ring: Ring, signals: tuple[ContextSignal, ...]) -> Float[Tensor, "R R2"]:
    """What a ring vertex is told: it neighbours no endpoint and lies on no
    closed walk shorter than ten, so zeros but for the mass's fourth slot,
    its own length-ten return."""
    parts = []
    count = ring.vertex.numel()
    for signal in signals:
        match signal:
            case ContextSignal.ENDPOINT_INCIDENCE:
                parts.append(
                    torch.zeros((count, 2), dtype=ring.mass.dtype, device=ring.mass.device)
                )
            case ContextSignal.RETURN_MASS:
                block = torch.zeros((count, 4), dtype=ring.mass.dtype, device=ring.mass.device)
                block[:, 3] = ring.mass
                parts.append(block)
            case unreachable:
                assert_never(unreachable)
    return torch.cat(parts, dim=1)


def edge_signals(
    ball: Ball, layout: TokenLayout, signals: tuple[ContextSignal, ...]
) -> tuple[Float[Tensor, "I R"], Float[Tensor, "P R"], Float[Tensor, "L R"]]:
    """What the edge tokens are told: an incident edge its ball vertex's
    values, an induced edge zeros but for its own pair term, which sits in
    the return mass's third slot as the summand it is, and a ring edge zeros
    but for its own term in the fourth."""
    incident = vertex_signals(ball, signals)[layout.incident_context]
    ring = ball.ring
    induced_columns = []
    ring_columns = []
    for signal in signals:
        width = _signal_width(signal, ring is not None)
        induced = torch.zeros(
            (layout.induced_token.numel(), width), dtype=ball.mass.dtype, device=ball.mass.device
        )
        ring_edge = torch.zeros(
            (layout.ring_edge_token.numel(), width), dtype=ball.mass.dtype, device=ball.mass.device
        )
        match signal:
            case ContextSignal.ENDPOINT_INCIDENCE:
                pass  # neither kind of edge touches a query endpoint
            case ContextSignal.RETURN_MASS:
                if layout.induced_token.numel():
                    induced[:, 2] = ball.pair_mass
                if layout.ring_edge_token.numel():
                    assert ring is not None
                    ring_edge[:, 3] = ring.edge_mass
            case unreachable:
                assert_never(unreachable)
        induced_columns.append(induced)
        ring_columns.append(ring_edge)
    return incident, torch.cat(induced_columns, dim=1), torch.cat(ring_columns, dim=1)
