r"""The endpoint pass: a batch's exact walk entries between its tokens and the
query endpoints, on the training graph and carried onto the canonical one.

For a query $(u, v)$ with endpoint one-hots $U = [e_u, e_v]$ and a token $i$,
the pass reads $\alpha_i^{(a)} = e_i^{\top} M^a U$ for $a$ in $[0, K)$, the
token's endpoints averaged, and the query's blocks $B_a = U^{\top} M^a U$ for
$a$ in $[0, K]$, from the endpoints' columns expanded sparsely out of the CSR
and the stored rows of $M^2$ (`two_hop`). Two consumers read it: the probe
sketch's correction (`probe_factors`), which carries a token's probe row onto
the canonical graph through $\alpha_i$ and the blocks, and the query-frame
walk cells of the feature schema, whose signal is an endpoint of the query
and so has no table -- a different vector for every query.

The canonical edit is the rank-two $\Delta = U C V^{\top}$, and the Duhamel
expansion of $(M + \Delta)^k - M^k$ factors through it: for any row $x$,
$x^{\top} (M^c)^k Z = x^{\top} M^k Z + \sum_{a + b \le k - 1} x^{\top} M^a U\,
C H_{k-1-a-b}\, V^{\top} M^b Z$ with $H_t$ the query's coefficient sequence
built from its blocks. `edit_factors` builds $C$, the blocks in the edit's
coordinates and $H$; `edit_blocks` contracts them against a polynomial's
coefficients; `carry_entries` applies the identity with the endpoint one-hots
in place of $Z$, so the entries themselves land on the canonical graph, exact
to rounding.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from typing import assert_never, final

import torch
from jaxtyping import Float, Int
from torch import Tensor

from vephormer.link_prediction.config import ProbeOperatorName
from vephormer.link_prediction.features.basis import apply_post
from vephormer.link_prediction.features.spec import (
    BasisName,
    FeaturesConfig,
    PostName,
    StandardizeName,
    VectorName,
    resolve_spec,
    term_coefficients,
)
from vephormer.link_prediction.sparse.csr import expand_csr_rows
from vephormer.schema import TokenClass
from vephormer.two_hop import TwoHopRows, expand_step, inverse_degree, lookup

_QUERY_CHUNK: int = 1024
"""Queries per chunk of the endpoint expansion, bounding the expanded
neighbourhoods held at once to a chunk's."""


_DENSE_COLUMN_ELEMENTS: int = 2**26
"""The largest block of a chunk's endpoint columns, ``n`` by twice the chunk,
propagated dense rather than as sorted keys: a quarter gigabyte in fp32. The
columns of a graph this small fill within a few depths, where the keyed
expansion sorts what a dense product reads in place; every Planetoid graph is
under it and no OGB graph is."""


def _dense_step(
    x: Float[Tensor, "n columns"],
    adjacency: Tensor,
    degree: Float[Tensor, " n"],
    inv_degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
) -> Float[Tensor, "n columns"]:
    """``M x`` on dense columns, the operators as `two_hop.expand_step` spells
    them."""
    spread = torch.sparse.mm(adjacency, x)
    match operator:
        case "A":
            return spread
        case "P":
            return inv_degree[:, None] * spread
        case "D+A":
            return degree[:, None] * x + spread
        case "D-A":
            return degree[:, None] * x - spread
        case unreachable:
            assert_never(unreachable)


def _dense_endpoint_entries(
    edges: Int[Tensor, "B 2"],
    token_va: Int[Tensor, " T"],
    token_vb: Int[Tensor, " T"],
    token_query: Int[Tensor, " T"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    depth: int,
) -> tuple[Float[Tensor, "T K 2"], Float[Tensor, "B K_plus_1 2 2"], Float[Tensor, "T K 2 2"]]:
    """`endpoint_entries` with a chunk's endpoint columns held dense, one
    depth at a time: ``x[:, 2 q + c] = M^a e_{U_c}``, read at the tokens'
    vertices and at the query endpoints and stepped by one sparse product, so
    a depth costs the graph's edges times the chunk whatever the depth is."""
    device = edges.device
    n = degree.numel()
    n_queries = edges.size(0)
    n_tokens = token_va.numel()
    degree = degree.to(torch.float32)
    inv_degree = inverse_degree(degree)
    adjacency = torch.sparse_csr_tensor(
        crow, col, torch.ones(col.numel(), dtype=torch.float32, device=device), size=(n, n)
    )
    alpha = torch.zeros(n_tokens, depth, 2, dtype=torch.float32, device=device)
    ends = torch.zeros(n_tokens, depth, 2, 2, dtype=torch.float32, device=device)
    entries = torch.zeros(n_queries, depth + 1, 2, 2, dtype=torch.float32, device=device)
    side = torch.arange(2, device=device)
    for lo in range(0, n_queries, _QUERY_CHUNK):
        chunk = edges[lo : lo + _QUERY_CHUNK]
        width = chunk.size(0)
        tokens = torch.nonzero((token_query >= lo) & (token_query < lo + width)).squeeze(1)
        token_columns = 2 * (token_query[tokens] - lo)[:, None] + side
        query_columns = (2 * torch.arange(width, device=device)[:, None] + side)[:, None, :]
        va, vb = token_va[tokens][:, None], token_vb[tokens][:, None]
        x = torch.zeros(n, 2 * width, dtype=torch.float32, device=device)
        x[chunk.reshape(-1), torch.arange(2 * width, device=device)] = 1.0
        for a in range(depth + 1):
            entries[lo : lo + width, a] = x[chunk[:, :, None], query_columns]
            if a == depth:
                break
            left, right = x[va, token_columns], x[vb, token_columns]
            ends[tokens, a, 0] = left
            ends[tokens, a, 1] = right
            alpha[tokens, a] = 0.5 * (left + right)
            x = _dense_step(x, adjacency, degree, inv_degree, operator)
    return alpha, entries, ends


def _half_step(
    keys: Int[Tensor, " S"],
    values: Float[Tensor, " S"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    inv_degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    targets: Int[Tensor, " R"],
    query_of: Int[Tensor, " R"],
) -> Float[Tensor, "R 2"]:
    """``(M x)_t = sum_{y in N(t)} M_{ty} x_y`` at each target ``t`` for both
    columns of its query, the columns stored at one depth: the next depth
    read at the targets alone, costing their neighbourhoods, where
    materializing it would cost the columns' next neighbourhoods."""
    n = inv_degree.numel()
    row_of, flat = expand_csr_rows(crow, targets)
    at_neighbour = (2 * query_of[row_of]) * n + col[flat]
    found = torch.stack([lookup(keys, values, at_neighbour + c * n) for c in range(2)], dim=1)
    out = torch.zeros(targets.numel(), 2, dtype=values.dtype, device=values.device)
    match operator:
        case "A":
            weight = found
        case "P":
            weight = found * inv_degree[targets][row_of, None]
        case "D+A" | "D-A":
            weight = found if operator == "D+A" else -found
            # The diagonal term: the target's own entry times its degree.
            degree = torch.where(inv_degree > 0, 1.0 / inv_degree.clamp_min(1e-30), 0.0)
            at_self = (2 * query_of) * n + targets
            own = torch.stack([lookup(keys, values, at_self + c * n) for c in range(2)], dim=1)
            out = out + own * degree[targets][:, None]
        case unreachable:
            assert_never(unreachable)
    return out.index_add_(0, row_of, weight)


@torch.compiler.disable
def endpoint_entries(
    edges: Int[Tensor, "B 2"],
    token_va: Int[Tensor, " T"],
    token_vb: Int[Tensor, " T"],
    token_query: Int[Tensor, " T"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    depth: int,
    rows: TwoHopRows,
) -> tuple[Float[Tensor, "T K 2"], Float[Tensor, "B K_plus_1 2 2"], Float[Tensor, "T K 2 2"]]:
    """The exact entries of the powers in the endpoints' columns:
    ``alpha[t, a, c] = ((M^a)_{va_t U_c} + (M^a)_{vb_t U_c}) / 2`` for ``a`` in
    ``[0, K)``, ``entries[q, a, r, c] = (M^a)_{U_r U_c}`` for ``a`` in
    ``[0, K]``, and ``ends[t, a, s, c] = (M^a)_{v_t^s U_c}`` the two vertices'
    entries before the averaging, ``s`` naming ``va`` and ``vb``.

    The endpoints' columns are held through depth ``K - 2``: depth 1 is one
    expansion of the one-hots, depth 2 the stored rows of ``M^2`` gathered
    at the endpoints, and any depth beyond expanded from those per batch.
    The two depths above are read as steps rather than materialized: depth
    ``K - 1`` as one step of ``M`` from the held columns, at the tokens'
    distinct endpoints and at the query endpoints; and the block at ``K``
    as ``sum_x (M^{K-2})_{U_r x} (M^2)_{x U_c}``, the held column of ``U_r``
    turned by detailed balance against the stored column of ``U_c``, so no
    column deeper than the stored rows is ever expanded. Chunked over
    queries to bound what is held at once.

    A graph small enough that a chunk's columns fit dense
    (`_DENSE_COLUMN_ELEMENTS`) is propagated dense instead and reads no stored
    row: the same entries, to the rounding of a different summation order.

    Outside the compiled graph: sorts, searches and gathers of data-dependent
    size, which inductor has nothing to fuse and whose graph breaks around a
    host gather have produced kernels it could not compile.
    """
    if 2 * min(_QUERY_CHUNK, edges.size(0)) * degree.numel() <= _DENSE_COLUMN_ELEMENTS:
        return _dense_endpoint_entries(
            edges, token_va, token_vb, token_query, crow, col, degree, operator, depth
        )
    device = edges.device
    inv_degree = inverse_degree(degree)
    n = degree.numel()
    n_queries = edges.size(0)
    n_tokens = token_va.numel()
    alpha = torch.zeros(n_tokens, depth, 2, dtype=torch.float32, device=device)
    ends = torch.zeros(n_tokens, depth, 2, 2, dtype=torch.float32, device=device)
    entries = torch.zeros(n_queries, depth + 1, 2, 2, dtype=torch.float32, device=device)
    held = max(depth - 2, 0)
    """The deepest column held: the rows of ``M^2`` at depth 4, the one-hots
    at depth 2, expansions beyond the rows at depth 5 and up."""
    # A key is ``column * n + vertex`` with ``column < 2 * chunk``; 32-bit
    # keys where that range allows halve the traffic of the sorts and
    # searches, which is where the pass spends its time.
    key_dtype = torch.int32 if 2 * _QUERY_CHUNK * n < 2**31 else torch.int64
    bounds = [(lo, min(lo + _QUERY_CHUNK, n_queries)) for lo in range(0, n_queries, _QUERY_CHUNK)]
    # The next chunk's rows are gathered on a thread while this chunk's
    # entries are computed: the host side of a gather is a file read the
    # device does not wait on, and the device side is one asynchronous copy.
    prefetch = ThreadPoolExecutor(max_workers=1)
    pending = (
        prefetch.submit(rows.gather, edges[bounds[0][0] : bounds[0][1]].reshape(-1))
        if depth >= 2 and bounds
        else None
    )
    for index, (lo, hi) in enumerate(bounds):
        chunk = edges[lo:hi]
        width = hi - lo
        tokens = torch.nonzero((token_query >= lo) & (token_query < hi)).squeeze(1)
        token_local = token_query[tokens] - lo
        query_local = torch.arange(width, device=device)
        endpoints = chunk.reshape(-1)
        endpoint_query = torch.repeat_interleave(query_local, 2)
        # Column ``2 q + c`` holds ``e_{U_c}`` of the chunk's query ``q``; the
        # keys are strictly increasing since a vertex index is below ``n``.
        keys0 = (2 * query_local[:, None] + torch.arange(2, device=device)).reshape(-1) * n
        levels = [((keys0 + endpoints).to(key_dtype), torch.ones(2 * width, device=device))]
        if depth >= 2:
            # The stored rows, taken in column order, are sorted by construction.
            assert pending is not None
            row_of, x, value = pending.result()
            pending = (
                prefetch.submit(
                    rows.gather, edges[bounds[index + 1][0] : bounds[index + 1][1]].reshape(-1)
                )
                if index + 1 < len(bounds)
                else None
            )
            stored = ((row_of * n + x).to(key_dtype), value)
        if held >= 1:
            levels.append(expand_step(*levels[0], crow, col, inv_degree, operator))
        if held >= 2:
            levels.append(stored)
        for _ in range(3, held + 1):
            levels.append(expand_step(*levels[-1], crow, col, inv_degree, operator))
        for a, (keys, values) in enumerate(levels):
            for c in range(2):
                at_token = (2 * token_local + c) * n
                left = lookup(keys, values, at_token + token_va[tokens])
                right = lookup(keys, values, at_token + token_vb[tokens])
                ends[tokens, a, 0, c] = left
                ends[tokens, a, 1, c] = right
                alpha[tokens, a, c] = 0.5 * (left + right)
                at_query = (2 * query_local + c) * n
                for r in range(2):
                    entries[lo:hi, a, r, c] = lookup(keys, values, at_query + chunk[:, r])
        keys_held, values_held = levels[-1]
        step = partial(_half_step, keys_held, values_held, crow, col, inv_degree, operator)
        if depth == 1:
            entries[lo:hi, 1] = step(endpoints, endpoint_query).view(width, 2, 2)
            continue
        above = held + 1
        """``K - 1``: one step from the held columns, at each distinct
        (query, vertex) the tokens name -- a query's endpoints recur at every
        incident edge token."""
        pairs = torch.cat([token_local * n + token_va[tokens], token_local * n + token_vb[tokens]])
        distinct, inverse = torch.unique(pairs, return_inverse=True)
        at_distinct = step(distinct % n, torch.div(distinct, n, rounding_mode="floor"))
        count = tokens.numel()
        ends[tokens, above, 0] = at_distinct[inverse[:count]]
        ends[tokens, above, 1] = at_distinct[inverse[count:]]
        alpha[tokens, above] = 0.5 * (at_distinct[inverse[:count]] + at_distinct[inverse[count:]])
        entries[lo:hi, above] = step(endpoints, endpoint_query).view(width, 2, 2)
        # ``K``: ``(M^K)_{U_r U_c} = sum_x (M^{K-2})_{U_r x} (M^2)_{x U_c}``, the
        # held column of ``U_r`` read as a row -- ``(P^a)_{u x} = (d_x / d_u)
        # (P^a)_{x u}`` on the reversible walk, equal on the symmetric ``A``
        # -- against the stored column of ``U_c``.
        column = torch.div(keys_held, n, rounding_mode="floor").long()
        x_held = keys_held.long() - column * n
        match operator:
            case "A" | "D+A" | "D-A":
                turned = values_held
            case "P":
                turned = values_held * degree[x_held] * inv_degree[endpoints][column]
            case unreachable:
                assert_never(unreachable)
        query_of = torch.div(column, 2, rounding_mode="floor")
        keys2, values2 = stored
        for c in range(2):
            found = lookup(keys2, values2, (2 * query_of + c) * n + x_held)
            block = torch.zeros(2 * width, dtype=torch.float32, device=device)
            entries[lo:hi, depth, :, c] = block.index_add_(0, column, turned * found).view(width, 2)
    prefetch.shutdown()
    return alpha, entries, ends


@final
@dataclass(frozen=True)
class EndpointPass:
    """One batch's pass on one operator: every token's entries to the query
    endpoints and every query's blocks, on the training graph."""

    operator: ProbeOperatorName
    depth: int
    alpha: Float[Tensor, "T K 2"]
    """``e_i^T M^a U`` averaged over the token's endpoints, ``a`` in ``[0, K)``."""
    entries: Float[Tensor, "B K_plus_1 2 2"]
    """``entries[q, a, r, c] = (M^a)_{U_r U_c}``, ``a`` in ``[0, K]``."""
    ends: Float[Tensor, "T K 2 2"]
    """``ends[t, a, s, c] = (M^a)_{v_t^s U_c}``: the token's two vertices'
    entries, ``s`` the vertex and ``c`` the endpoint, whose mean is ``alpha``;
    what a pair carry between two vertices of the ball reads."""


def truncate_pass(computed: EndpointPass, depth: int) -> EndpointPass:
    """The same pass read to a shallower depth, for a consumer that needs
    less than the deepest one the batch was run for."""
    if depth > computed.depth:
        raise ValueError(f"the pass was run to depth {computed.depth}, not {depth}.")
    if depth == computed.depth:
        return computed
    return replace(
        computed,
        depth=depth,
        alpha=computed.alpha[:, :depth],
        entries=computed.entries[:, : depth + 1],
        ends=computed.ends[:, :depth],
    )


def run_endpoint_pass(
    edges: Int[Tensor, "B 2"],
    token_va: Int[Tensor, " T"],
    token_vb: Int[Tensor, " T"],
    token_query: Int[Tensor, " T"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    depth: int,
    rows: TwoHopRows,
) -> EndpointPass:
    """The pass for one batch on one operator; see `endpoint_entries`."""
    alpha, entries, ends = endpoint_entries(
        edges, token_va, token_vb, token_query, crow, col, degree, operator, depth, rows
    )
    return EndpointPass(operator=operator, depth=depth, alpha=alpha, entries=entries, ends=ends)


@final
@dataclass(frozen=True)
class EditFactors:
    """The query's side of the Duhamel identity, everything that does not
    depend on what is being carried: the edit's coefficient ``C``, the blocks
    ``V^T M^b U`` in the edit's coordinates, and the sequence ``H_t``."""

    edit_c: Float[Tensor, "B 2 2"]
    edit_b: Float[Tensor, "B K 2 2"]
    """``edit_b[q, b, d, c]``: the edit factor of depth ``b`` between the
    edit's coordinate ``d`` and endpoint ``c`` -- ``V^T M^b U`` for the probe
    matrix replaced by the endpoint one-hots."""
    edit_h: Float[Tensor, "B K 2 2"]
    """``H_t``, ``t`` in ``[0, K)``."""
    mask: Float[Tensor, "B 2"]
    """On ``P``, whether each endpoint keeps a positive degree on the
    canonical graph, ``mu_u`` and ``mu_v``; ones on ``A``."""
    delta: Float[Tensor, " B"]
    """The query's signed edit, ``+1``, ``-1`` or ``0``."""


def edit_factors(
    computed: EndpointPass,
    edges: Int[Tensor, "B 2"],
    delta: Float[Tensor, " B"],
    degree: Float[Tensor, " n"],
) -> EditFactors:
    r"""The edit's factors for every query of a pass, spelled per operator.

    On ``A`` the edit is $\delta (e_u e_v^{\top} + e_v e_u^{\top})$, so $C$ is
    $\delta$ times the swap and the blocks are the pass's own. On ``P`` the
    edit also renormalizes the two endpoints' rows, which the factorization
    absorbs into $C = \mathrm{diag}(1 / d_u^c, 1 / d_v^c)$ and blocks that
    mix depth ``b`` at the other endpoint with depth ``b + 1`` at the same,
    signed by $\delta$; an endpoint the subtractive edit isolates has no
    row to renormalize and its mask is zero.
    """
    entries = computed.entries
    depth = computed.depth
    device = entries.device
    u, v = edges[:, 0], edges[:, 1]
    match computed.operator:
        case "A":
            swap = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device)
            edit_c = delta[:, None, None] * swap
            edit_b = entries[:, :depth]
            mask = torch.ones(edges.size(0), 2, device=device)
        case "D+A" | "D-A":
            # The edit of the Laplacian: the degree change at both endpoints
            # on the diagonal, the adjacency change signed off it.
            sign = 1.0 if computed.operator == "D+A" else -1.0
            edit_c = delta[:, None, None] * torch.tensor([[1.0, sign], [sign, 1.0]], device=device)
            edit_b = entries[:, :depth]
            mask = torch.ones(edges.size(0), 2, device=device)
        case "P":
            d_u = degree[u] + delta
            d_v = degree[v] + delta
            mu_u = (d_u > 0).to(torch.float32)
            mu_v = (d_v > 0).to(torch.float32)
            c_u = torch.where(d_u > 0, 1.0 / d_u.clamp_min(1.0), -torch.ones_like(d_u))
            c_v = torch.where(d_v > 0, 1.0 / d_v.clamp_min(1.0), -torch.ones_like(d_v))
            edit_c = torch.diag_embed(torch.stack([c_u, c_v], dim=1))
            sign = delta[:, None, None, None]
            row0 = mu_u[:, None, None] * entries[:, :depth, 1] - entries[:, 1:, 0]
            row1 = mu_v[:, None, None] * entries[:, :depth, 0] - entries[:, 1:, 1]
            edit_b = sign * torch.stack([row0, row1], dim=2)
            mask = torch.stack([mu_u, mu_v], dim=1)
        case unreachable:
            assert_never(unreachable)
    n_queries = edges.size(0)
    eye = torch.eye(2, device=device).expand(n_queries, 2, 2)
    h_seq = [eye]
    for t in range(1, depth):
        h_seq.append(
            sum(edit_b[:, t - 1 - q] @ edit_c @ h_seq[q] for q in range(t))  # type: ignore[arg-type]
        )
    return EditFactors(
        edit_c=edit_c, edit_b=edit_b, edit_h=torch.stack(h_seq, dim=1), mask=mask, delta=delta
    )


def edit_blocks(
    gamma: Float[Tensor, "Hd K_plus_1"], factors: EditFactors, depth: int
) -> Float[Tensor, "B Hd K 2 2"]:
    """``G_s = sum_{t <= K-1-s} gamma_{s+1+t} C H_t`` for ``s`` in ``[0, K)``: the
    coefficient of ``alpha^(a) (.) beta^(b)`` at ``a + b = s`` for the
    polynomial with coefficients ``gamma``."""
    c_h = factors.edit_c[:, None] @ factors.edit_h
    return torch.stack(
        [
            sum(gamma[None, :, s + 1 + t, None, None] * c_h[:, None, t] for t in range(depth - s))
            for s in range(depth)
        ],
        dim=2,
    )


def carry_entries(
    computed: EndpointPass,
    factors: EditFactors,
    token_query: Int[Tensor, " T"],
) -> Float[Tensor, "T K 2"]:
    r"""Every token's entries to the query endpoints on the canonical graph,
    ``alpha`` carried by the identity with the endpoint one-hots in place of
    the probe: the correction of depth $k$ is
    $\sum_{a + b \le k - 1} \alpha_i^{(a)} C H_{k-1-a-b} (V^{\top} M^b U)$.
    Exact to rounding; a computed quantity, no graph."""
    depth = computed.depth
    alpha = computed.alpha
    n_tokens = alpha.size(0)
    if depth == 1:
        return alpha
    with torch.no_grad():
        # The two convolutions over depth of `carry_rows`, the right factor
        # the edit's own blocks, one column per endpoint.
        reach = depth - 1
        c_h = (factors.edit_c[:, None] @ factors.edit_h)[token_query, :reach]
        beta = factors.edit_b[token_query, :reach]
        outer = torch.zeros(n_tokens, reach, 2, 2, 2, device=alpha.device)
        for a in range(reach):
            outer[:, a:] += alpha[:, a, None, :, None, None] * beta[:, : reach - a, None]
        correction = torch.zeros(n_tokens, reach, 2, device=alpha.device)
        for lag in range(reach):
            correction[:, lag:] += (outer[:, : reach - lag] * c_h[:, lag, None, :, :, None]).sum(
                dim=(2, 3)
            )
        return torch.cat([alpha[:, :1], alpha[:, 1:] + correction], dim=1)


@final
@dataclass(frozen=True)
class QueryCell:
    """One query-frame walk cell as the model evaluates it from a carried
    pass: the entries at exponents ``[start, stop)``, or a recombination of
    them, through the cell's post, read as the ``query.u`` column, the
    ``query.v`` column, or their unordered pair."""

    label: str
    operator: ProbeOperatorName
    signal: VectorName
    start: int
    stop: int
    post: PostName
    standardize: StandardizeName
    recombination: tuple[tuple[float, ...], ...] | None = None
    """`spec.term_coefficients` of a recombined cell, its columns over the
    entries at ``[0, stop)``; absent, the window's entries are the columns."""
    signed: bool = False
    """Whether the post is read as its odd extension, as a Chebyshev column's is."""

    @property
    def width(self) -> int:
        columns = self.stop - self.start if self.recombination is None else len(self.recombination)
        return (2 if self.signal == VectorName.QUERY_PAIR else 1) * columns


@final
@dataclass(frozen=True)
class QueryCellPlan:
    """The query-frame cells of both token classes, in the inventories'
    order, and the pass depth each operator needs: the deepest exponent
    plus one, the entries a pass to depth ``K`` reading through ``K - 1``."""

    v: tuple[QueryCell, ...]
    e: tuple[QueryCell, ...]
    depths: dict[ProbeOperatorName, int]

    def cells(self, token_class: TokenClass) -> tuple[QueryCell, ...]:
        match token_class:
            case "v":
                return self.v
            case "e":
                return self.e
            case unreachable:
                assert_never(unreachable)

    def width(self, token_class: TokenClass) -> int:
        return sum(cell.width for cell in self.cells(token_class))


def _pass_operator(operator: str) -> ProbeOperatorName:
    match operator:
        case "A":
            return "A"
        case "P":
            return "P"
    raise ValueError(
        f"the endpoint pass runs on 'A' or 'P'; a query-frame cell names {operator!r}."
    )


def plan_query_cells(features: FeaturesConfig) -> QueryCellPlan | None:
    """The inventories' query-frame cells as the model's plan, or ``None``
    where neither class carries one."""
    cells: dict[TokenClass, list[QueryCell]] = {"v": [], "e": []}
    depths: dict[ProbeOperatorName, int] = {}
    for token_class in ("v", "e"):
        for spec in features.query_specs(token_class):
            operator = _pass_operator(spec.operator)
            cell = QueryCell(
                label=resolve_spec(spec, token_class),
                operator=operator,
                signal=spec.signal,
                start=spec.exponents.start,
                stop=spec.exponents.stop,
                post=spec.post,
                standardize=spec.standardize,
                recombination=term_coefficients(spec) if spec.recombined else None,
                signed=spec.basis == BasisName.CHEBYSHEV,
            )
            cells[token_class].append(cell)
            depths[operator] = max(depths.get(operator, 1), cell.stop)
    if not depths:
        return None
    return QueryCellPlan(v=tuple(cells["v"]), e=tuple(cells["e"]), depths=depths)


def lexicographic_pair(
    x_u: Float[Tensor, "T k"], x_v: Float[Tensor, "T k"]
) -> tuple[Float[Tensor, "T k"], Float[Tensor, "T k"]]:
    """The two vectors ordered lexicographically by depth, the larger first:
    the unordered pair as a canonical ordered one, lossless where a sort per
    depth would forget which readings share an endpoint. Ties at every
    depth leave the order as given, the two vectors being equal."""
    difference = x_u - x_v
    nonzero = difference != 0
    decided = nonzero.any(dim=1)
    first = nonzero.to(torch.int8).argmax(dim=1)
    lead = difference[torch.arange(x_u.size(0), device=x_u.device), first]
    u_first = (lead >= 0) | ~decided
    return torch.where(u_first[:, None], x_u, x_v), torch.where(u_first[:, None], x_v, x_u)


def query_cell_columns(
    carried: Float[Tensor, "T K 2"], cell: QueryCell, n: int
) -> Float[Tensor, "T width"]:
    """One cell's columns at every token from the carried entries: the
    exponent window or its recombination, the post, then the reading the
    signal names."""
    if cell.recombination is None:
        return read_entries(carried[:, cell.start : cell.stop], cell.signal, cell.post, n)
    rows = torch.tensor(cell.recombination, dtype=carried.dtype, device=carried.device)
    combined = torch.einsum("tmc,jm->tjc", carried[:, : cell.stop], rows)
    return read_entries(combined, cell.signal, cell.post, n, signed=cell.signed)


def read_entries(
    x: Float[Tensor, "T k 2"], signal: VectorName, post: PostName, n: int, *, signed: bool = False
) -> Float[Tensor, "T width"]:
    """Columns of entries to the two endpoints through ``post``
    (`link_prediction.features.basis.apply_post`), read as the ``query.u``
    column, the ``query.v`` column, or their unordered pair."""
    x = apply_post(x, post, n, signed=signed)
    match signal:
        case VectorName.QUERY_U:
            return x[:, :, 0]
        case VectorName.QUERY_V:
            return x[:, :, 1]
        case VectorName.QUERY_PAIR:
            first, second = lexicographic_pair(x[:, :, 0], x[:, :, 1])
            return torch.cat([first, second], dim=1)
    raise ValueError(f"{signal!r} is not a query-frame signal.")


def carry_reach(operator: ProbeOperatorName, depth: int) -> int:
    """The deepest exponent a pass to ``depth`` carries a pair entry to: on
    ``A`` the depth itself, the right factor being the other vertex's entries
    through ``depth - 1``; on ``P`` one less, since the edit's factorization
    reads the rows of ``P^b`` one depth deeper than the left side."""
    match operator:
        case "A" | "D+A" | "D-A":
            return depth
        case "P":
            return depth - 1
        case unreachable:
            assert_never(unreachable)


def carry_pair(
    x_alpha: Float[Tensor, "T K 2"],
    y_alpha: Float[Tensor, "T K 2"],
    y_degree: Float[Tensor, " T"],
    computed: EndpointPass,
    factors: EditFactors,
    token_query: Int[Tensor, " T"],
    edges: Int[Tensor, "B 2"],
    degree: Float[Tensor, " n"],
) -> Float[Tensor, "T reach_plus_1"]:
    r"""The correction that carries a pair entry $x^{\top} M^k y$ between two
    vertices of a query's ball onto the canonical graph, for $k$ in
    $[0, K)$: $\sum_{a + b \le k - 1} \alpha_x^{(a)} C H_{k-1-a-b} \beta_y^{(b)}$,
    the identity the sketch's rows and the endpoint entries are carried by,
    with $x$'s entries to the endpoints on the left and $y$'s on the right.
    On ``A`` the right factor is $y$'s entries themselves; on ``P`` it is the
    rows of $P^b$ at the endpoints read at $y$, which detailed balance gives
    from $y$'s entries and the degrees, mixed as the edit's factorization
    mixes them. Added to the on-``G`` value it gives the entry on the
    canonical graph exactly, so a table cell's deep columns need no closed
    form. Zero at $k = 0$; the columns run to `carry_reach`."""
    endpoints = edges[token_query]
    d_u, d_v = degree[endpoints[:, 0]], degree[endpoints[:, 1]]
    match computed.operator:
        case "A" | "D+A" | "D-A":
            # A symmetric operator: ``(M^b)_{U_d y} = (M^b)_{y U_d}``.
            y_rows = y_alpha
        case "P":
            # ``d_y (P^b)_{y u} = d_u (P^b)_{u y}`` on the reversible walk.
            ratio_u = torch.where(d_u > 0, y_degree / d_u.clamp_min(1.0), torch.zeros_like(d_u))
            ratio_v = torch.where(d_v > 0, y_degree / d_v.clamp_min(1.0), torch.zeros_like(d_v))
            y_rows = torch.stack(
                [y_alpha[:, :, 0] * ratio_u[:, None], y_alpha[:, :, 1] * ratio_v[:, None]], dim=2
            )
        case unreachable:
            assert_never(unreachable)
    return carry_rows(x_alpha, y_rows, computed, factors, token_query)


def carry_rows(
    x_alpha: Float[Tensor, "T K 2"],
    y_rows: Float[Tensor, "T K 2"],
    computed: EndpointPass,
    factors: EditFactors,
    token_query: Int[Tensor, " T"],
) -> Float[Tensor, "T reach_plus_1"]:
    r"""`carry_pair` with the right vector given by its propagated rows at the
    endpoints, ``y_rows[t, b, c] = (M^b y)_{U_c}``: what a global signal
    supplies from a per-graph table, and a vertex from its entries. On ``P``
    the rows are mixed as the edit's factorization mixes them, one depth
    deeper than the left side, which is why the reach is one less there."""
    depth = computed.depth
    reach = carry_reach(computed.operator, depth)
    n_tokens = x_alpha.size(0)
    device = x_alpha.device
    if reach < 1:
        return torch.zeros(n_tokens, 1, device=device)
    match computed.operator:
        case "A" | "D+A" | "D-A":
            # The edit's sign sits in ``C``.
            side = y_rows
        case "P":
            rows_u, rows_v = y_rows[:, :, 0], y_rows[:, :, 1]
            mask = factors.mask[token_query]
            # The same factorization as ``edit_b`` and the probe rows' edit:
            # the mixed rows, signed by the edit.
            y0 = mask[:, 0:1] * rows_v[:, : depth - 1] - rows_u[:, 1:]
            y1 = mask[:, 1:2] * rows_u[:, : depth - 1] - rows_v[:, 1:]
            side = factors.delta[token_query, None, None] * torch.stack([y0, y1], dim=2)
        case unreachable:
            assert_never(unreachable)
    # Depth ``k``'s correction is ``sum_{s <= k-1} <W_s, C H_{k-1-s}>`` with
    # ``W_s = sum_{a <= s} x^(a) (x) y^(s-a)``: two convolutions over depth,
    # each one launch per lag over every depth it reaches.
    c_h = (factors.edit_c[:, None] @ factors.edit_h)[token_query, :reach]
    x, y = x_alpha[:, :reach], side[:, :reach]
    outer = torch.zeros(n_tokens, reach, 2, 2, device=device)
    for a in range(reach):
        outer[:, a:] += x[:, a, None, :, None] * y[:, : reach - a, None, :]
    correction = torch.zeros(n_tokens, reach, device=device)
    for lag in range(reach):
        correction[:, lag:] += (outer[:, : reach - lag] * c_h[:, lag, None]).sum(dim=(2, 3))
    return torch.cat([torch.zeros(n_tokens, 1, device=device), correction], dim=1)


def global_signal(signal: VectorName, degree: Float[Tensor, " n"]) -> Float[Tensor, " n"]:
    r"""A global signal vector on a graph from its degrees: $\mathbf 1$, $d$,
    or the Adamic-Adar and Resource-Allocation weights, which
    ``link_prediction.features.precompute._SIGNAL_WEIGHTS`` owns."""
    from vephormer.link_prediction.features.precompute import _signal_weight_fn

    match signal:
        case VectorName.ONES:
            return torch.ones_like(degree)
        case VectorName.DEGREE:
            return degree
        case VectorName.INVERSE_DEGREE | VectorName.INVERSE_LOG_DEGREE:
            return _signal_weight_fn(signal.value)(degree)
    raise ValueError(f"{signal!r} is not a global signal.")


def propagate_signal(
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    signal: VectorName,
    depth: int,
) -> Float[Tensor, "n K"]:
    """The per-graph signal table ``(M^b psi)_w`` for ``b`` in ``[0, K)``: the
    right factor of a carry against a global signal, built once per graph
    with ``K - 1`` sparse products."""
    n = degree.numel()
    values = torch.ones(col.numel(), dtype=torch.float32, device=degree.device)
    adjacency = torch.sparse_csr_tensor(crow, col, values, size=(n, n))
    inv_degree = inverse_degree(degree)
    column = global_signal(signal, degree)[:, None]
    stack = [column]
    for _ in range(depth - 1):
        product = torch.sparse.mm(adjacency, stack[-1])
        match operator:
            case "A":
                stack.append(product)
            case "P":
                stack.append(product * inv_degree[:, None])
            case "D+A":
                stack.append(degree[:, None] * stack[-1] + product)
            case "D-A":
                stack.append(degree[:, None] * stack[-1] - product)
            case unreachable:
                assert_never(unreachable)
    return torch.cat(stack, dim=1)


def carry_alpha(
    alpha: Float[Tensor, "T K 2"],
    computed: EndpointPass,
    factors: EditFactors,
    token_query: Int[Tensor, " T"],
) -> Float[Tensor, "T K 2"]:
    """`carry_entries` for any entries to the endpoints, a token's own or one
    of its vertices'."""
    return carry_entries(replace(computed, alpha=alpha), factors, token_query)
