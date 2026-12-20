"""The per-graph tables the sampled token set gathers from, and how a gathered
row is carried onto the query's canonical.

A context token carries the inventory its class declares: a context vertex the
``features.v`` cells the endpoints carry, an incident edge the ``features.e``
cells the query edge carries. Both are read from a table evaluated once on
``G`` -- the V inventory at every self-pair ``(w, w)``, the E inventory at
every undirected edge ``(a, b)`` -- and gathered per batch through the class's
own input projection, which is what puts a context token on the same footing
as the query's.

A row read on ``G`` is not the row on the query's canonical ``G^c``: the
additive one ``G^+ = G u {(u, v)}`` adds the query edge where it is not
stored, the subtractive one ``G^- = G \\ {(u, v)}`` removes it where it is.
Either way any cell reading an endpoint's degree, or a walk through the query
edge, is a different number on ``G^c`` -- and a training positive, whose edge
is stored, reads the additive row already while a held-out one does not. Left
uncorrected, the difference is the label: the degree on an incident edge,
read on ``G``, cost the edge class its whole margin.

So a gathered row is corrected at the token, for every cell whose value on
``G^c`` is a closed form of the row itself and of what the token already
holds: the degrees of its own vertices and of the query's endpoints, the
query's signed edit ``delta`` (``canonical.canonical_delta``: ``+1`` where
the additive canonical adds the edge, ``-1`` where the subtractive one
removes it, ``0`` where the canonical is ``G``), and the sampler's incidence
bits. That is every degree, heuristic and clustering block, and every walk
cell at the depths where a walk can traverse the edited edge only through a
vertex the token names. The registries below are the whole list, one row per
cell and exponent, each spelled for either sign; a row is a formula or an
explicit "unchanged", so an exponent left out is a decision rather than an
oversight, and one left out at depth ``k <= 1`` -- where a cell is
degree-like -- is refused at plan time.

The two signs are not mirror images. A row that reads the other endpoint's
degree reads it on whichever graph holds the edge -- ``d_t + 1`` when the
edit adds it, ``d_t`` when it removes it -- so those rows carry
``delta * (d_t + gain)`` with ``gain`` one exactly on the additive edit. And
an extremum over a witness set has a closed form only in the direction that
grows the set: the maximum witness degree of an incident edge is known after
``t`` joins and unknown after ``t`` leaves, when the row does not hold the
runner-up. The plan therefore depends on the canonical: under ``minus`` the
incident edge's witness maximum and minimum are zeroed, and the context
edge's witness maximum joins its minimum among the columns read on ``G``.

Beyond those depths a walk needs an entry the token does not hold,
``t^T M^j w`` for the query's other endpoint ``t`` and a context vertex ``w``
that is not adjacent to it. The endpoint pass (`endpoint_pass`) holds exactly
those entries for every token of the ball through its depth, so a walk cell
on ``A``, ``P`` or the lazy walk, which is a polynomial of ``P``, is carried
onto the canonical by the Duhamel identity instead, `carried_corrections`, at
every exponent the cell's window names, the pass running as deep as
`TablePlan.carried_depths` asks: the closed forms are its shallow special
case. A global signal's right factor is the per-graph signal table
`endpoint_pass.propagate_signal`, its own move at the endpoints added where it
is a function of degree; a ``D^-1``-weighted signal reweights an endpoint's
term by its edited degree. What remains on closed forms is the ``log1p_abs``
cells, whose stored magnitude has lost the sign a shift needs. Nothing is
zeroed: a window past such a cell's closed forms,
`link_prediction.features.spec.TABLE_CLOSED_FORM_DEPTH`, is refused at plan
time and at config time alike, and the only columns a plan empties are the
subtractive
edit's witness extrema below. Those columns are zeroed rather than read on ``G``: a
walk from an incident edge through the query edge exists for a training
positive and not for a negative or a held-out positive, and read on ``G`` the
deep pair cells hand the model the label -- on PubMed the training loss fell
to 0.008 by epoch 20 against 0.067 without them while validation stayed at
2% (2026-09-04, ``gBP7``). A context token therefore carries its inventory
to the depth at which it can be carried onto ``G^+``, and nothing it cannot;
the plan lists the zeroed cells for the run log.

The formulas are checked against the kernels themselves: ``tests/
test_context_tables.py`` evaluates every cell on ``G`` and on ``G^+`` and on
``G^-`` and requires the corrected row to match, so a wrong closed form fails
there rather than training.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import comb
from typing import Final, Literal, assert_never, final

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from vephormer.endpoint_pass import (
    EditFactors,
    EndpointPass,
    carry_alpha,
    carry_pair,
    carry_rows,
    global_signal,
)
from vephormer.link_prediction.config import ProbeOperatorName
from vephormer.link_prediction.features.canonical import Canonical
from vephormer.link_prediction.features.precompute import _safe_inv, _signal_weight_fn
from vephormer.link_prediction.features.spec import (
    BasisName,
    DegreeSpec,
    FeaturesConfig,
    GramSpec,
    HeuristicSpec,
    LocalCCSpec,
    OperatorName,
    PostName,
    TokenClass,
    VectorName,
    WalkSpec,
    carried_by_pass,
    resolve_walk_cell,
    term_coefficients,
)
from vephormer.link_prediction.sparse.csr import csr_row_ids

# ---------------------------------------------------------------------------
# The edge table's index
# ---------------------------------------------------------------------------


def undirected_edge_index(
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
) -> tuple[Int[Tensor, "num_edges 2"], Int[Tensor, " nnz"]]:
    """The edge table's rows, and the row each CSR entry reads.

    Returns ``(edges, edge_row)``: ``edges[i] = (a, b)`` with ``a < b`` in CSR
    order, one row per undirected edge, and ``edge_row[p]`` the row of the
    entry at CSR position ``p`` -- its own for an upper entry, its transpose's
    for a lower one. One row per undirected edge rather than per entry, since
    every E cell is symmetric under the endpoint swap (``spec._check_vocabulary``
    admits nothing else on the class, and ``tests/test_context_tables.py``
    checks the table both ways round), so the table is half the size and the
    sampler's CSR position indexes it through this map.

    Needs the within-row-sorted CSR invariant ``FeaturePrecompute`` enforces:
    the upper entries' flat keys are then monotone and one ``searchsorted``
    places every lower entry.
    """
    n_nodes = crow.size(0) - 1
    row = csr_row_ids(crow)
    col = col.to(torch.long)
    upper = row < col
    if bool((row == col).any()):
        raise ValueError("the adjacency carries a self-loop; the edge table has no row for one.")
    edges = torch.stack([row[upper], col[upper]], dim=1)
    edge_row = torch.empty(row.size(0), dtype=torch.long, device=row.device)
    edge_row[upper] = torch.arange(edges.size(0), dtype=torch.long, device=row.device)
    upper_keys = edges[:, 0] * n_nodes + edges[:, 1]
    lower_keys = col[~upper] * n_nodes + row[~upper]
    if lower_keys.numel():
        pos = torch.searchsorted(upper_keys, lower_keys).clamp_max(max(edges.size(0) - 1, 0))
        if edges.size(0) == 0 or not bool((upper_keys[pos] == lower_keys).all()):
            raise ValueError(
                "the adjacency is not symmetric; every lower entry needs its transpose."
            )
        edge_row[~upper] = pos
    return edges, edge_row


# ---------------------------------------------------------------------------
# What a gathered row is corrected with
# ---------------------------------------------------------------------------


@final
@dataclass(frozen=True)
class VertexQuantities:
    """What a context vertex token holds about the query's edit.

    Every field is float32 of one shape, the token axis of the rows being
    corrected. ``delta`` is the query's signed edit, ``+1`` where ``G^+`` adds
    the edge and ``-1`` where ``G^-`` removes it; ``beta_u`` and ``beta_v``
    are the sampler's incidence bits, ``w in N(u)`` and ``w in N(v)``, which
    say whether the edit touches a neighbour of ``w``.
    """

    d_w: Tensor
    d_u: Tensor
    d_v: Tensor
    beta_u: Tensor
    beta_v: Tensor
    delta: Tensor


@final
@dataclass(frozen=True)
class EdgeQuantities:
    """What an incident-edge token ``(s, w)`` holds about the query's edit.

    ``s`` is the query endpoint the edge is incident to and ``t`` the other
    one, so the edit ``delta`` adds or removes ``(s, t)``; ``other`` is the
    sampler's bit for ``w in N(t)``, which decides whether ``t`` joins or
    leaves the witness set of ``(s, w)``. Same shape and dtype rule as
    `VertexQuantities`.
    """

    d_s: Tensor
    d_w: Tensor
    d_t: Tensor
    other: Tensor
    delta: Tensor


@final
@dataclass(frozen=True)
class ContextEdgeQuantities:
    """What an edge token ``(w, x)`` between two ball vertices holds about
    the query's edit.

    Neither end is an endpoint of the query, so the edit touches the row
    only through the endpoints' degrees: ``touches`` counts how many of
    ``u in N(w)``, ``v in N(w)``, ``u in N(x)``, ``v in N(x)`` hold, and
    ``u_witness`` / ``v_witness`` whether the endpoint is a common neighbour
    of ``w`` and ``x`` -- a witness of the pair whose degree the edit moves.
    Same shape and dtype rule as `VertexQuantities`.
    """

    d_w: Tensor
    d_x: Tensor
    d_u: Tensor
    d_v: Tensor
    touches: Tensor
    u_witness: Tensor
    v_witness: Tensor
    delta: Tensor


type _VertexEdit = Callable[[Tensor, VertexQuantities], Tensor]
type _EdgeEdit = Callable[[Tensor, EdgeQuantities], Tensor]
type _ContextEdgeEdit = Callable[[Tensor, ContextEdgeQuantities], Tensor]

_AA: Final = _signal_weight_fn("1/log(d)")
_RA: Final = _signal_weight_fn("1/d")


def _gain(delta: Tensor) -> Tensor:
    """One where the edit adds the edge, zero otherwise: the other endpoint's
    degree on the graph that holds the edge is ``d_t + gain``."""
    return (delta + delta * delta) / 2


def _weight_shift(q: VertexQuantities, weight: Callable[[Tensor], Tensor]) -> Tensor:
    """``sum_e beta_e (f(d_e + delta) - f(d_e))`` over the endpoints ``e``
    adjacent to ``w``: how a degree weight ``f`` of ``w``'s neighbours moves
    under the edit, zero where there is none. An endpoint of degree one
    whose only edge is the query's is adjacent to no ball vertex, so the
    subtractive edit never asks ``f`` at zero here."""
    shift_u = q.beta_u * (weight(q.d_u + q.delta) - weight(q.d_u))
    shift_v = q.beta_v * (weight(q.d_v + q.delta) - weight(q.d_v))
    return shift_u + shift_v


def _unchanged_v(x: Tensor, q: VertexQuantities) -> Tensor:
    return x


def _unchanged_e(x: Tensor, q: EdgeQuantities) -> Tensor:
    return x


def _unchanged_c(x: Tensor, q: ContextEdgeQuantities) -> Tensor:
    return x


_VERTEX_CELL_EDITS: dict[tuple[str, str, str, int], _VertexEdit] = {
    # (operator, signal, sensor, k) -> the cell's value on G^c, from its value
    # on G in the kernel's raw space (before ``post``) and the token's
    # quantities. Every self-return and every ones-signal at k <= 1 is a
    # function of w's own degree, which the edit leaves alone; everything
    # below is linear in the signed edit, since w is never an endpoint.
    ("(I+P)/2", "self.mean", "self.mean", 1): _unchanged_v,
    # ((I+P)/2)^2 at (w, w) is (1 + (P^2)_ww) / 4, and (P^2)_ww sums 1/(d_w d_z)
    # over w's neighbours.
    ("(I+P)/2", "self.mean", "self.mean", 2): lambda x, q: (
        x + _safe_inv(q.d_w) * _weight_shift(q, _safe_inv) / 4
    ),
    ("P", "self.mean", "self.mean", 1): _unchanged_v,
    ("P", "self.mean", "self.mean", 2): lambda x, q: (
        x + _safe_inv(q.d_w) * _weight_shift(q, _safe_inv)
    ),
    # (A^k)_ww is zero at k = 1 and d_w at k = 2, which the edit leaves alone;
    # at k = 3 it is twice the triangles at w, one more where w sees both
    # endpoints.
    ("A", "self.mean", "self.mean", 1): _unchanged_v,
    ("A", "self.mean", "self.mean", 2): _unchanged_v,
    ("A", "self.mean", "self.mean", 3): lambda x, q: x + 2 * q.delta * q.beta_u * q.beta_v,
    ("A", "1", "self.mean", 1): _unchanged_v,
    # w^T A^2 1 sums the degrees of w's neighbours; each endpoint among them
    # moves by the edit.
    ("A", "1", "self.mean", 2): lambda x, q: x + q.delta * (q.beta_u + q.beta_v),
    ("A", "1/log(d)", "self.mean", 0): _unchanged_v,
    ("A", "1/log(d)", "self.mean", 1): lambda x, q: x + _weight_shift(q, _AA),
    ("A", "1/d", "self.mean", 0): _unchanged_v,
    ("A", "1/d", "self.mean", 1): lambda x, q: x + _weight_shift(q, _RA),
    ("D+A", "self.mean", "self.mean", 1): _unchanged_v,
    ("D+A", "self.mean", "self.mean", 2): _unchanged_v,
    # (D+A)^3 at (w, w): the ADA term sums the neighbours' degrees, the AAA
    # term counts the triangles at w twice, and every other term reads d_w.
    ("D+A", "self.mean", "self.mean", 3): lambda x, q: (
        x + q.delta * (q.beta_u + q.beta_v + 2 * q.beta_u * q.beta_v)
    ),
    ("D+A", "1", "self.mean", 1): _unchanged_v,
    ("D+A", "1", "self.mean", 2): lambda x, q: x + 2 * q.delta * (q.beta_u + q.beta_v),
    ("D+A", "d", "self.mean", 0): _unchanged_v,
    ("D+A", "d", "self.mean", 1): lambda x, q: x + q.delta * (q.beta_u + q.beta_v),
    ("D-A", "self.mean", "self.mean", 1): _unchanged_v,
    ("D-A", "self.mean", "self.mean", 2): _unchanged_v,
    ("D-A", "self.mean", "self.mean", 3): lambda x, q: (
        x + q.delta * (q.beta_u + q.beta_v - 2 * q.beta_u * q.beta_v)
    ),
}


def _lazyp_edge(k: int, q: EdgeQuantities) -> Tensor:
    """``((s+w)/2)^T ((I+P)/2)^k (s+w)/d`` on ``G^c`` at ``k <= 1``, from the
    degrees alone: with ``P = D^-1 A`` the entries between two adjacent
    vertices are ``1/d`` of the row's vertex."""
    inv_s = _safe_inv(q.d_s + q.delta)
    inv_w = _safe_inv(q.d_w)
    if k == 0:
        return (inv_s + inv_w) / 2
    if k == 1:
        return (inv_s + inv_w + 2 * inv_s * inv_w) / 4
    raise ValueError(f"no closed form at k={k}")


_EDGE_CELL_EDITS: dict[tuple[str, str, str, int], _EdgeEdit] = {
    # (operator, signal, sensor, k) -> the cell's value on G^c at the incident
    # edge (s, w), from its value on G in the kernel's raw space and the
    # token's quantities. The edit adds or removes (s, t); w is adjacent to s
    # and never equal to t. Where a row reads t's degree, it reads it on the
    # graph holding the edge, d_t + gain; where it reads s's squared degree,
    # (d_s + delta)^2 - d_s^2 = delta (2 d_s + delta).
    ("(I+P)/2", "self.sum/d", "self.mean", 0): lambda x, q: _lazyp_edge(0, q),
    ("(I+P)/2", "self.sum/d", "self.mean", 1): lambda x, q: _lazyp_edge(1, q),
    ("P", "self.mean", "self.mean", 1): lambda x, q: (
        (_safe_inv(q.d_s + q.delta) + _safe_inv(q.d_w)) / 4
    ),
    # u^T P v/d_v is 1/(d_s d_w) at an edge, so the edit rescales it by s's
    # degree; multiplicative, so it holds in the n-scaled raw space its
    # ``log1p_n`` post hands the edit.
    ("P", "self.v/d", "self.u", 1): lambda x, q: x * q.d_s * _safe_inv(q.d_s + q.delta),
    # (1)^T A s+w is the two degrees; (1)^T A^2 s+w sums the neighbours' degrees
    # of each: t joins or leaves N(s) at its degree on the graph holding the
    # edge, w's neighbour s moves by the edit, and t does too if w is its
    # neighbour.
    ("A", "1", "self.sum", 1): lambda x, q: x + q.delta,
    ("A", "1", "self.sum", 2): lambda x, q: x + q.delta * (q.d_t + _gain(q.delta) + 1 + q.other),
    # Read through ``post: log1p_abs``, so the row holds |d_s - d_w| and the
    # corrected value is recomputed rather than shifted.
    ("A", "1", "self.diff", 1): lambda x, q: (q.d_s + q.delta - q.d_w).abs(),
    ("A", "self.v", "self.u", 1): _unchanged_e,
    # s^T A^2 w is the common-neighbour count, which t joins or leaves iff
    # w in N(t).
    ("A", "self.v", "self.u", 2): lambda x, q: x + q.delta * q.other,
    ("D+A", "self.sum", "self.sum", 1): lambda x, q: x + q.delta,
    # (D+A)^2 on e_s + e_w: D^2 gives the squared degrees, DA and AD each the
    # two degrees, A^2 the two degrees plus twice the common-neighbour count.
    ("D+A", "self.sum", "self.sum", 2): lambda x, q: (
        x + q.delta * (2 * q.d_s + q.delta + 3 + 2 * q.other)
    ),
    ("D+A", "d", "self.sum", 0): lambda x, q: x + q.delta,
    # d^T (D+A) s+w: each endpoint's squared degree plus its neighbours'
    # degrees summed.
    ("D+A", "d", "self.sum", 1): lambda x, q: (
        x + q.delta * (2 * q.d_s + q.delta + q.d_t + _gain(q.delta) + 1 + q.other)
    ),
    ("D-A", "self.diff", "self.diff", 1): lambda x, q: x + q.delta,
    ("D-A", "self.diff", "self.diff", 2): lambda x, q: (
        x + q.delta * (2 * q.d_s + q.delta + 3 - 2 * q.other)
    ),
}


_CONTEXT_EDGE_CELL_EDITS: dict[tuple[str, str, str, int], _ContextEdgeEdit] = {
    # (operator, signal, sensor, k) -> the cell's value on G^c at an edge
    # (w, x) between two ball vertices. Neither end's degree moves, no
    # common neighbour is gained or lost, and the edge to the query is at
    # least two steps away, so almost every low-depth cell holds; what moves
    # is a sum over neighbours' degrees where an endpoint is a neighbour,
    # linear in the signed edit.
    ("(I+P)/2", "self.sum/d", "self.mean", 0): _unchanged_c,
    ("(I+P)/2", "self.sum/d", "self.mean", 1): _unchanged_c,
    ("P", "self.mean", "self.mean", 1): _unchanged_c,
    ("P", "self.v/d", "self.u", 1): _unchanged_c,
    ("A", "1", "self.sum", 1): _unchanged_c,
    ("A", "1", "self.sum", 2): lambda x, q: x + q.delta * q.touches,
    ("A", "1", "self.diff", 1): _unchanged_c,
    ("A", "self.v", "self.u", 1): _unchanged_c,
    ("A", "self.v", "self.u", 2): _unchanged_c,
    ("D+A", "self.sum", "self.sum", 1): _unchanged_c,
    ("D+A", "self.sum", "self.sum", 2): _unchanged_c,
    ("D+A", "d", "self.sum", 0): _unchanged_c,
    ("D+A", "d", "self.sum", 1): lambda x, q: x + q.delta * q.touches,
    ("D-A", "self.diff", "self.diff", 1): _unchanged_c,
    ("D-A", "self.diff", "self.diff", 2): _unchanged_c,
}


# ---------------------------------------------------------------------------
# The plan: which columns of a class's row are rewritten, and how
# ---------------------------------------------------------------------------


@final
@dataclass(frozen=True)
class _WalkColumn:
    column: int
    post: PostName
    edit: Callable
    label: str


@final
@dataclass(frozen=True)
class _CarriedColumn:
    """A walk column the endpoint pass carries onto the canonical: the cell's
    sensor and signal as weights on the token's two vertices, so the
    correction is the bilinear expansion of `endpoint_pass.carry_pair` over
    them, combined over the pass's depths with ``coefficients`` -- a one-hot
    at the exponent for a cell on the pass's own operator, the binomial row
    of the lazy walk's expansion in ``P`` for a lazy cell. A ``weighted``
    signal carries ``D^-1`` on the canonical graph, so an endpoint's term is
    rescaled by its edited degree beside the carry."""

    column: int
    post: PostName
    operator: ProbeOperatorName
    coefficients: tuple[float, ...]
    sensor: tuple[float, float]
    signal: tuple[float, float]
    weighted: bool
    label: str
    global_signal: VectorName | None = None
    """A global signal's name where the column reads one; its rows come from
    the per-graph signal table rather than a vertex's entries, and its own
    shift at the endpoints under the edit is added."""
    inverse_degree_side: int | None = None
    """The token's vertex whose inverse degree weights the signal, for a
    ``y/d_y`` signal such as ``self.v/d``: the carried entry is rescaled by
    that vertex's degree on the canonical graph, edited where it is a query
    endpoint."""
    signed: bool = False
    """Whether the column holds its post's odd extension, as a Chebyshev
    column does (`features.basis.apply_post`)."""

    @property
    def reach(self) -> int:
        """The deepest pass exponent the column combines."""
        return len(self.coefficients) - 1


_SIDE_WEIGHTS: Final[dict[VectorName, tuple[float, float]]] = {
    VectorName.SELF_MEAN: (0.5, 0.5),
    VectorName.SELF_U: (1.0, 0.0),
    VectorName.SELF_V: (0.0, 1.0),
    VectorName.SELF_SUM: (1.0, 1.0),
    VectorName.SELF_DIFF: (1.0, -1.0),
}
"""A self-frame vector as weights on the token's first and second vertex; a
vertex token has one vertex twice, so its mean is the vertex itself."""


def _side_weights(signal: VectorName, summed: bool) -> tuple[float, float] | None:
    """The signal's weights on the token's two vertices before any degree
    weighting: the sum for a ``D^-1``-weighted sum and for a global signal,
    the second vertex for ``self.v/d``, the vector's own otherwise; ``None``
    where the signal is no self-frame vector."""
    if summed:
        return _SIDE_WEIGHTS[VectorName.SELF_SUM]
    if signal == VectorName.SELF_V_OVER_D:
        return _SIDE_WEIGHTS[VectorName.SELF_V]
    return _SIDE_WEIGHTS.get(signal)


def _pass_operator(operator: OperatorName) -> ProbeOperatorName:
    """The operator whose pass carries a cell: its own for ``A``, ``P`` and
    the two Laplacians, ``P`` for the lazy walk, which is a polynomial of it."""
    match operator:
        case OperatorName.ADJACENCY:
            return "A"
        case OperatorName.WALK | OperatorName.LAZY_WALK:
            return "P"
        case OperatorName.SIGNLESS_LAPLACIAN:
            return "D+A"
        case OperatorName.LAPLACIAN:
            return "D-A"
        case unreachable:
            assert_never(unreachable)


def _pass_coefficients(operator: OperatorName, k: int) -> tuple[float, ...]:
    """A cell's exponent ``k`` as coefficients over the pass's powers: the
    lazy walk's ``((I+P)/2)^k = sum_m C(k, m) P^m / 2^k``, else ``P^k`` or
    ``A^k`` itself."""
    if operator == OperatorName.LAZY_WALK:
        return tuple(comb(k, m) / 2**k for m in range(k + 1))
    return tuple(0.0 for _ in range(k)) + (1.0,)


RowKind = Literal["vertex", "incident_edge", "context_edge"]
"""Which token a gathered row lands on: a ball vertex, an edge between a
query endpoint and a ball vertex, or an edge between two ball vertices. The
first reads the V table, the other two the E table, and each has its own
closed forms. A second-ring vertex is a ``vertex`` row with both incidence
bits zero and a ring edge a ``context_edge`` row whose second vertex has
none (`ring_vertex_quantities`, `ring_edge_quantities`): the same plans read
them, and ``tests/test_context_tables.py`` asks the kernels of those rows
too."""


_WITNESS_MAX: Final = 2
_WITNESS_MIN: Final = 3
"""Offsets of the witness-degree maximum and minimum in ``compute_heur``'s
seven columns: count, degree sum, maximum, minimum, mean, AA, RA."""


@final
@dataclass(frozen=True)
class TablePlan:
    """How a gathered row of one kind is carried onto the query's canonical.

    ``walk`` holds one entry per corrected walk column; ``degree``,
    ``heuristic`` and ``local_cc`` the first column of each such block; and
    ``residual`` names what is left as read on ``G``, for the run log.
    ``corrected`` is the set of columns the plan rewrites, which is what the
    kernel test checks against. ``canonical`` decides the sign every row is
    evaluated with, and which witness extrema have a closed form at all.
    """

    kind: RowKind
    token_class: TokenClass
    canonical: Canonical
    width: int
    walk: tuple[_WalkColumn, ...]
    degree: tuple[int, ...]
    heuristic: tuple[int, ...]
    local_cc: tuple[int, ...]
    residual: tuple[str, ...]
    zeroed: tuple[int, ...]
    """The columns with no closed form, zeroed in every gathered row: the
    walk cells past their closed forms, and under ``minus`` the incident
    edge's witness extrema, which `correct_edge_rows` says why."""
    carried: tuple[_CarriedColumn, ...]
    """The walk columns the endpoint pass carries instead of a closed form:
    every self-frame cell on an operator the pass propagates, at every
    exponent from 1."""

    @property
    def signal_tables(self) -> set[tuple[ProbeOperatorName, VectorName]]:
        """The ``(operator, signal)`` tables the carried global-signal columns
        read."""
        return {
            (column.operator, column.global_signal)
            for column in self.carried
            if column.global_signal is not None
        }

    @property
    def carried_depths(self) -> dict[ProbeOperatorName, int]:
        """The pass depth each operator's carried columns need."""
        depths: dict[ProbeOperatorName, int] = {}
        for column in self.carried:
            # On ``A`` the right factor needs entries through ``reach - 1``
            # alone; on ``P``, and for a degree-weighted global signal whose
            # own move reads the carried entries at ``reach``, one more.
            shallow = column.operator == "A" and column.global_signal in (None, VectorName.ONES)
            needed = column.reach + (0 if shallow else 1)
            depths[column.operator] = max(depths.get(column.operator, 1), needed)
        return depths

    def _witness_columns(self, start: int) -> tuple[int, ...]:
        """Which of a heuristic block's seven columns the plan rewrites: an
        extremum over the witness set is a closed form only in the direction
        that grows the set, which is the additive edit, and only the maximum
        even then on an edge whose witnesses' degrees move rather than the
        set itself."""
        removes = self.canonical is Canonical.MINUS
        skipped: set[int] = set()
        match self.kind:
            case "incident_edge":
                if removes:
                    skipped = {_WITNESS_MAX, _WITNESS_MIN}
            case "context_edge":
                skipped = {_WITNESS_MAX, _WITNESS_MIN} if removes else {_WITNESS_MIN}
            case "vertex":
                pass
            case unreachable:
                assert_never(unreachable)
        return tuple(start + c for c in range(7) if c not in skipped)

    @property
    def corrected(self) -> frozenset[int]:
        columns: set[int] = {c.column for c in self.walk} | {c.column for c in self.carried}
        for start in self.degree:
            columns.update(range(start, start + 2))
        for start in self.heuristic:
            columns.update(self._witness_columns(start))
        columns.update(self.local_cc)
        return frozenset(columns)

    def describe(self) -> str:
        residual = ", ".join(self.residual) if self.residual else "none"
        return (
            f"{self.kind} rows ({self.token_class.upper()}-table): {len(self.corrected)} of "
            f"{self.width} columns carried onto {_canonical_name(self.canonical)}, "
            f"{len(self.carried)} through the endpoint pass; zeroed: {residual}"
        )


def _canonical_name(canonical: Canonical) -> str:
    match canonical:
        case Canonical.PLUS:
            return "G^+"
        case Canonical.MINUS:
            return "G^-"
        case Canonical.NONE:
            return "G (no edit)"
        case unreachable:
            assert_never(unreachable)


def _row_edits(kind: RowKind) -> tuple[TokenClass, dict[tuple[str, str, str, int], Callable]]:
    match kind:
        case "vertex":
            return "v", _VERTEX_CELL_EDITS
        case "incident_edge":
            return "e", _EDGE_CELL_EDITS
        case "context_edge":
            return "e", _CONTEXT_EDGE_CELL_EDITS
        case unreachable:
            assert_never(unreachable)


def plan_table_corrections(
    features: FeaturesConfig, kind: RowKind, canonical: Canonical
) -> TablePlan:
    """The plan for one kind of row, from the inventory its class carries and
    the canonical the run's query features are evaluated on -- one canonical
    for the query's tokens and its context, so a context row is carried onto
    the graph the query's own row is read on.

    Raises where a row would otherwise be read on ``G`` with the endpoint's
    degree in it: a Chebyshev cell, whose closed forms are spelled in the
    monomial basis only, or a cell at ``k <= 1`` the registry has no row for.
    """
    walk: list[_WalkColumn] = []
    degree: list[int] = []
    heuristic: list[int] = []
    local_cc: list[int] = []
    residual: list[str] = []
    zeroed: list[int] = []
    carried: list[_CarriedColumn] = []
    token_class, edits = _row_edits(kind)
    offset = 0
    for i, spec in enumerate(features.table_specs(token_class)):
        match spec:
            case WalkSpec():
                cell = resolve_walk_cell(spec, token_class)
                if spec.basis != "monomial" and not spec.recombined:
                    raise ValueError(
                        f"features.{token_class}[{i}] ({cell.label}) uses basis={spec.basis!r}, "
                        "which the context tables cannot carry onto the query's canonical: "
                        "the closed-form corrections are spelled in the monomial basis."
                    )
                # A self-frame cell on an operator the pass propagates is
                # carried by the pass at every exponent from 1, the closed forms
                # being its shallow special case; the other cells keep the
                # closed forms.
                pass_operator = _pass_operator(spec.operator)
                weighted = spec.signal == VectorName.SELF_SUM_OVER_D
                inverse_degree_side = 1 if spec.signal == VectorName.SELF_V_OVER_D else None
                is_global = spec.signal.frame == "global"
                signal_weights = _side_weights(spec.signal, weighted or is_global)
                # A ``log1p_abs`` column stores a magnitude, so a shift of the
                # signed value cannot be applied to it; those cells keep their
                # closed forms, which is the schema's `carried_by_pass`.
                passable = (
                    spec.sensor in _SIDE_WEIGHTS
                    and signal_weights is not None
                    and carried_by_pass(spec)
                    and (not weighted or spec.post == PostName.NONE)
                )
                if spec.recombined:
                    # Every column a fixed combination of the pass's powers,
                    # which only the carry reaches: no closed form is spelled
                    # for a combination.
                    if not passable:
                        raise ValueError(
                            f"features.{token_class}[{i}] ({cell.label}) is a recombination "
                            "of its terms, which only the endpoint pass carries onto the "
                            "canonical, and the pass does not carry this cell."
                        )
                    assert signal_weights is not None
                    for j, row in enumerate(term_coefficients(spec)):
                        reach = max(m for m, c in enumerate(row) if c != 0.0)
                        carried.append(
                            _CarriedColumn(
                                offset + j,
                                spec.post,
                                pass_operator,
                                row[: reach + 1],
                                _SIDE_WEIGHTS[spec.sensor],
                                signal_weights,
                                weighted,
                                f"{cell.label} {spec.combine.kernel}/{spec.basis} column {j}",
                                spec.signal if is_global else None,
                                inverse_degree_side,
                                signed=spec.basis == BasisName.CHEBYSHEV,
                            )
                        )
                    offset += spec.width
                    continue
                for j, k in enumerate(range(spec.exponents.start, spec.exponents.stop)):
                    if passable and k >= 1:
                        assert signal_weights is not None
                        carried.append(
                            _CarriedColumn(
                                offset + j,
                                spec.post,
                                pass_operator,
                                _pass_coefficients(spec.operator, k),
                                _SIDE_WEIGHTS[spec.sensor],
                                signal_weights,
                                weighted,
                                f"{cell.label} k={k}",
                                spec.signal if is_global else None,
                                inverse_degree_side,
                            )
                        )
                        continue
                    edit = edits.get((spec.operator, spec.signal, spec.sensor, k))
                    if edit is None:
                        raise ValueError(
                            f"features.{token_class}[{i}] ({cell.label}) at k={k} cannot be "
                            "carried onto the canonical at a context token: the pass does not "
                            "carry this cell and no closed form reaches this depth. Cut the "
                            'window, or read the depth through the sketch (sketch: "probes").'
                        )
                    if edit is _unchanged_v or edit is _unchanged_e or edit is _unchanged_c:
                        continue
                    walk.append(_WalkColumn(offset + j, spec.post, edit, f"{cell.label} k={k}"))
            case DegreeSpec():
                # Only an incident edge's row holds a query endpoint's degree.
                if kind == "incident_edge":
                    degree.append(offset)
            case HeuristicSpec():
                heuristic.append(offset)
                if kind == "incident_edge" and canonical is Canonical.MINUS:
                    zeroed.extend((offset + _WITNESS_MAX, offset + _WITNESS_MIN))
                    residual.append("heuristic witness max/min")
            case LocalCCSpec():
                local_cc.append(offset)
            case GramSpec():
                raise ValueError(
                    "a Gram is read through the sketch; no table carries it, and "
                    "`FeaturesConfig.table_specs` leaves it out."
                )
            case unreachable:
                assert_never(unreachable)
        offset += spec.width
    return TablePlan(
        kind,
        token_class,
        canonical,
        offset,
        tuple(walk),
        tuple(degree),
        tuple(heuristic),
        tuple(local_cc),
        tuple(residual),
        tuple(zeroed),
        tuple(carried),
    )


# ---------------------------------------------------------------------------
# Applying a plan to gathered rows
# ---------------------------------------------------------------------------


def _through_post(
    rows: Tensor, out: Tensor, column: _WalkColumn, edit_in_raw: Callable[[Tensor], Tensor]
) -> None:
    """Apply a raw-space edit to one column through the kernel's ``post``."""
    y = rows[..., column.column]
    match column.post:
        case PostName.NONE:
            out[..., column.column] = edit_in_raw(y)
        case PostName.LOG1P | PostName.LOG1P_ABS | PostName.LOG1P_N:
            # A ``log1p_n`` column hands the edit ``n x``, so its registered
            # closed forms are multiplicative or the identity.
            out[..., column.column] = edit_in_raw(y.expm1()).log1p()
        case unreachable:
            assert_never(unreachable)


def carried_corrections(
    plan: TablePlan,
    passes: dict[ProbeOperatorName, EndpointPass],
    factors: dict[ProbeOperatorName, EditFactors],
    token_index: Int[Tensor, " tokens"],
    va: Int[Tensor, " T"],
    vb: Int[Tensor, " T"],
    token_query: Int[Tensor, " T"],
    edges: Int[Tensor, "B 2"],
    degree: Float[Tensor, " n"],
    rows: Float[Tensor, "tokens width"],
    delta: Float[Tensor, " B"],
    signal_rows: dict[tuple[ProbeOperatorName, VectorName], Tensor],
) -> Float[Tensor, "tokens carried"]:
    r"""The raw-space corrections of a plan's carried columns at the tokens
    ``token_index`` names, in the plan's order.

    A column is the bilinear expansion of the pair carry over the token's two
    vertices, weighted as the cell's sensor and signal weight them and
    combined over the pass's depths by the column's coefficients. A weighted
    signal, $D^{-1}$ of the endpoint sum, is corrected per vertex $y$:
    $\sum_y s_y (B_y + c_y) / d^c_y$ with $B_y$ the on-``G`` term and $c_y$
    its carry, where a vertex that is a query endpoint has its degree edited
    and its $B_y$ read from the pass, and the other vertex's $B_y$ is what
    the stored value leaves once the endpoint's term is taken out.
    """
    if not plan.carried:
        return torch.zeros(token_index.numel(), 0, device=token_index.device)
    query = token_query[token_index]
    vertices = (va[token_index], vb[token_index])
    pairs: dict[tuple[ProbeOperatorName, int, int], Tensor] = {}
    ends = {operator: passes[operator].ends[token_index] for operator in plan.carried_depths}

    def pair(operator: ProbeOperatorName, x_side: int, y_side: int) -> Tensor:
        """The carry between two of the token's vertices, computed at first
        use: a plan's columns read few of the four, and a vertex token, whose
        two vertices are one, reads one."""
        if plan.kind == "vertex":
            x_side, y_side = 0, 0
        key = (operator, x_side, y_side)
        if key not in pairs:
            pairs[key] = carry_pair(
                ends[operator][:, :, x_side],
                ends[operator][:, :, y_side],
                degree[vertices[y_side]],
                passes[operator],
                factors[operator],
                query,
                edges,
                degree,
            )
        return pairs[key]

    columns = []
    for column in plan.carried:
        weights = torch.tensor(column.coefficients, device=token_index.device)

        def combine(t: Tensor, weights: Tensor = weights) -> Tensor:
            return t[:, : weights.numel()] @ weights

        # The shift lands in the space `_apply_carried` adds it in: ``n``
        # times the raw one under ``log1p_n``, which `_inverse_degree_shift`
        # scales itself.
        scale = degree.numel() if column.post == PostName.LOG1P_N else 1.0
        if column.global_signal is not None:
            columns.append(
                scale
                * _global_shift(
                    column,
                    passes[column.operator],
                    factors[column.operator],
                    token_index,
                    query,
                    edges,
                    degree,
                    delta,
                    signal_rows[(column.operator, column.global_signal)],
                    combine,
                )
            )
            continue

        def carry_to(
            y_side: int, column: _CarriedColumn = column, combine: Callable = combine
        ) -> Tensor:
            """The carry of the sensor against vertex ``y`` alone."""
            return sum(
                x_weight * combine(pair(column.operator, x_side, y_side))
                for x_side, x_weight in enumerate(column.sensor)
                if x_weight
            )

        if column.inverse_degree_side is not None:
            columns.append(
                _inverse_degree_shift(
                    column, vertices, edges, degree, delta, query, rows[:, column.column], carry_to
                )
            )
            continue
        if not column.weighted:
            total = sum(
                y_weight * carry_to(y_side)
                for y_side, y_weight in enumerate(column.signal)
                if y_weight
            )
            columns.append(scale * total)
            continue
        columns.append(
            _weighted_shift(
                column,
                passes[column.operator],
                token_index,
                query,
                vertices,
                edges,
                degree,
                delta,
                rows[:, column.column],
                carry_to,
            )
        )
    return torch.stack(columns, dim=1)


def _global_shift(
    column: _CarriedColumn,
    computed: EndpointPass,
    factors: EditFactors,
    token_index: Tensor,
    query: Tensor,
    edges: Tensor,
    degree: Tensor,
    delta: Tensor,
    table: Tensor,
    combine: Callable[[Tensor], Tensor],
) -> Tensor:
    r"""The shift of a column against a global signal $\psi$: the carry of the
    sensor against $\psi$'s propagated rows at the endpoints, plus the
    signal's own move where it is a function of degree, $\sum_c
    \Delta\psi_{U_c}\, x^{\top} (M^c)^k e_{U_c}$, read off the sensor's carried
    entries to the endpoints."""
    assert column.global_signal is not None
    ends = computed.ends[token_index]
    endpoints = edges[query]
    y_rows = torch.stack([table[endpoints[:, 0]], table[endpoints[:, 1]]], dim=2)
    """``(T, K, 2)``: ``(M^b psi)_{U_c}``."""
    total = torch.zeros(token_index.numel(), device=degree.device)
    signed = delta[query]
    on_g = global_signal(column.global_signal, degree)
    d_end = degree[endpoints]
    shift_psi = torch.stack(
        [
            global_signal(column.global_signal, d_end[:, c] + signed) - on_g[endpoints[:, c]]
            for c in range(2)
        ],
        dim=1,
    )
    """``(T, 2)``: the signal's move at each endpoint under the edit."""
    for x_side, x_weight in enumerate(column.sensor):
        if not x_weight:
            continue
        x_alpha = ends[:, :, x_side]
        total = total + x_weight * combine(carry_rows(x_alpha, y_rows, computed, factors, query))
        if bool((shift_psi != 0).any()):
            carried = carry_alpha(x_alpha, computed, factors, query)
            """``(T, K, 2)``: ``x^T (M^c)^a e_{U_c}`` for ``a`` in ``[0, K)``."""
            for c in range(2):
                total = total + x_weight * shift_psi[:, c] * combine(carried[:, :, c])
    return total


def _inverse_degree_shift(
    column: _CarriedColumn,
    vertices: tuple[Tensor, Tensor],
    edges: Tensor,
    degree: Tensor,
    delta: Tensor,
    query: Tensor,
    stored: Tensor,
    carry_to: Callable[[int], Tensor],
) -> Tensor:
    """The shift of a column whose signal is one vertex over its degree,
    ``x^T M^k y / d_y``: the on-``G`` entry is the stored value times
    ``d_y``, the carry moves the entry, and ``y``'s degree is read on the
    canonical graph, edited where ``y`` is a query endpoint. Returned in the
    space `_apply_carried` adds it in, ``n`` times the raw shift under a
    ``log1p_n`` post."""
    side = column.inverse_degree_side
    assert side is not None
    n = degree.numel()
    raw = _raw_value(stored, column.post, n, column.signed)
    y = vertices[side]
    d_y = degree[y]
    query_edges = edges[query]
    is_endpoint = (y == query_edges[:, 0]) | (y == query_edges[:, 1])
    edited = torch.where(is_endpoint, d_y + delta[query], d_y)
    new = (raw * d_y + carry_to(side)) * _safe_inv(edited)
    scale = n if column.post == PostName.LOG1P_N else 1.0
    return scale * (new - raw)


def _expm1(stored: Tensor, signed: bool) -> Tensor:
    """``expm1`` of a log-compressed column, of its magnitude where the
    column holds the odd extension, ``sign(x) log(1 + |x|)``."""
    return torch.sign(stored) * stored.abs().expm1() if signed else stored.expm1()


def _raw_value(stored: Tensor, post: PostName, n: int, signed: bool = False) -> Tensor:
    """A stored column back in the kernel's raw space."""
    match post:
        case PostName.NONE:
            return stored
        case PostName.LOG1P:
            return _expm1(stored, signed)
        case PostName.LOG1P_N:
            return _expm1(stored, signed) / n
        case PostName.LOG1P_ABS:
            raise ValueError("a magnitude has no raw value to shift.")
        case unreachable:
            assert_never(unreachable)


def _weighted_shift(
    column: _CarriedColumn,
    computed: EndpointPass,
    token_index: Tensor,
    query: Tensor,
    vertices: tuple[Tensor, Tensor],
    edges: Tensor,
    degree: Tensor,
    delta: Tensor,
    stored: Tensor,
    carry_to: Callable[[int], Tensor],
) -> Tensor:
    """The shift of a ``D^-1``-weighted column: an endpoint vertex's term
    reweighted by its edited degree, the other vertex's carried at its own.
    The endpoint's on-``G`` term comes from the pass -- the sensor's vertices'
    entries to that endpoint, combined as the column combines depths -- and
    the other vertex's from what the stored value leaves."""
    weights = torch.tensor(column.coefficients, device=stored.device)
    signed = delta[query]
    ends = computed.ends[token_index]
    query_edges = edges[query]
    total = torch.zeros_like(stored)
    remainder = stored.clone()
    other: list[int] = []
    for y_side, y_weight in enumerate(column.signal):
        if not y_weight:
            continue
        y = vertices[y_side]
        d_y = degree[y]
        is_u = y == query_edges[:, 0]
        is_v = y == query_edges[:, 1]
        is_endpoint = is_u | is_v
        if not bool(is_endpoint.any()):
            other.append(y_side)
            continue
        # The on-G term at the endpoint: sum_x x_w (M^m)_{x, y} over the
        # sensor's vertices, from their entries to endpoint ``c``.
        c = torch.where(is_u, 0, 1)
        on_g = sum(
            x_weight
            * (ends[torch.arange(ends.size(0)), :, x_side, c][:, : weights.numel()] @ weights)
            for x_side, x_weight in enumerate(column.sensor)
            if x_weight
        )
        edited = torch.where(is_endpoint, d_y + signed, d_y)
        term = y_weight * (on_g + carry_to(y_side)) * _safe_inv(edited)
        base = y_weight * on_g * _safe_inv(d_y)
        total = total + torch.where(is_endpoint, term, torch.zeros_like(term))
        remainder = remainder - torch.where(is_endpoint, base, torch.zeros_like(base))
        if not bool(is_endpoint.all()):
            other.append(y_side)
        # A vertex that is an endpoint on some tokens and not on others is
        # handled per token below through ``remainder``.
        continue
    # The vertices that are not endpoints keep their degree; their on-G terms
    # are what ``remainder`` holds, and only the carry moves them.
    non_endpoint_shift = torch.zeros_like(stored)
    for y_side, y_weight in enumerate(column.signal):
        if not y_weight:
            continue
        y = vertices[y_side]
        is_endpoint = (y == query_edges[:, 0]) | (y == query_edges[:, 1])
        shift = y_weight * carry_to(y_side) * _safe_inv(degree[y])
        non_endpoint_shift = non_endpoint_shift + torch.where(
            is_endpoint, torch.zeros_like(shift), shift
        )
    return total + remainder + non_endpoint_shift - stored


def _apply_carried(rows: Tensor, out: Tensor, plan: TablePlan, carried: Tensor | None) -> None:
    """Add the pass's corrections to the carried columns, in raw space
    through each column's post."""
    if not plan.carried:
        return
    if carried is None:
        raise ValueError(
            f"the plan carries {len(plan.carried)} columns through the endpoint pass and "
            "no corrections were given; `carried_corrections` computes them."
        )
    for i, column in enumerate(plan.carried):
        y = rows[..., column.column]
        shift = carried[..., i]
        match column.post:
            case PostName.NONE:
                out[..., column.column] = y + shift
            case PostName.LOG1P | PostName.LOG1P_N if column.signed:
                linear = _expm1(y, signed=True) + shift
                out[..., column.column] = torch.sign(linear) * linear.abs().log1p()
            case PostName.LOG1P | PostName.LOG1P_N:
                # A ``log1p_n`` column holds ``log(1 + n x)`` and its shift
                # arrives as ``n`` times the raw one, so both posts add alike.
                out[..., column.column] = (y.expm1() + shift).log1p()
            case PostName.LOG1P_ABS:
                raise ValueError(
                    f"{column.post} is not a post a carried column takes: a magnitude loses "
                    "the sign a shift needs."
                )
            case unreachable:
                assert_never(unreachable)


def correct_vertex_rows(
    rows: Float[Tensor, "tokens dim_v"],
    plan: TablePlan,
    q: VertexQuantities,
    carried: Float[Tensor, "tokens carried"] | None = None,
) -> Float[Tensor, "tokens dim_v"]:
    """Gathered vertex-table rows carried onto the query's canonical; the
    columns the plan carries through the endpoint pass take ``carried``."""
    if plan.kind != "vertex" or rows.size(-1) != plan.width:
        raise ValueError(f"rows of width {rows.size(-1)} against a {plan.describe()}")
    out = rows.clone()
    if plan.zeroed:
        out[..., list(plan.zeroed)] = 0.0
    for column in plan.walk:
        _through_post(rows, out, column, lambda x, edit=column.edit: edit(x, q))
    _apply_carried(rows, out, plan, carried)
    for start in plan.local_cc:
        # The edit closes or opens the triangle (w, u, v) exactly where w is
        # adjacent to both endpoints; d_w is then at least 2.
        denominator = (q.d_w * (q.d_w - 1.0)).clamp_min(1.0)
        out[..., start] = rows[..., start] + 2.0 * q.delta * q.beta_u * q.beta_v / denominator
    return out


def correct_edge_rows(
    rows: Float[Tensor, "tokens dim_e"],
    plan: TablePlan,
    q: EdgeQuantities,
    carried: Float[Tensor, "tokens carried"] | None = None,
) -> Float[Tensor, "tokens dim_e"]:
    """Gathered edge-table rows of the incident edges carried onto the
    query's canonical.

    The edit adds or removes one witness, ``t``, from ``(s, w)`` exactly where
    ``w`` is adjacent to ``t``, at ``t``'s degree on the graph holding the
    edge; the standing witnesses are neither ``s`` nor ``t``, so their degrees
    hold. The count, the sum and the weighted sums follow either way. The
    extrema follow only when ``t`` joins: after it leaves, the new maximum or
    minimum is the runner-up, which the row does not hold, so under ``minus``
    the plan zeroes those two columns rather than read them on ``G``, where a
    stored edge's witness set holds ``t`` and a held-out one's does not.
    """
    if plan.kind != "incident_edge" or rows.size(-1) != plan.width:
        raise ValueError(f"rows of width {rows.size(-1)} against a {plan.describe()}")
    out = rows.clone()
    if plan.zeroed:
        out[..., list(plan.zeroed)] = 0.0
    for column in plan.walk:
        _through_post(rows, out, column, lambda x, edit=column.edit: edit(x, q))
    _apply_carried(rows, out, plan, carried)
    d_s = q.d_s + q.delta
    for start in plan.degree:
        out[..., start] = d_s + q.d_w
        out[..., start + 1] = (d_s - q.d_w).abs()
    for start in plan.heuristic:
        joins = q.delta * q.other
        d_t = q.d_t + _gain(q.delta)
        cn, deg_sum, deg_max, deg_min, _, aa, ra = (rows[..., start + c] for c in range(7))
        cn_new = cn + joins
        sum_new = deg_sum + joins * d_t
        out[..., start] = cn_new
        out[..., start + 1] = sum_new
        if plan.canonical is not Canonical.MINUS:
            out[..., start + _WITNESS_MAX] = torch.maximum(deg_max, joins * d_t)
            out[..., start + _WITNESS_MIN] = torch.where(
                joins > 0, torch.where(cn > 0, torch.minimum(deg_min, d_t), d_t), deg_min
            )
        out[..., start + 4] = torch.where(
            cn_new > 0, sum_new / cn_new.clamp_min(1.0), torch.zeros_like(cn_new)
        )
        out[..., start + 5] = aa + joins * _AA(d_t)
        out[..., start + 6] = ra + joins * _RA(d_t)
    return out


def correct_context_edge_rows(
    rows: Float[Tensor, "tokens dim_e"],
    plan: TablePlan,
    q: ContextEdgeQuantities,
    carried: Float[Tensor, "tokens carried"] | None = None,
) -> Float[Tensor, "tokens dim_e"]:
    """Gathered edge-table rows of the edges among ball vertices carried onto
    the query's canonical.

    The witness set of ``(w, x)`` is unchanged by the edit; what moves is the
    degree of an endpoint that is in it. The count holds, and the sum and
    the weighted sums move by the witness's shift under either sign. An
    extremum follows only in the direction its witness's degree moves: the
    maximum after a raise is the larger of itself and the raised degree, and
    the minimum after a raise, or either after a lowering, may be the
    runner-up the row does not hold. Those columns are read on ``G`` and the
    plan leaves them out of ``corrected``; the difference against the
    canonical row is one endpoint's degree by one, not the edge's presence.
    """
    if plan.kind != "context_edge" or rows.size(-1) != plan.width:
        raise ValueError(f"rows of width {rows.size(-1)} against a {plan.describe()}")
    out = rows.clone()
    if plan.zeroed:
        out[..., list(plan.zeroed)] = 0.0
    for column in plan.walk:
        _through_post(rows, out, column, lambda x, edit=column.edit: edit(x, q))
    _apply_carried(rows, out, plan, carried)
    for start in plan.heuristic:
        cn, deg_sum, deg_max, _, _, aa, ra = (rows[..., start + c] for c in range(7))
        u_shift = q.u_witness * q.delta
        v_shift = q.v_witness * q.delta
        sum_new = deg_sum + u_shift + v_shift
        out[..., start + 1] = sum_new
        if plan.canonical is not Canonical.MINUS:
            out[..., start + _WITNESS_MAX] = torch.maximum(
                deg_max,
                torch.maximum(
                    q.u_witness * u_shift * (q.d_u + 1.0), q.v_witness * v_shift * (q.d_v + 1.0)
                ),
            )
        out[..., start + 4] = torch.where(cn > 0, sum_new / cn.clamp_min(1.0), torch.zeros_like(cn))
        out[..., start + 5] = (
            aa
            + q.u_witness * (_AA(q.d_u + q.delta) - _AA(q.d_u))
            + q.v_witness * (_AA(q.d_v + q.delta) - _AA(q.d_v))
        )
        out[..., start + 6] = (
            ra
            + q.u_witness * (_RA(q.d_u + q.delta) - _RA(q.d_u))
            + q.v_witness * (_RA(q.d_v + q.delta) - _RA(q.d_v))
        )
    return out


def vertex_quantities(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    degree: Float[Tensor, " n"],
    delta: Float[Tensor, " B"],
) -> VertexQuantities:
    """The quantities of every ball vertex, flat, ``delta`` being the query's
    signed edit (``canonical.canonical_delta``)."""
    endpoint_degree = degree[edges.to(torch.long)]
    return VertexQuantities(
        degree[vertex],
        endpoint_degree[query, 0],
        endpoint_degree[query, 1],
        bits[:, 0].to(degree.dtype),
        bits[:, 1].to(degree.dtype),
        delta[query],
    )


def incident_edge_quantities(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    incident_context: Int[Tensor, " I"],
    incident_side: Int[Tensor, " I"],
    degree: Float[Tensor, " n"],
    delta: Float[Tensor, " B"],
) -> EdgeQuantities:
    """The quantities of every incident edge ``(endpoint_side, w)``, flat, in
    the order ``subgraph_tokens.assemble_tokens`` enumerates them."""
    endpoint_degree = degree[edges.to(torch.long)]
    q = query[incident_context]
    return EdgeQuantities(
        endpoint_degree[q, incident_side],
        degree[vertex[incident_context]],
        endpoint_degree[q, 1 - incident_side],
        bits[incident_context, 1 - incident_side].to(degree.dtype),
        delta[q],
    )


def context_edge_quantities(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    pair_i: Int[Tensor, " P"],
    pair_j: Int[Tensor, " P"],
    degree: Float[Tensor, " n"],
    delta: Float[Tensor, " B"],
) -> ContextEdgeQuantities:
    """The quantities of every edge between two ball vertices, flat."""
    endpoint_degree = degree[edges.to(torch.long)]
    q = query[pair_i]
    b = bits.to(degree.dtype)
    return ContextEdgeQuantities(
        degree[vertex[pair_i]],
        degree[vertex[pair_j]],
        endpoint_degree[q, 0],
        endpoint_degree[q, 1],
        b[pair_i].sum(1) + b[pair_j].sum(1),
        b[pair_i, 0] * b[pair_j, 0],
        b[pair_i, 1] * b[pair_j, 1],
        delta[q],
    )


def ring_vertex_quantities(
    edges: Int[Tensor, "B 2"],
    ring_query: Int[Tensor, " R"],
    ring_vertex: Int[Tensor, " R"],
    degree: Float[Tensor, " n"],
    delta: Float[Tensor, " B"],
) -> VertexQuantities:
    """The quantities of every second-ring vertex, flat: a vertex token whose
    incidence bits are both zero, since it neighbours neither endpoint.

    The vertex plan then reads it exactly. Every closed form in
    `_VERTEX_CELL_EDITS` is the identity at zero bits, which is right: a
    closed walk from a vertex two steps from the query through a query
    endpoint has at least four steps, so no self-return through depth 3
    moves under the edit. What does move at depth 2 -- a walk to an endpoint
    against a global signal whose weight there changes -- the pass carries
    through `carried_corrections`, as it does for a ball vertex.
    """
    bits = torch.zeros((ring_vertex.numel(), 2), dtype=torch.bool, device=ring_vertex.device)
    return vertex_quantities(edges, ring_query, ring_vertex, bits, degree, delta)


def ring_edge_quantities(
    edges: Int[Tensor, "B 2"],
    query: Int[Tensor, " C"],
    vertex: Int[Tensor, " C"],
    bits: Bool[Tensor, "C 2"],
    ring_vertex: Int[Tensor, " R"],
    edge_w: Int[Tensor, " L"],
    edge_x: Int[Tensor, " L"],
    degree: Float[Tensor, " n"],
    delta: Float[Tensor, " B"],
) -> ContextEdgeQuantities:
    """The quantities of every ring edge ``(w, x)``, ``w`` a ball vertex and
    ``x`` a ring vertex, flat, in the ring's edge order.

    A context edge whose second vertex has no incidence: ``touches`` counts
    ``w``'s alone, and neither endpoint is a witness of the pair, since ``x``
    neighbours neither. The context-edge plan then reads it exactly, its
    closed forms and the pass alike; the pass is what carries the depth-3
    entry from ``w`` to ``x``, whose walk through an endpoint reads that
    endpoint's degree.
    """
    endpoint_degree = degree[edges.to(torch.long)]
    q = query[edge_w]
    b = bits.to(degree.dtype)
    zero = torch.zeros(edge_w.numel(), dtype=degree.dtype, device=degree.device)
    return ContextEdgeQuantities(
        degree[vertex[edge_w]],
        degree[ring_vertex[edge_x]],
        endpoint_degree[q, 0],
        endpoint_degree[q, 1],
        b[edge_w].sum(1),
        zero,
        zero,
        delta[q],
    )
