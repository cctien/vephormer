"""Shared signal, sensor and post-transform formulas for both task schemas.

The frame is relative to the token or query; task-specific cell registries
restrict which combinations have an evaluator. Importing this vocabulary
never imports tensor libraries.
"""

from typing import Literal, final

from vephormer.schema import OptionName


@final
class VectorName(OptionName):
    r"""Shared vector vocabulary for ``signal`` ($\psi$) and ``sensor`` ($\phi$).

    Each value is the formula for the vector it names, a bare vertex symbol
    meaning its standard-basis indicator. Convention: signal = propagated
    side, sensor = read side. The field names $\psi$ itself; $p_k(M)\psi$ is
    the *filtered* signal, which is what a readout evaluates at the sensor
    and what ``factored.py``'s kernels name.

    Every vector names its frame, and the frame of the signal is the cost
    model. A *global* signal (``1``, ``d``, ``1/d``, ``1/log(d)``) means one
    precomputed vector $p_k(M)\psi$ serves every query, an $O(1)$ lookup at
    the sensor plus the low-rank canonical-graph correction. A *self* signal
    (``self.mean``, ``self.u``, ``self.v``, ``self.sum``, ``self.diff``,
    ``self.sum/d``) is supported on the token's own vertices, so the readout
    is a matrix entry within the token, evaluated once per vertex or per
    undirected edge into a table. A *query* signal (``query.u``, ``query.v``,
    ``query.pair``) is supported on the query's endpoints, a different vector
    for every query, so the readout is computed per batch by the endpoint
    pass from the rows of $M^2$; at the query's own tokens the two frames
    coincide, which is where the distinction is invisible and why it is
    named. The sensor is always a self vector. For a symmetric operator
    $\phi^\top M^k \psi = \psi^\top M^k \phi$, so the builder may transpose
    sides for speed without changing feature identity.

    The two weights an E-token vector may carry sit on the side of the Levi
    walk they come from: the $1/2$ on the *sensor*, paid when an undirected
    walk leaves an edge node, and the $D^{-1}$ on the *signal*, paid when
    one enters an edge node. Folding both into one $(u+v)/(2d)$ signal would
    make the $1/2$ read as a property of that vector rather than of leaving
    an edge node, and hide that the two weights track different ends of the
    walk.

    The all-ones vector is quoted in YAML, ``signal: "1"``, since a bare
    ``1`` parses as an int; `WalkSpec` coerces that one scalar.
    """

    SELF_MEAN = "self.mean"
    r"""$\hat e_w$ at a vertex token, $(\hat e_u + \hat e_v)/2$ at an edge token: the
    token's own indicator, one spelling for both classes. At an edge the half is
    the Levi walk's step off an edge node."""

    SELF_U = "self.u"
    r"""$\hat e_u$: the edge token's own first endpoint; E-class only."""

    SELF_V = "self.v"
    r"""$\hat e_v$: the edge token's own second endpoint; E-class only."""

    SELF_SUM = "self.sum"
    r"""$\hat e_u + \hat e_v$: the swap-symmetric endpoint vector, the Levi edge
    node's indicator after one step; E-class only."""

    SELF_DIFF = "self.diff"
    r"""$\hat e_u - \hat e_v$: the swap-antisymmetric endpoint vector, the signed
    Levi edge node after one step; E-class only."""

    SELF_SUM_OVER_D = "self.sum/d"
    r"""$D^{-1}(\hat e_u + \hat e_v)$: the endpoint sum weighted by the Levi
    walk's step onto an edge node; signal side, E-class only."""

    SELF_V_OVER_D = "self.v/d"
    r"""$D^{-1}\hat e_v$: the edge token's own second endpoint over its degree;
    E-class only, signal side, against the sensor $\hat e_u$ on $P$. The
    readout $u^\top P^k v / d_v$ is the directed Levi walk's edge self-return,
    the off-diagonal entry between the endpoints one step short of the Levi
    depth $2(k+1)$, weighted by the far endpoint's inverse degree; by
    reversibility of $P$ it equals $v^\top P^k u / d_u$, so one undirected
    edge has one value, which is what admits it to the edge table."""

    QUERY_U = "query.u"
    r"""$\hat e_u$ of the query's first endpoint, at whatever token reads it;
    signal side, computed per query by the endpoint pass rather than from a
    table."""

    QUERY_V = "query.v"
    r"""$\hat e_v$ of the query's second endpoint, likewise."""

    QUERY_PAIR = "query.pair"
    r"""$\operatorname{sort}_{\mathrm{lex}}(x_u, x_v)$, the unordered pair of the
    ``query.u`` and ``query.v`` readings: the two depth vectors in
    lexicographic order by depth after the post, so the cell
    is invariant under relabeling the query's endpoints and lossless, where a
    sort per depth would forget which readings share an endpoint. Two columns
    per exponent; the one member that is not a bilinear form."""

    ONES = "1"
    r"""$\mathbf 1$: the all-ones vector; global, signal side."""

    DEGREE = "d"
    r"""$d$: the degree vector; global, signal side."""

    INVERSE_DEGREE = "1/d"
    r"""$1/d$, zero where $d = 0$: the Resource-Allocation weight at each
    vertex; global, signal side."""

    INVERSE_LOG_DEGREE = "1/log(d)"
    r"""$1/\log d$, zero where $d < 2$: the Adamic-Adar weight at each vertex,
    zero where the log would vanish or blow up; global, signal side."""

    DEGREE_ONE = "1[d=1]"
    r"""$\mathbf 1[d=1]$: the degree-one indicator; global, signal side."""

    DEGREE_TWO = "1[d=2]"
    r"""$\mathbf 1[d=2]$: the degree-two indicator; global, signal side."""

    DEGREE_THREE = "1[d=3]"
    r"""$\mathbf 1[d=3]$: the degree-three indicator; global, signal side."""

    DEGREE_FOUR = "1[d=4]"
    r"""$\mathbf 1[d=4]$: the degree-four indicator; global, signal side."""

    @property
    def frame(self) -> Literal["self", "query", "global"]:
        """Which vertices the vector is supported on: the token's own
        (``self``), the query's endpoints (``query``), or every vertex
        (``global``). The frame of the signal chooses the compute path."""
        if self.value.startswith("self."):
            return "self"
        if self.value.startswith("query."):
            return "query"
        return "global"


SensorName = Literal[
    VectorName.SELF_MEAN,
    VectorName.SELF_U,
    VectorName.SELF_V,
    VectorName.SELF_SUM,
    VectorName.SELF_DIFF,
]
r"""Sensor-side vocabulary: the members of `VectorName` valid as $\phi$.

The sensor is always endpoint-supported; the signal is free. With both
sides global, say $\phi = \psi = \mathbf 1$, the readout is a graph constant
plus a canonical-edit correction that varies with the endpoints only through
endpoint-supported readouts the space already exposes — redundant, not a
positional encoding of the token. Pinning the endpoint-supported side to the
sensor rather than the signal is a canonicalization: for a symmetric
operator transposition makes the two conventions the same feature set, and
this orientation reads as "the feature is read at the token" and puts the
cost class in one field.

There is deliberately no pooling of the two per-endpoint readouts
$a_u = (p_k(M)\psi)_u$ and $a_v = (p_k(M)\psi)_v$ beyond the sensor vector,
because a linear pooling already is one: $a_u + a_v$ is ``sensor: self.sum``
and $|a_u - a_v|$ is ``sensor: self.diff`` under ``post: log1p_abs``. A pooling with
the post interleaved before it, $|\log(1 + a_u) - \log(1 + a_v)|$, fuses
into no sensor vector under any post and is delegated to the model, which
recovers it from the two V-tokens through attention.
"""


@final
class PostName(OptionName):
    """The elementwise transform a kernel bakes into its readout.

    Part of feature identity: a cell is implemented with one post, and a spec
    naming another names an unimplemented feature rather than a variant.
    """

    NONE = "none"
    r"""$x$: the readout as computed."""

    LOG1P = "log1p"
    r"""$\log(1 + x)$: log-compressed, for a non-negative count-like readout."""

    LOG1P_ABS = "log1p_abs"
    r"""$\log(1 + |x|)$: log-compressed magnitude, for a signed readout whose
    sign the swap flips."""

    LOG1P_N = "log1p_n"
    r"""$\log(1 + n x)$ with $n$ the vertex count: log-compression of a walk
    probability, which is already of one scale but spread over decades; $n x$
    reads as multiples of the uniform mass $1/n$, so the transform behaves as
    ``log1p`` does on a count."""
