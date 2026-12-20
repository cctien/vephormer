r"""Declarative feature/PE specification for Vephormer tokens.

This module defines the user-facing schema for the per-token structural
feature inventory: which features each token class (V or E) carries, and
what each feature *is*. A walk feature is a bilinear readout

$$\phi^\top p_k(M)\,\psi \qquad \text{for each } k \text{ in } \texttt{exponents},$$

named by its design axes — every axis value is the formula itself, so a
config line reads as the math it computes:

- ``operator``: which base-graph operator $M$ is iterated (`OperatorName`).
- ``basis``: the polynomial family $p_k$ — monomial $M^k$ or Chebyshev
  $T_k$ of the rescaled operator (`BasisName`).
- ``signal``: $\psi$ — the *propagated* side (`VectorName`).
- ``sensor``: $\phi$ — the *read* side (`SensorName`).
- ``exponents``: which powers of $M$ to read, half-open $[\text{start}, \text{stop})$.
- ``combine``: the window's terms as columns, or one fixed-weight sum of
  them, a truncated PageRank, Katz or heat kernel (`CombineName`).
- ``post`` / ``standardize``: elementwise post-transform baked into the
  kernel, and the train-time standardization class (`PostName`,
  `StandardizeName`).

Each axis is a closed set whose members carry their own formula in the
docstring beneath them, and the reference renders the axes and the
implemented cells from this module, so the vocabulary is read from the
schema rather than from a table kept beside it.

Signal and sensor each name exactly ONE vector from a shared vocabulary —
no value configures both sides. Swap symmetry of E-token features is
validated on the $(\phi, \psi, M)$ triple. The model layer reuses the
letter $\phi$ for the assembled per-token feature vectors (``phi_u`` /
``phi_v`` / ``phi_e`` in ``tokenize.TokenFeatures`` and ``model.py``);
that $\phi$ is the transformer's input vector, not this sensor vector.

The fields are not peers in what they decide, which is worth holding on
to when reading an ablation. ``operator``, ``signal``, ``sensor`` and
``exponents`` fix the stack's *content* — its span, hence what is
representable at all. ``basis`` is a *coordinate* on that content: at
equal depth the change of basis is triangular and invertible, so it
moves the numbers a model sees without moving what they span, and the
input projection can absorb it. ``post`` is the one field that leaves
the bilinear class outright. ``standardize`` names the normalization
class whose stats are fitted from data at train time; it conditions
the numbers, not the design. Only a content field can change what is
representable; a coordinate field can only change how easily a model
reaches it. The same stratification rules a fixed spectral filter bank
out as an extension: a bank of truncation degree at most $K$ is, per
scale, a fixed linear recombination $\sum_k c_k T_k(M)$ of the stack the
depth range already spans, so committing to one is committing to fixed
coefficients the input projection would otherwise learn — a prior or a
compression, never more content. ``combine`` is that commitment, one row of
fixed coefficients over the window.

There are no stored feature names anywhere: display labels are the
plain-math rendering of the axes (``w^T A^k 1`` = read at the token's
vertex $w$ the depth-$k$ $A$-propagation of the all-ones vector), and code
identifiers are the mechanical slug of the same axes
(``walk_adj_ones_w``) — see `WalkCell.label` and `WalkCell.slug`. Kernel
functions carry the slug as their name (``compute_walk_adj_ones_w``), so a
label in a log, a dispatch branch, and a kernel implementation are one
grep apart by construction.

The schema is a *closed vocabulary, not a DSL*: every spec must resolve
to an implemented kernel cell in `_WALK_CELLS`. Unregistered
combinations fail loud at config-validation time with a listing of the
implemented cells. Compute-strategy knobs (``canonical``,
``feature_compute_path``, chunking) stay global on the experiment
config — they are not feature identity.

``endpoint`` is two words that must not be confused, since the code needs
both. ``endpoint: int`` names one of the query's two vertices, ``0 = u``
and ``1 = v`` -- the $p_0$/$p_1$ of the endpoint-power tensors and the
trailing size-2 axis of a both-endpoint ``(B, K, 2)`` result;
``tokenize._eval_spec`` passes ``None`` for E-class specs, which have no
endpoint to choose between. *Endpoint-supported* describes a signal or
sensor vector instead: supported on the token's endpoint set, the single
vertex $w$ for a V-token and the pair $\{u, v\}$ for the E-token, as
against a *global* vector fixed by the graph alone. The two words stay
distinct because the few-hot vocabulary is a complete normal form, not a
restriction: any dependence of a vector on the query reduces to a few-hot
vector on that set, since a polynomial dressing $q(M)\hat e_w$ of an
endpoint indicator is absorbed by the depth range, the endpoint span
$\{\hat e_u, \hat e_v\}$ decomposes under the swap into exactly
$\hat e_u + \hat e_v$ and $\hat e_u - \hat e_v$ up to a scale
standardization absorbs, and the query dependence a canonical edit puts
into a global weight splits into a global part plus a few-hot correction.
So *query-dependent* is the hypothesis and *endpoint-supported* the
conclusion.

Neither is the token class. A V-token readout is evaluated at one vertex
and so runs once per ``endpoint``; an E-token readout pools both at once.

This module is deliberately free of torch imports so config validation
stays cheap; kernel bindings live in `vephormer.link_prediction.tokenize`.
"""

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Final, Literal, assert_never, final

from pydantic import Field, field_validator, model_validator

from vephormer.feature_schema import PostName, SensorName, VectorName
from vephormer.schema import (
    BasisName,
    EdgeLiftTerm,
    ExponentPair,
    ExponentRange,
    OptionName,
    StrictModel,
    TokenClass,
)

TOKEN_CLASSES: tuple[TokenClass, ...] = ("v", "e")
"""Both classes, V first, which is the order every per-class listing follows."""

FeatureComputePath = Literal["fused", "factored"]
"""The two walk-kernel implementations, named once (here, since this module is
torch-free) so the config field and every tokenize boundary carry the same
closed set rather than ``str``."""


@final
class OperatorName(OptionName):
    r"""The operator axis, each member spelled as its defining formula with
    the diagonal term (degree or identity) first — the literature's
    $Q = D + A$, $L = D - A$.

    Every operator is a matrix on the *base graph* — the canonical graph
    $G^c$, before the Levi construction. Three of them are the vertex block
    of an even power of a Levi operator, which is what pairs a V-cell with an
    E-cell: writing the Levi operator off-diagonally as
    $M_L = \begin{pmatrix} 0 & X \\ Y & 0 \end{pmatrix}$, even powers are
    block diagonal, $M_L^{2k} = \operatorname{diag}((XY)^k, (YX)^k)$, and
    the intertwining $(YX)^{k+1} = Y (XY)^k X$ compiles the E-block's
    diagonal at the query's edge node to a base-graph bilinear form with one
    incidence factor on each side. With $R$ the incidence matrix, $B$ the
    signed incidence, and $s = \hat e_u + \hat e_v$, $r = \hat e_u - \hat e_v$:

    - Levi adjacency, $X = R$, $Y = R^\top$: $XY = RR^\top = D + A$, and
      both absorbed factors are $R\hat e_{(u,v)} = s$.
    - signed Levi adjacency, $X = B$, $Y = B^\top$: $XY = BB^\top = D - A$,
      both absorbed factors $\pm r$, the sign cancelling in the quadratic form.
    - Levi walk, $X = D^{-1}R$, $Y = R^\top/2$: $XY = (I + P)/2$, and the
      factors differ per side, $s^\top/2$ on the sensor and $D^{-1}s$ on the
      signal.

    In every pair the V-cell at exponent $k$ is Levi depth $2k$ and the
    E-cell at exponent $k$ is Levi depth $2(k+1)$, the one-exponent offset
    the paired windows carry. Two things are deliberately not Levi
    powers: $A$ itself, since $A = (D + A) - D$ and $D$ alone is not a Levi
    power, and the signed vector $\hat e_u - \hat e_v$, since an edge node's
    indicator reduces only to the sum. That is why the schema is stated on
    the base graph: it is the normal form in which every implemented cell,
    Levi-derived or not, is expressible directly.

    $P$ and $(I + P)/2$ are one *compute family*: both read the shared raw
    $P^m$ endpoint-power tensor (`P_POWER_FAMILY`), the lazy stack being the
    binomial expansion $((I+P)/2)^k = 2^{-k}\sum_m \binom{k}{m} P^m$, a
    triangular and invertible recoding of the raw one at equal depth. $P$
    therefore carries only the self-return cells, the directed Levi edge
    return and the endpoint entries, the lazy operator carrying the rest of
    the family. Under ``basis: chebyshev`` both read $T_k(P)$, the lazy
    operator's exact rescale $2x - 1$ being $P$, so the lazy and raw
    self-returns are one feature in that basis.

    The Chebyshev rescale `BasisName` names is per-operator: $(I+P)/2$ has
    spectrum in $[0, 1]$ and takes the exact $2x - 1$, which gives $T_k(P)$,
    while $A$, $D + A$ and $D - A$ need a $\lambda_{\max}$ estimate.
    """

    ADJACENCY = "A"
    r"""$A$: the adjacency of the canonical base graph."""

    SIGNLESS_LAPLACIAN = "D+A"
    r"""$D + A = R R^\top = A_L^2\big|_V$: the signless Laplacian, the vertex
    block of the squared Levi adjacency."""

    LAPLACIAN = "D-A"
    r"""$D - A = B B^\top$: the combinatorial Laplacian, the vertex block of the
    squared signed Levi adjacency."""

    LAZY_WALK = "(I+P)/2"
    r"""$(I + P)/2 = P_L^2\big|_V$: the lazy random walk, the vertex block of the
    squared Levi walk. One power is two Levi steps, and its self-return readout
    is the lazy RWPE."""

    WALK = "P"
    r"""$P = D^{-1} A$: the row-stochastic random walk, whose self-return
    readouts are the textbook RWPE. It carries only those, the lazy operator
    carrying the rest of the family."""


P_POWER_FAMILY: tuple[OperatorName, ...] = (OperatorName.WALK, OperatorName.LAZY_WALK)
"""Operators whose kernels are coefficient tables over the shared raw
$P^m$ endpoint-power propagation."""


@final
class StandardizeName(OptionName):
    r"""The train-time normalization class of one feature block.

    The statistics $\mu$ and $\sigma$ are fitted per dimension on the train
    split and ride into the model as buffers, so the class conditions the
    numbers without touching the design. Each dimension is log-compressed at
    most once: a spec pairing a ``log1p`` post with ``signed_log1p_zscore``
    is rejected.
    """

    IDENTITY = "identity"
    r"""$x$: unnormalized."""

    ZSCORE = "zscore"
    r"""$(x - \mu)/\sigma$: z-scored per dimension."""

    SIGNED_LOG1P_ZSCORE = "signed_log1p_zscore"
    r"""$\big(\operatorname{sign}(x)\log(1 + |x|) - \mu\big)/\sigma$: signed
    log-compression, then z-scored; for a block whose kernel applies no post."""


@final
class CombineName(OptionName):
    r"""How a walk feature's terms over its window reach the token.

    Every member is a fixed linear map of the corrected terms
    $x_k = \varphi^\top M^k \psi$ for $k$ in the window $[a, b)$, applied in
    the raw space before ``post``. The canonical edit is linear in each term,
    so the combination of the corrected terms is the combination on the
    canonical graph, and editability is the terms' own.
    """

    NONE = "none"
    r"""$(x_a, \dots, x_{b-1})$: every term its own column, the identity."""

    PERSONALIZED_PAGERANK = "ppr"
    r"""$\sum_{k=a}^{b-1} \alpha (1 - \alpha)^k\, \varphi^\top P^k \psi$: one
    column, the window's truncation of the personalized PageRank
    $\alpha \big(I - (1 - \alpha) P\big)^{-1}$ read between $\varphi$ and
    $\psi$; on ``P`` alone."""

    KATZ = "katz"
    r"""$\sum_{k=a}^{b-1} \beta^k\, \varphi^\top A^k \psi$ with
    $\beta = c / \lambda_{\max}(A)$: one column, the window's truncation of
    the Katz series $(I - \beta A)^{-1}$, which converges for $c < 1$; on
    ``A`` alone."""

    HEAT = "heat"
    r"""$e^{-t} \sum_{k=a}^{b-1} \frac{t^k}{k!}\, \varphi^\top P^k \psi$: one
    column, the truncation of the heat kernel $e^{-t L}$ of the random-walk
    Laplacian $L = I - P$ at the window's top power of $P$; on ``P`` alone.

    $I$ and $P$ commute, so $e^{-t(I - P)} = e^{-t} e^{t P}$ exactly, and this
    is that series' partial sum: Poisson weights, all positive, so a readout
    of non-negative entries stays non-negative under every ``post``, with a
    remainder of at most the Poisson tail $e^{-t} \sum_{k \ge b} t^k / k!$,
    0.019 at $t = 1$, $b = 4$. The Taylor series in $L$ cut at the same degree
    is another degree-$(b-1)$ polynomial in $P$ with signed weights, whose
    remainder is bounded only by $\sum_{j \ge b} (2t)^j / j!$, 1.06 there,
    since $\sigma(L) \subseteq [0, 2]$."""


@final
class TermsCombine(StrictModel):
    """`CombineName.NONE`: the terms as they are."""

    kernel: Literal[CombineName.NONE] = CombineName.NONE


@final
class PersonalizedPageRankCombine(StrictModel):
    """`CombineName.PERSONALIZED_PAGERANK`."""

    kernel: Literal[CombineName.PERSONALIZED_PAGERANK]
    alpha: float = Field(gt=0.0, lt=1.0)
    """The restart probability; outside $(0, 1)$ the weights are not a
    geometric distribution."""

    def weight(self, k: int) -> float:
        return self.alpha * (1.0 - self.alpha) ** k


@final
class KatzCombine(StrictModel):
    r"""`CombineName.KATZ`, with $\beta$ spelled as a fraction of the graph's
    spectral radius beside the radius itself. The run checks ``lambda_max``
    against its training graph before anything is computed
    (`FeaturePrecompute.adjacency_spectral_radius`), so a value copied from
    another graph is refused rather than read."""

    kernel: Literal[CombineName.KATZ]
    beta_lambda_max: float = Field(gt=0.0, lt=1.0)
    r"""$c = \beta \lambda_{\max}(A)$; the Katz series converges for $c < 1$."""
    lambda_max: float = Field(gt=0.0)
    r"""$\lambda_{\max}(A)$ of the run's training graph."""

    @property
    def beta(self) -> float:
        return self.beta_lambda_max / self.lambda_max

    def weight(self, k: int) -> float:
        return self.beta**k


@final
class HeatCombine(StrictModel):
    """`CombineName.HEAT`."""

    kernel: Literal[CombineName.HEAT]
    t: float = Field(gt=0.0)
    """The diffusion time; at zero the kernel is the identity."""

    def weight(self, k: int) -> float:
        return math.exp(-self.t) * self.t**k / math.factorial(k)


WalkCombine = Annotated[
    TermsCombine | PersonalizedPageRankCombine | KatzCombine | HeatCombine,
    Field(discriminator="kernel"),
]


def _combine_operator(combine: WalkCombine) -> OperatorName | None:
    """The operator a weighted combination is defined on, ``None`` for the terms."""
    match combine:
        case TermsCombine():
            return None
        case PersonalizedPageRankCombine() | HeatCombine():
            return OperatorName.WALK
        case KatzCombine():
            return OperatorName.ADJACENCY
        case unreachable:
            assert_never(unreachable)


def chebyshev_in_monomials(k_max: int) -> tuple[tuple[int, ...], ...]:
    """Rows ``c`` with ``T_k(x) = sum_m c[k][m] x^m`` for ``k`` in
    ``[0, k_max]``, each of length ``k_max + 1``: the integer table
    `basis._chebyshev_coeffs_in_monomial` holds as a tensor, here torch-free
    for the schema."""
    rows: list[list[int]] = [[1] + [0] * k_max]
    if k_max >= 1:
        rows.append([0, 1] + [0] * (k_max - 1))
    for k in range(2, k_max + 1):
        rows.append([2 * a - b for a, b in zip([0, *rows[k - 1][:-1]], rows[k - 2], strict=True)])
    return tuple(tuple(row) for row in rows)


_GLOBAL_VECTORS: frozenset[VectorName] = frozenset(
    {
        VectorName.ONES,
        VectorName.DEGREE,
        VectorName.INVERSE_DEGREE,
        VectorName.INVERSE_LOG_DEGREE,
    }
)

_SWAP_SYMMETRIC_ENDPOINT: frozenset[VectorName] = frozenset(
    {
        VectorName.SELF_SUM,
        VectorName.SELF_MEAN,
        VectorName.SELF_SUM_OVER_D,
    }
)
"""E-side vectors supported on the endpoints that are invariant under u <-> v.

``u-v`` is antisymmetric, so it pairs only with itself; these two pair with
each other as well, which is what admits ``((u+v)/2)^T ((I+P)/2)^k (u+v)/d`` --
the Levi e-node self-return, whose ``2`` is the edge node's own degree."""

_OPERATOR_SLUG: dict[OperatorName, str] = {
    OperatorName.ADJACENCY: "adj",
    OperatorName.SIGNLESS_LAPLACIAN: "q",
    OperatorName.LAPLACIAN: "lap",
    OperatorName.LAZY_WALK: "lazyp",
    OperatorName.WALK: "p",
}
_VECTOR_SLUG: dict[VectorName, str] = {
    VectorName.SELF_MEAN: "w",
    VectorName.SELF_U: "u",
    VectorName.SELF_V: "v",
    VectorName.SELF_SUM: "esum",
    VectorName.SELF_DIFF: "ediff",
    VectorName.SELF_SUM_OVER_D: "esuminvdeg",
    VectorName.SELF_V_OVER_D: "vinvdeg",
    VectorName.QUERY_U: "qu",
    VectorName.QUERY_V: "qv",
    VectorName.QUERY_PAIR: "qpair",
    VectorName.ONES: "ones",
    VectorName.DEGREE: "deg",
    VectorName.INVERSE_DEGREE: "invdeg",
    VectorName.INVERSE_LOG_DEGREE: "invlogdeg",
    VectorName.DEGREE_ONE: "deg1",
    VectorName.DEGREE_TWO: "deg2",
    VectorName.DEGREE_THREE: "deg3",
    VectorName.DEGREE_FOUR: "deg4",
}


def _vector_slug(vector: VectorName, token_class: TokenClass) -> str:
    """The slug alphabet, which predates the frames: ``self.mean`` is ``w``
    at a vertex token and ``esumhalf`` at an edge token, so every cell's
    identifier, and with it every memoized feature file, keeps its name."""
    if vector == VectorName.SELF_MEAN and token_class == "e":
        return "esumhalf"
    return _VECTOR_SLUG[vector]


_OPERATOR_POW: dict[OperatorName, str] = {
    OperatorName.ADJACENCY: "A^k",
    OperatorName.SIGNLESS_LAPLACIAN: "(D+A)^k",
    OperatorName.LAPLACIAN: "(D-A)^k",
    OperatorName.LAZY_WALK: "((I+P)/2)^k",
    OperatorName.WALK: "P^k",
}


@final
class WalkSpec(StrictModel):
    """One bilinear walk-family feature: ``phi^T p_k(M) psi``.

    See the module docstring for the axis semantics.
    """

    kind: Literal["walk"] = "walk"
    operator: OperatorName
    basis: BasisName = BasisName.MONOMIAL
    signal: VectorName
    sensor: SensorName
    exponents: ExponentPair
    """Depth fixes what the stack can represent; an unstated range must be
    an error, not a guess."""
    post: PostName
    standardize: StandardizeName
    """The natural pairings — ``post: none`` with ``identity``,
    log-compressed with ``zscore`` — are a recommendation, not a rule;
    only double log-compression is rejected (``_check_single_compression``)."""
    sketch: SketchName = "none"
    """`SketchName`: ``none`` reads the entry, ``probes`` its estimate from the
    model's probe stack, a different feature under the same signal and
    sensor. The default is the identity, so a cell is never randomized by
    omission; a sketched cell names its resource.

    The two readings reach different depths. A sketched cell reads exponents
    through ``model.probes.depth``, the powers the stack holds -- 4 on
    ogbl-ppa, where the stack's correction affords the endpoints' columns to
    depth ``K - 2`` and no deeper. An exact cell at a context token is carried
    onto the canonical graph by the endpoint pass at every exponent its window
    names (`carried_by_pass`), the pass running one depth deeper than the
    exponent on ``P`` and ``(I+P)/2``, whose edit reads one depth deeper than
    the entry; the query's own tokens read every depth the window names from
    the bundle."""
    combine: WalkCombine = Field(default_factory=TermsCombine)
    """`CombineName`: the window's terms as columns, or one fixed-weight sum of
    them. The default is the identity, so a cell is never summed by omission."""

    @field_validator("signal", "sensor", mode="before")
    @classmethod
    def _formula_scalars_to_str(cls, value: object) -> object:
        """YAML parses the all-ones vector ``1`` as an int; the
        vocabulary is strings of formulas, so coerce scalars."""
        if isinstance(value, (int, float)) and value == 1:
            return "1"
        return value

    @model_validator(mode="after")
    def _check_single_compression(self) -> WalkSpec:
        """Each dimension is log-compressed at most once: the kernel's
        ``post`` or standardization's signed-log1p, never both."""
        if (
            self.post in ("log1p", "log1p_abs", "log1p_n")
            and self.standardize == "signed_log1p_zscore"
        ):
            raise ValueError(
                f"post={self.post!r} already log-compresses inside the kernel, and "
                f"standardize='signed_log1p_zscore' would compress again at train time; "
                f"use 'zscore' (or 'identity' for an unnormalized ablation)."
            )
        return self

    @model_validator(mode="after")
    def _check_combine(self) -> WalkSpec:
        """A weighted combination sums monomial terms of the operator it is
        defined on, read exactly."""
        operator = _combine_operator(self.combine)
        if operator is None:
            return self
        if self.basis != BasisName.MONOMIAL or self.sketch != "none":
            raise ValueError(
                f"combine={self.combine.kernel!r} weighs the window's monomial terms read "
                f"exactly; got basis={self.basis!r}, sketch={self.sketch!r}."
            )
        if self.operator != operator:
            raise ValueError(
                f"combine={self.combine.kernel!r} is defined on {operator!r}; got "
                f"operator={self.operator!r}."
            )
        return self

    @property
    def recombined(self) -> bool:
        """Whether the columns are a fixed linear map of the window's
        monomial terms (`term_coefficients`) rather than the terms or a
        basis's own kernel: a weighted combination, or ``T_k(P)``, whose
        rescale is the identity since ``sigma(P) subset [-1, 1]``."""
        return self.combine.kernel != CombineName.NONE or (
            self.basis == BasisName.CHEBYSHEV and self.operator == OperatorName.WALK
        )

    @property
    def width(self) -> int:
        """Columns per token: one per exponent, or one for a weighted sum, two
        for the unordered pair."""
        columns = 2 if self.signal == VectorName.QUERY_PAIR else 1
        terms = 1 if self.combine.kernel != CombineName.NONE else self.exponents.width
        return columns * terms


def term_coefficients(spec: WalkSpec) -> tuple[tuple[float, ...], ...]:
    r"""A recombined spec's columns as coefficients over the monomial terms
    $\varphi^\top M^m \psi$, $m$ in $[0, \text{stop})$, every row that long:
    ``T_k`` of ``P`` for each $k$ in the window under the Chebyshev basis, the
    combination's one row of weights otherwise. Every reader of a recombined
    cell -- the bundle, the tables' carry and the endpoint pass -- contracts
    the corrected terms against these rows, so the three cannot disagree on
    what a column is."""
    if not spec.recombined:
        raise ValueError(f"{spec.operator!r} {spec.basis!r} is read by its own kernel.")
    start, stop = spec.exponents.start, spec.exponents.stop
    rows: tuple[tuple[float, ...], ...]
    match spec.combine:
        case TermsCombine():
            table = chebyshev_in_monomials(stop - 1)
            rows = tuple(tuple(float(c) for c in table[k]) for k in range(start, stop))
        case PersonalizedPageRankCombine() | KatzCombine() | HeatCombine():
            combine = spec.combine
            rows = (tuple(combine.weight(m) if m >= start else 0.0 for m in range(stop)),)
        case unreachable:
            assert_never(unreachable)
    return rows


@final
class DegreeSpec(StrictModel):
    """The 2-dim canonical-degree block. V-token: ``{d^c(w),
    1/d^c(w)}``; E-token: ``{d^c(u)+d^c(v), |d^c(u)-d^c(v)|}``. The
    columns are fixed per token class (the kernel computes both)."""

    kind: Literal["degree"] = "degree"
    standardize: StandardizeName

    @property
    def width(self) -> int:
        return 2


@final
class HeuristicSpec(StrictModel):
    """The 7-dim witness-set block on the E-token (CN, sum/max/min/mean
    of CN-degrees, AA, RA). Auto-TEI by construction."""

    kind: Literal["heuristic"] = "heuristic"
    standardize: StandardizeName

    @property
    def width(self) -> int:
        return 7


@final
class LocalCCSpec(StrictModel):
    """The 1-dim local clustering coefficient on ``G^c`` at each
    V-token's vertex w. Ratio in [0, 1], hence identity standardization."""

    kind: Literal["local_cc"] = "local_cc"
    standardize: StandardizeName

    @property
    def width(self) -> int:
        return 1


def gram_index(depth: int) -> list[tuple[int, int]]:
    """The layout of a token's self-Gram: the pairs ``(a, b)`` with
    ``0 <= a <= b <= depth`` in row order, ``(0, 0)`` left out as the class
    constant. `GramSpec.width` and the sketch's writer both read it, so the
    two cannot drift."""
    return [(a, b) for a in range(depth + 1) for b in range(a, depth + 1) if (a, b) != (0, 0)]


@final
class GramSpec(StrictModel):
    r"""The token's self-Gram through the probes: every
    $\langle \tilde z_w^{(a)}, \tilde z_w^{(b)} \rangle / m$ with $a \le b$ and
    $(a, b) \ne (0, 0)$, unbiased for $((M^c)^a (M^c)^{b\top})_{ww}$ on the
    canonical graph -- on a symmetric operator the returns through depth
    $2K$, on ``P`` the probability that two walkers from $w$ meet after $a$
    and $b$ steps. A sketch is the only reading: the exact entry is an
    overlap of two $n$-wide rows, which no table or pass holds, so
    ``sketch`` admits ``probes`` alone. ``depth`` is the stack's depth $K$
    and must equal ``model.probes.depth``, which the model config checks."""

    kind: Literal["gram"] = "gram"
    depth: int = Field(..., ge=1, le=12)
    sketch: Literal["probes"] = "probes"
    standardize: StandardizeName

    @property
    def width(self) -> int:
        return len(gram_index(self.depth))


FeatureSpec = Annotated[
    WalkSpec | DegreeSpec | HeuristicSpec | LocalCCSpec | GramSpec,
    Field(discriminator="kind"),
]


_MATH: dict[VectorName, str] = {
    VectorName.SELF_U: "u",
    VectorName.SELF_V: "v",
    VectorName.SELF_SUM: "u+v",
    VectorName.SELF_DIFF: "u-v",
    VectorName.SELF_SUM_OVER_D: "(u+v)/d",
    VectorName.SELF_V_OVER_D: "v/d_v",
    VectorName.QUERY_U: "u_q",
    VectorName.QUERY_V: "v_q",
    VectorName.QUERY_PAIR: "{u_q,v_q}",
    VectorName.ONES: "1",
    VectorName.DEGREE: "d",
    VectorName.INVERSE_DEGREE: "1/d",
    VectorName.INVERSE_LOG_DEGREE: "1/log(d)",
    VectorName.DEGREE_ONE: "1[d=1]",
    VectorName.DEGREE_TWO: "1[d=2]",
    VectorName.DEGREE_THREE: "1[d=3]",
    VectorName.DEGREE_FOUR: "1[d=4]",
}


def _math(vector: VectorName, token_class: TokenClass) -> str:
    """A vector as the formula a label spells: the frame dropped, the
    token's own vector ``w`` at a vertex and ``(u+v)/2`` at an edge, a query
    endpoint subscripted ``_q`` so a label can tell it from the token's own."""
    if vector == VectorName.SELF_MEAN:
        return "w" if token_class == "v" else "(u+v)/2"
    return _MATH[vector]


def _transposed(sensor: VectorName, token_class: TokenClass) -> str:
    """The sensor as the left factor of a readout: a bare symbol as is, a composite in parentheses."""
    value = _math(sensor, token_class)
    return value if re.fullmatch(r"[a-z]", value) else f"({value})"


CellPath = Literal["table", "endpoint", "sketch"]
SketchName = Literal["none", "probes"]
r"""The compression a cell's signal is read through, the fourth slot of the
readout $\varphi^\top p_k(M)\, Q\, \psi$: ``none`` is the identity, the
deterministic reading; ``probes`` is $Q = Z Z^{\top} / m$ built from the
model's propagated probes (``model.probes``), the Hutchinson estimate of the
same entry, exact where the probe is the identity. The frame of the signal
says where an identity reading comes from, a table or the endpoint pass; a
sketched reading is one contraction of the probe stack whatever the frame."""


@final
@dataclass(frozen=True)
class WalkCell:
    """One implemented kernel cell: the point in (token class, operator,
    signal, sensor) space a `WalkSpec` may resolve to,
    together with the constraints the implementation imposes (which
    ``post`` it bakes in, whether the ``k = 0`` reading exists, whether
    only the factored compute path supports it). Cells have no stored
    names — `label` and `slug` are derived from the axes,
    so a display string can never drift from what the cell computes."""

    token_class: TokenClass
    operator: OperatorName
    signal: VectorName
    sensor: VectorName
    post: PostName
    allow_k0: bool = False
    factored_only: bool = False
    recombinable: bool = False
    """Whether the cell reads a recombination of its monomial terms
    (`WalkSpec.recombined`): its readers contract the corrected terms
    against `term_coefficients`, which the bundle, the tables' carry and the
    endpoint pass implement for these cells alone."""
    path: CellPath = "table"
    """Where the cell is evaluated: ``table``, once per vertex or edge on
    ``G`` and corrected at the token; ``endpoint``, per batch by the
    endpoint pass, which every query-frame signal needs; ``sketch``, one
    contraction of the model's corrected probe stack."""
    sketch: SketchName = "none"

    @property
    def label(self) -> str:
        r"""Display label in plain math, ``sensor^T operator^k signal``: the
        bilinear readout $\varphi^\top p_k(M)\psi$ with the read side on the
        left and the propagated side on the right, e.g. ``w^T A^k 1``. A
        composite sensor is parenthesized, ``(u+v)^T A^k 1``. For eyes only:
        the slug is the identifier."""
        through = " Ẑ" if self.sketch == "probes" else ""
        return (
            f"{_transposed(self.sensor, self.token_class)}^T "
            f"{_OPERATOR_POW[self.operator]}{through} {_math(self.signal, self.token_class)}"
        )

    @property
    def slug(self) -> str:
        """Identifier-safe rendering of the same axes,
        ``walk_<operator>_<signal>_<sensor>`` over the slug
        alphabets (``walk_adj_ones_w``). Dispatch branches in
        `vephormer.link_prediction.tokenize` match on this, and
        kernel functions carry it as their name
        (``compute_walk_adj_ones_w``)."""
        through = "_sketch" if self.sketch == "probes" else ""
        return (
            f"walk_{_OPERATOR_SLUG[self.operator]}"
            f"_{_vector_slug(self.signal, self.token_class)}"
            f"_{_vector_slug(self.sensor, self.token_class)}{through}"
        )


# One-letter aliases for the registry rows alone, so a row reads as its axes
# rather than as its imports; everything else spells the names out.
O = OperatorName
X = VectorName

_WALK_CELLS: tuple[WalkCell, ...] = (
    # ---- V-class ----------------------------------------------------------
    WalkCell("v", O.LAZY_WALK, X.SELF_MEAN, X.SELF_MEAN, post=PostName.NONE),
    WalkCell("v", O.WALK, X.SELF_MEAN, X.SELF_MEAN, post=PostName.NONE, recombinable=True),
    # The closed walks of length k at the vertex, the count twin of the P
    # return: zero at k = 1, the degree at 2, twice the triangles at 3.
    WalkCell("v", O.ADJACENCY, X.SELF_MEAN, X.SELF_MEAN, post=PostName.LOG1P, recombinable=True),
    WalkCell("v", O.ADJACENCY, X.ONES, X.SELF_MEAN, post=PostName.LOG1P),
    WalkCell(
        "v", O.ADJACENCY, X.INVERSE_LOG_DEGREE, X.SELF_MEAN, post=PostName.LOG1P, allow_k0=True
    ),
    WalkCell("v", O.ADJACENCY, X.INVERSE_DEGREE, X.SELF_MEAN, post=PostName.LOG1P, allow_k0=True),
    WalkCell("v", O.SIGNLESS_LAPLACIAN, X.SELF_MEAN, X.SELF_MEAN, post=PostName.LOG1P),
    WalkCell("v", O.SIGNLESS_LAPLACIAN, X.ONES, X.SELF_MEAN, post=PostName.LOG1P),
    WalkCell("v", O.SIGNLESS_LAPLACIAN, X.DEGREE, X.SELF_MEAN, post=PostName.LOG1P, allow_k0=True),
    WalkCell("v", O.LAPLACIAN, X.SELF_MEAN, X.SELF_MEAN, post=PostName.LOG1P, factored_only=True),
    # ---- E-class ----------------------------------------------------------
    WalkCell(
        "e",
        O.LAZY_WALK,
        X.SELF_SUM_OVER_D,
        X.SELF_MEAN,
        post=PostName.NONE,
        allow_k0=True,
    ),
    WalkCell("e", O.WALK, X.SELF_MEAN, X.SELF_MEAN, post=PostName.NONE, recombinable=True),
    # The directed Levi walk's edge self-return: the entry between the
    # endpoints one step short of the Levi depth, over the far endpoint's
    # degree. Zero at k = 0, so the window starts at 1.
    WalkCell(
        "e",
        O.WALK,
        X.SELF_V_OVER_D,
        X.SELF_U,
        post=PostName.LOG1P_N,
        factored_only=True,
        recombinable=True,
    ),
    WalkCell("e", O.ADJACENCY, X.ONES, X.SELF_SUM, post=PostName.LOG1P),
    WalkCell("e", O.ADJACENCY, X.ONES, X.SELF_DIFF, post=PostName.LOG1P_ABS),
    WalkCell("e", O.ADJACENCY, X.SELF_V, X.SELF_U, post=PostName.LOG1P, recombinable=True),
    WalkCell("e", O.SIGNLESS_LAPLACIAN, X.SELF_SUM, X.SELF_SUM, post=PostName.LOG1P),
    WalkCell("e", O.SIGNLESS_LAPLACIAN, X.DEGREE, X.SELF_SUM, post=PostName.LOG1P, allow_k0=True),
    WalkCell(
        "e",
        O.LAPLACIAN,
        X.SELF_DIFF,
        X.SELF_DIFF,
        post=PostName.LOG1P,
        factored_only=True,
    ),
    # ---- query-frame cells, the endpoint pass ------------------------------
    # A token's exact entries to the query's endpoints on the canonical
    # graph, at every token of the ball: the pair cell above at every token
    # rather than at the query edge alone, and to both endpoints.
    *(
        WalkCell(
            token_class,
            operator,
            signal,
            X.SELF_MEAN,
            post=post,
            allow_k0=True,
            recombinable=True,
            path="endpoint",
        )
        for token_class in ("v", "e")
        for operator, post in ((O.WALK, PostName.LOG1P_N), (O.ADJACENCY, PostName.LOG1P))
        for signal in (X.QUERY_U, X.QUERY_V, X.QUERY_PAIR)
    ),
    # ---- sketched cells, the probe stack ------------------------------------
    # The same forms read through the probes: the returns at the token,
    # unbiased for the canonical return probabilities at every depth of the
    # stack, and the endpoint entries as the sketch reads them.
    *(
        WalkCell(
            token_class,
            operator,
            X.SELF_MEAN,
            X.SELF_MEAN,
            post=PostName.NONE,
            path="sketch",
            sketch="probes",
        )
        for token_class in ("v", "e")
        for operator in (O.WALK, O.ADJACENCY)
    ),
    *(
        WalkCell(
            token_class,
            operator,
            signal,
            X.SELF_MEAN,
            post=post,
            allow_k0=True,
            path="sketch",
            sketch="probes",
        )
        for token_class in ("v", "e")
        for operator, post in ((O.WALK, PostName.LOG1P_N), (O.ADJACENCY, PostName.LOG1P))
        for signal in (X.QUERY_U, X.QUERY_V, X.QUERY_PAIR)
    ),
)

"""The implemented cells: the points of (token class, operator, signal, sensor)
space a `WalkSpec` may resolve to, each with the post its kernel bakes in and
the readings and compute paths it supports. The extension point: a new cell
is a row here, a ``compute_walk_*`` readout, and a dispatch branch in
``tokenize``, and ``tests/test_cell_registry.py`` enumerates the rows so an
unwired one fails in seconds."""

_CELL_INDEX: dict[tuple[TokenClass, OperatorName, VectorName, VectorName, SketchName], WalkCell] = {
    (c.token_class, c.operator, c.signal, c.sensor, c.sketch): c for c in _WALK_CELLS
}


def _cells_for_class(token_class: TokenClass) -> str:
    return "\n".join(
        f"  {c.label}: operator={c.operator}, signal={c.signal}, sensor={c.sensor}, "
        f"sketch={c.sketch}, post={c.post}"
        for c in _WALK_CELLS
        if c.token_class == token_class
    )


def _check_vocabulary(spec: WalkSpec, token_class: TokenClass) -> None:
    """Class-vocabulary and swap-symmetry checks with targeted messages.

    These rules are implied by the cell registry (an ill-formed spec
    finds no cell), but checking them explicitly gives the user a
    *reason* instead of only a listing. The frame of the signal decides
    which rules apply: a query-frame signal is computed per query in its
    own orientation and carries no symmetry rule."""
    if spec.sensor.frame != "self":
        raise ValueError(
            f"the sensor is the token's own vector, a 'self.*' member; got {spec.sensor!r}."
        )
    if token_class == "v":
        if spec.sensor != VectorName.SELF_MEAN:
            raise ValueError(
                f"V-class walk features read at the token's own vertex: sensor must "
                f"be 'self.mean', got {spec.sensor!r}."
            )
        if spec.signal.frame == "self" and spec.signal != VectorName.SELF_MEAN:
            raise ValueError(
                f"V-class walk features cannot use edge-relative signal {spec.signal!r}."
            )
        return
    # E-class
    if spec.signal.frame == "query":
        return
    if spec.signal == VectorName.SELF_V_OVER_D:
        if spec.sensor != VectorName.SELF_U or spec.operator != OperatorName.WALK:
            raise ValueError(
                f"signal {spec.signal!r} is the directed Levi walk's edge return, "
                "u^T P^k v/d_v: its sensor is 'self.u' and its operator 'P', whose "
                "reversibility makes the entry swap-symmetric; got "
                f"sensor={spec.sensor!r}, operator={spec.operator!r}."
            )
        return
    if spec.sensor in (VectorName.SELF_U, VectorName.SELF_V):
        other = VectorName.SELF_V if spec.sensor == VectorName.SELF_U else VectorName.SELF_U
        if spec.signal != other:
            raise ValueError(
                f"sensor={spec.sensor!r} with signal={spec.signal!r} is not u<->v "
                f"swap-symmetric; the pair readout requires signal={other!r}."
            )
        if spec.operator in P_POWER_FAMILY:
            raise ValueError(
                "the (u, v) pair readout is swap-symmetric only for symmetric "
                f"operators; {spec.operator} is row-stochastic (asymmetric). "
                "Use A, D+A, or D-A."
            )
    if (
        spec.sensor in (VectorName.SELF_SUM, VectorName.SELF_DIFF)
        and spec.signal not in _GLOBAL_VECTORS
        and spec.signal != spec.sensor
        and not {spec.signal, spec.sensor} <= _SWAP_SYMMETRIC_ENDPOINT
    ):
        raise ValueError(
            f"sensor={spec.sensor!r} admits a global signal, the matching quadratic "
            f"form (signal == sensor), or another swap-symmetric endpoint vector "
            f"{sorted(_SWAP_SYMMETRIC_ENDPOINT)}; signal={spec.signal!r} is none of "
            f"those (a mixed sum/diff pair flips sign under swap)."
        )


def resolve_walk_cell(spec: WalkSpec, token_class: TokenClass) -> WalkCell:
    """Resolve a `WalkSpec` to its implemented kernel cell, or
    raise with the reason and the implemented-cell listing."""
    _check_vocabulary(spec, token_class)
    key = (token_class, spec.operator, spec.signal, spec.sensor, spec.sketch)
    cell = _CELL_INDEX.get(key)
    if cell is None:
        hint = (
            " The implemented raw-P cells are the self-return readouts; the "
            "lazy operator (I+P)/2 = P_L^2|_V carries the rest of the family "
            "and is an invertible recoding of the same stack."
            if spec.operator == OperatorName.WALK
            else ""
        )
        raise ValueError(
            f"no implemented kernel for {token_class}-class walk cell "
            f"(operator={spec.operator}, signal={spec.signal}, sensor={spec.sensor}, "
            f"sketch={spec.sketch})."
            f"{hint} Implemented {token_class}-class cells:\n"
            f"{_cells_for_class(token_class)}"
        )
    if spec.post != cell.post:
        raise ValueError(
            f"{cell.label} is implemented with post={cell.post!r} baked into the "
            f"kernel; got post={spec.post!r}. post is part of feature identity — "
            f"a different post is a different (unimplemented) feature."
        )
    if spec.recombined and not cell.recombinable:
        raise ValueError(
            f"{cell.label} has no reading as a recombination of its monomial terms "
            f"(combine={spec.combine.kernel!r}, basis={spec.basis!r}); the cells that do: "
            + ", ".join(c.label for c in _WALK_CELLS if c.recombinable)
            + "."
        )
    if cell.path != "table" and spec.basis != "monomial" and not spec.recombined:
        raise ValueError(
            f"{cell.label} is read by the {cell.path} path, which has no Chebyshev "
            f"rescale of {spec.operator!r}; only T_k(P), a recombination of the "
            "monomial terms, is read off it."
        )
    if spec.exponents.start == 0 and not cell.allow_k0:
        raise ValueError(
            f"{cell.label} has no k=0 reading; exponents.start must be 1. (k=0 is "
            f"implemented for the weighted signals 1/log(d) and 1/d on A, where it is "
            f"the inverse-(log-)degree at w, and for the signal: d cells, where it is "
            f"the degree.)"
        )
    return cell


def check_fused_supported(spec: WalkSpec, cell: WalkCell, where: str) -> None:
    """Reject a resolved cell the ``fused`` compute path cannot run.

    The fused per-query iteration path has no Chebyshev kernel and no D-A
    kernel. Two gates enforce that: config validation, where a user meets it,
    and feature assembly, where a direct API caller does. The rule and its
    wording live here so the two cannot drift. ``where`` names the offending
    spec for the message (``features.v[2]``).
    """
    if cell.factored_only:
        raise ValueError(
            f"{where} ({cell.label}) requires feature_compute_path='factored'; "
            f"the D-A kernels are factored-only."
        )
    if spec.basis == "chebyshev" and spec.operator not in P_POWER_FAMILY:
        raise ValueError(
            f"{where} ({cell.label}) uses basis='chebyshev', which requires "
            f"feature_compute_path='factored'; the fused per-query iteration "
            f"path has no Chebyshev variant."
        )


def resolve_spec(spec: FeatureSpec, token_class: TokenClass) -> str:
    """Validate one spec against ``token_class``; return its display
    label (the plain-math rendering for walk cells, the ``kind`` for the
    fixed blocks)."""
    if isinstance(spec, WalkSpec):
        return resolve_walk_cell(spec, token_class).label
    if isinstance(spec, HeuristicSpec):
        if token_class != "e":
            raise ValueError("the heuristic witness-set block is E-class only.")
        return "heuristic"
    if isinstance(spec, LocalCCSpec):
        if token_class != "v":
            raise ValueError("local_cc is a per-vertex diagonal quantity; V-class only.")
        return "local_cc"
    if isinstance(spec, GramSpec):
        return "gram"
    assert isinstance(spec, DegreeSpec)
    return "degree"


TABLE_CLOSED_FORM_DEPTH: Final[int] = 1
"""The deepest exponent a context token's table cell is exact at on the
canonical graph where closed forms alone correct it."""


def carried_by_pass(spec: WalkSpec) -> bool:
    """Whether the endpoint pass carries a context token's table cell onto the
    canonical graph. A carried cell is exact at every exponent its window
    names, the pass running as deep as the deepest window asks
    (`link_prediction.context_tables.TablePlan.carried_depths`), so the window
    is what prices the pass: its endpoint columns are held through the pass's
    depth less two, the whole graph on a citation graph and unaffordable past
    the stored rows of ``M^2`` on ogbl-ppa. A ``log1p_abs`` cell is not
    carried, its stored magnitude having lost the sign a carried shift needs,
    and is exact through `TABLE_CLOSED_FORM_DEPTH` alone."""
    return spec.post != PostName.LOG1P_ABS


def _is_sketch_cell(spec: FeatureSpec) -> bool:
    """A cell read through the probes: a sketched walk cell or the Gram."""
    return isinstance(spec, GramSpec) or (isinstance(spec, WalkSpec) and spec.sketch == "probes")


def _is_query_cell(spec: FeatureSpec) -> bool:
    """A query-frame walk cell read exactly, the endpoint pass's."""
    return isinstance(spec, WalkSpec) and spec.signal.frame == "query" and spec.sketch == "none"


@final
class FeaturesConfig(StrictModel):
    """The full per-token feature inventory: one ordered spec list per
    token class. Both V-tokens (u and v) carry the ``v`` list; the
    E-token carries the ``e`` list. **Concatenation order within each
    token = list order**, and the standardization buffers follow the
    same layout — the config is the single source of truth for what
    each token carries and how each block is normalized.
    """

    v: list[FeatureSpec]
    e: list[FeatureSpec]

    def specs(self, token_class: TokenClass) -> list[FeatureSpec]:
        """The ordered spec list one token class carries.

        Which field a class names is stated here and nowhere else: a mapping
        spelled at several call sites is one that can be spelled wrong at one
        of them.
        """
        match token_class:
            case "v":
                return self.v
            case "e":
                return self.e
            case unreachable:
                assert_never(unreachable)

    def per_class(self) -> Iterator[tuple[TokenClass, list[FeatureSpec]]]:
        """Both classes with their spec lists, in `TOKEN_CLASSES` order."""
        return ((token_class, self.specs(token_class)) for token_class in TOKEN_CLASSES)

    def table_specs(self, token_class: TokenClass) -> list[FeatureSpec]:
        """The class's cells a table carries: everything but the query-frame
        walk cells, which the endpoint pass computes per batch, and the
        sketched cells, which the probe stack does."""
        return [
            s for s in self.specs(token_class) if not _is_query_cell(s) and not _is_sketch_cell(s)
        ]

    def query_specs(self, token_class: TokenClass) -> list[WalkSpec]:
        """The class's query-frame walk cells read exactly, in list order."""
        return [s for s in self.specs(token_class) if isinstance(s, WalkSpec) and _is_query_cell(s)]

    def sketch_specs(self, token_class: TokenClass) -> list[WalkSpec | GramSpec]:
        """The class's cells read through the probes, in list order."""
        return [
            s
            for s in self.specs(token_class)
            if isinstance(s, (WalkSpec, GramSpec)) and _is_sketch_cell(s)
        ]

    def table_per_class(self) -> Iterator[tuple[TokenClass, list[FeatureSpec]]]:
        """`per_class` restricted to the table cells."""
        return ((token_class, self.table_specs(token_class)) for token_class in TOKEN_CLASSES)

    @model_validator(mode="after")
    def _resolve_all(self) -> FeaturesConfig:
        """Fail loud at config time: every spec must resolve to an
        implemented cell."""
        for token_class, specs in self.per_class():
            for i, spec in enumerate(specs):
                try:
                    resolve_spec(spec, token_class)  # type: ignore[arg-type]
                except ValueError as err:
                    raise ValueError(f"features.{token_class}[{i}]: {err}") from err
        return self

    def check_shared_operator_depths(self) -> None:
        """Raise unless both token classes carry the same operators, each over
        the same number of exponents.

        The operator inventory is the vocabulary the two classes share; the
        readouts built from it are what may differ. A class seeing an operator
        the other does not, or to a different order, would carry spectral
        information the other class cannot match at any depth. The window may
        shift between the classes, since an E-cell's signal has already spent
        a Levi step; the count may not.

        Compares widths rather than bounds, since the window may shift between
        the classes. A method rather than a validator because a
        ``FeaturesConfig`` is also the container the kernel tests use to hold a
        single cell, and one cell has nothing to pair with; callers are models,
        where u, v and e coexist.
        """
        seen: dict[OperatorName, dict[str, set[tuple[int, str]]]] = {}
        for token_class, specs in self.table_per_class():
            for spec in specs:
                if isinstance(spec, WalkSpec):
                    by_class = seen.setdefault(spec.operator, {tc: set() for tc in TOKEN_CLASSES})
                    by_class[token_class].add((spec.width, str(spec.exponents)))

        for operator, by_class in sorted(seen.items()):
            missing = [tc for tc in TOKEN_CLASSES if not by_class[tc]]
            if missing:
                present = "v" if missing == ["e"] else "e"
                raise ValueError(
                    f"features: operator {operator!r} appears in the {present!r} inventory "
                    f"but not in {missing[0]!r}. Both token classes carry the same "
                    f"operators; add a {missing[0]!r} cell over {operator!r} (its readout "
                    f"need not mirror the other class's)."
                )
            widths = {w for rs in by_class.values() for w, _ in rs}
            if len(widths) > 1:
                where = ", ".join(
                    f"{tc}: {' '.join(r for _, r in sorted(by_class[tc]))}" for tc in TOKEN_CLASSES
                )
                raise ValueError(
                    f"features: operator {operator!r} is truncated to "
                    f"{sorted(widths)} exponents in different token classes ({where}). "
                    f"One operator takes one depth; the window may shift between "
                    f"classes, but the count may not."
                )

    def layout(self, token_class: TokenClass) -> list[tuple[str, int, StandardizeName]]:
        """Ordered ``(name, width, standardize)`` blocks of one token class's
        table cells — the layout contract shared by feature assembly,
        standardization buffers, and run-start logging. The query-frame
        cells follow in `query_layout`, appended after these at the token."""
        return [
            (resolve_spec(s, token_class), s.width, s.standardize)
            for s in self.table_specs(token_class)
        ]

    def query_layout(self, token_class: TokenClass) -> list[tuple[str, int, StandardizeName]]:
        """Ordered ``(name, width, standardize)`` blocks of the class's
        query-frame cells, the columns the model appends to a token's row."""
        return [
            (resolve_spec(s, token_class), s.width, s.standardize)
            for s in self.query_specs(token_class)
        ]

    def sketch_layout(self, token_class: TokenClass) -> list[tuple[str, int, StandardizeName]]:
        """Ordered ``(name, width, standardize)`` blocks of the class's
        sketched cells, the columns the model reads off the probe stack."""
        return [
            (resolve_spec(s, token_class), s.width, s.standardize)
            for s in self.sketch_specs(token_class)
        ]

    def token_width(self, token_class: TokenClass) -> int:
        """The width of the class's table row."""
        return sum(w for _, w, _ in self.layout(token_class))

    def query_width(self, token_class: TokenClass) -> int:
        """The width the query-frame cells append at the token."""
        return sum(w for _, w, _ in self.query_layout(token_class))

    def sketch_width(self, token_class: TokenClass) -> int:
        """The width the sketched cells append at the token."""
        return sum(w for _, w, _ in self.sketch_layout(token_class))

    def describe(self) -> str:
        """Human-readable resolved inventory — logged at run start."""
        lines: list[str] = []
        for token_class, specs in self.per_class():
            extra = "".join(
                f" + {width} {name} dims"
                for name, width in (
                    ("query", self.query_width(token_class)),
                    ("sketch", self.sketch_width(token_class)),
                )
                if width
            )
            lines.append(
                f"{token_class.upper()}-token ({self.token_width(token_class)} table dims{extra}):"
            )
            for s in specs:
                name = resolve_spec(s, token_class)
                if isinstance(s, WalkSpec):
                    lines.append(
                        f"  {name:<24} operator={s.operator:<4} basis={s.basis:<9} "
                        f"signal={s.signal:<12} sensor={s.sensor:<13} "
                        f"exponents={s.exponents} combine={s.combine.kernel} post={s.post} "
                        f"standardize={s.standardize} width={s.width}"
                    )
                else:
                    lines.append(f"  {name:<24} standardize={s.standardize} width={s.width}")
        return "\n".join(lines)


def default_features() -> FeaturesConfig:
    """The canonical baseline inventory: on the V-tokens the lazy self-return
    cell ``w^T ((I+P)/2)^k w`` over ``[1, 5)``, ``w^T A^k 1`` over ``[1, 6)``,
    and degree; on the E-token ``((u+v)/2)^T ((I+P)/2)^k (u+v)/d`` over ``[0, 4)``,
    ``(u+v)^T A^k 1`` over ``[1, 6)``, degree, and ``u^T A^k v``, in the frame
    vocabulary ``self.mean``, ``self.sum``, ``self.u`` and ``self.v``.

    The two lazy-walk windows are offset by one and equally wide: the e-cell's
    signal has already spent a Levi step, so both read Levi depths 2, 4, 6, 8.
    """
    return FeaturesConfig(
        v=[
            WalkSpec(
                operator="(I+P)/2",
                signal="self.mean",
                sensor="self.mean",
                exponents=ExponentRange(start=1, stop=5),
                post="none",
                standardize="identity",
            ),
            WalkSpec(
                operator="A",
                signal="1",
                sensor="self.mean",
                exponents=ExponentRange(start=1, stop=6),
                post="log1p",
                standardize="zscore",
            ),
            DegreeSpec(standardize="signed_log1p_zscore"),
        ],
        e=[
            WalkSpec(
                operator="(I+P)/2",
                signal="self.sum/d",
                sensor="self.mean",
                exponents=ExponentRange(start=0, stop=4),
                post="none",
                standardize="identity",
            ),
            WalkSpec(
                operator="A",
                signal="1",
                sensor="self.sum",
                exponents=ExponentRange(start=1, stop=6),
                post="log1p",
                standardize="zscore",
            ),
            DegreeSpec(standardize="signed_log1p_zscore"),
            WalkSpec(
                operator="A",
                signal="self.v",
                sensor="self.u",
                exponents=ExponentRange(start=1, stop=6),
                post="log1p",
                standardize="zscore",
            ),
        ],
    )


@final
class AttributePropagationOperatorName(OptionName):
    r"""The smoother a node-feature propagation iterates.

    Deliberately not `OperatorName`'s set. That one names operators whose
    *spectrum* a walk cell reads, so it carries unnormalized members ($A$,
    $D + A$) whose powers grow like the degree; iterating one of those over a
    feature matrix multiplies the features by a degree power rather than
    smoothing them. What belongs here is the set of averaging operators, and
    both members carry their own self-loop, so a vertex keeps some of its own
    row at every depth.

    An isolated vertex has no neighbourhood to average, and both members
    leave it holding a multiple of its own row rather than dividing by zero:
    $P$'s inverse-degree weight is zero at degree zero, and the symmetric
    member's self-loop makes its normalizer 1.
    """

    LAZY_WALK = "(I+P)/2"
    r"""$(I + P)/2$, $P = D^{-1} A$: the lazy random walk, row-stochastic, so a
    vertex reads the unweighted mean of its neighbourhood. The operator the
    walk inventory already prefers, and degree-free: a hub's propagated row
    is no larger than a leaf's."""

    SYMMETRIC = "D^-1/2(A+I)D^-1/2"
    r"""$\tilde D^{-1/2}(A + I)\tilde D^{-1/2}$: GCN's symmetric normalization
    with self-loops, what SGC, LightGCN and Refined-GAE iterate, which
    down-weights a high-degree neighbour's contribution rather than averaging
    uniformly."""


@final
class AttributeCanonicalName(OptionName):
    r"""Which canonical graph a node-feature smoothing runs on.

    Which canonical graph a node-feature smoothing runs on.

    ``none`` is the graph itself, so the stage is not train-eval invariant: for a
    *training* positive ``(u, v)`` the edge is present and ``X[v]`` is smeared into
    the row read at ``u``, where at evaluation the held-out edge is absent and it is
    not. The direction is safe -- a correlation taught and then missing depresses
    the reported metric rather than inflating it -- but the shift is
    ``O(1/deg)`` of the propagated row, measured at 20% of it on a mean degree of
    6.2 and larger on the sparser Planetoid graphs. It is what every published
    autoencoder baseline does, which makes it the comparable choice and not a
    defensible one.

    ``plus`` is the member this will grow, and it is the Duhamel identity the
    structural corrections already use, read at a vector-valued output instead of a
    scalar one. With ``D = M' - M`` supported on the two endpoint rows::

        e_u^T (M')^k X = e_u^T M^k X
                         + sum_{a+b=k-1} [ (M')^a_uu (D M^b X)[u]
                                         + (M')^a_uv (D M^b X)[v] ]

    Exact at every depth, checked to float noise against a rebuilt-graph reference
    over every non-edge query of a random graph. Its two ingredients are both
    already computed: ``(M')^a`` enters only through its 2x2 endpoint block, which
    is what ``corrections.py`` produces, and ``(D M^b X)`` at the endpoints follows
    from the per-vertex stack and the degrees, since
    ``(A M^b X)[u] = d_u (2 M^(b+1) X[u] - M^b X[u])`` for the lazy walk.

    Only the last contraction is new, and it runs in the forward for one reason: a
    corrected structural readout is a scalar per query, where a corrected smoothed
    feature is a d-vector per query -- 147 GB for CiteSeer's HeaRT bundle at
    ``exponents: [0, 3)``. The per-query coefficients are 4(K+1) scalars and ride
    in the bundle like every other corrected readout; the contraction needs the
    query's ``is_edge`` indicator inside the forward. Measured cost of that
    contraction under ``torch.compile``: 0.42 ms per 2048-query batch at CiteSeer's
    3703 columns, against 0.48 ms for the projection it feeds, and less than that
    on every narrower dataset.
    """

    NONE = "none"
    r"""$M$ of the training graph itself, the held-out edge included where it
    is a training positive: not train-eval invariant, and what every published
    autoencoder baseline does."""

    PLUS = "plus"
    r"""$M' = M + \Delta$ with the query edge present, read through the
    Duhamel identity at the two endpoint rows; exact on the windows the
    validator admits."""


@final
class AttributeEdgeLift(StrictModel):
    """Give every edge token an attribute input built from its endpoints'.

    Where the dataset provides vertex rows alone, an edge token reads no
    attributes and meets its endpoints' only through attention and the
    message-passing step, both of which form a convex combination of the two.
    The lift hands the token the named `EdgeLiftTerm`s of the endpoint
    tokens' attribute embeddings at the input, the multiplicative one
    included, concatenated and projected once, at the query edge and at every
    context edge alike. The operands are the embeddings the endpoint tokens
    themselves read, so a propagated row corrected at a query endpoint reaches
    the query edge corrected too.

    A stage of the attribute pathway rather than a feature or an attribute
    class: computed from given rows by no kernel over the structure, so it
    belongs in no table and no memo, and derived rather than provided, so it
    is not ``attributes: ["e"]``, which names rows a dataset gives.
    """

    terms: tuple[EdgeLiftTerm, ...] = Field(min_length=1)
    """Which terms, concatenated in this order. Required and non-empty: an
    empty lift would project nothing."""

    @field_validator("terms")
    @classmethod
    def _check_terms_distinct(cls, terms: tuple[EdgeLiftTerm, ...]) -> tuple[EdgeLiftTerm, ...]:
        if len(set(terms)) != len(terms):
            raise ValueError(f"attribute_edge_lift.terms repeats a term: {list(terms)!r}.")
        return terms


@final
class AttributePropagation(StrictModel):
    """Smooth the node features over the graph before they reach the tokens.

    A V-token then carries ``[p_k(M) X][w]`` for each ``k`` in
    `exponents` concatenated, rather than the raw row ``X[w]``, and the
    projection widens by the same factor. ``k = 0`` is the raw row, so
    ``exponents: [0, 3]`` keeps it and adds two smoothings while
    ``exponents: [1, 3]`` replaces it.

    This is not a walk cell and cannot be one: a cell's readout is a scalar
    per query, where this is a d-vector per vertex. The stage exists because
    the raw gather propagates nothing, where every strong feature-using link
    predictor smooths the feature matrix over the graph before comparing
    endpoints; it is the feature-space image of what the structural side of
    the same model already does.

    Standing hazard, since nothing downstream detects it: the propagation runs
    on the training graph, so for a *training* positive ``(u, v)`` the edge is
    present and ``X[v]`` is smeared into the row read at ``u``, where at
    evaluation the held-out edge is absent and it is not. The direction is
    safe -- the model is taught a correlation that is missing at evaluation, so
    the reported metric is depressed rather than inflated -- but the shift is
    not small on a sparse graph, being ``O(1/deg)`` of the propagated row and
    so about 40% of it at CiteSeer's mean degree of 2.33. Every published
    autoencoder baseline propagates this way, which is why it is the shipped
    behaviour rather than a per-query canonical edit; a masked variant is the
    follow-up, not a correction to this one.
    """

    operator: AttributePropagationOperatorName
    """Which smoother. Required: it decides what the tokens read, so a default
    would make omission a silently different run."""

    canonical: AttributeCanonicalName
    """Which canonical graph the smoothing runs on.

    Required, and single-valued, so a config states that it is running
    uncorrected rather than inheriting it: the stage is the one place in the
    model where a feature is *not* TEI, and a silent default there is the
    failure this field exists to prevent."""

    exponents: ExponentPair
    """Depths read, half-open, the same convention and type the walk cells
    use. Width is ``stop - start`` times the dataset's feature dimension, so a
    deep window on a wide feature matrix is a large input projection --
    CiteSeer's 3703 columns at ``[0, 11)`` is a 40,733-wide input."""

    @model_validator(mode="after")
    def _check_correction_reaches_this_window(self) -> AttributePropagation:
        """``plus`` is implemented only where it is exact.

        The shipped correction is the two-endpoint recursion, which reproduces
        the edited graph at depths 0, 1 and 2 and silently does not from depth
        3 -- it would return a plausible row rather than raise. The general
        Duhamel form reaches every depth and needs the corrected endpoint
        powers of ``M'``; until it exists, the window is refused rather than
        approximated. Requiring ``start == 0`` is the same rule: the recursion
        builds each depth from the one below, so a window that drops the raw
        rows drops the prefix the correction is computed from.
        """
        if self.canonical == "none":
            return self
        if self.operator != "(I+P)/2":
            raise ValueError(
                f"attribute_propagation.canonical: 'plus' is implemented for the lazy walk "
                f"'(I+P)/2' only, not {self.operator!r}. The symmetric smoother needs its own "
                f"edited-row identity, which is not written."
            )
        if self.exponents.start != 0 or self.exponents.stop > 3:
            raise ValueError(
                f"attribute_propagation.canonical: 'plus' is exact on exponents [0, 1), [0, 2) "
                f"and [0, 3); got [{self.exponents.start}, {self.exponents.stop}). Deeper or "
                f"offset windows need the Duhamel form, which is derived but not implemented -- "
                f"see AttributeCanonicalName. Use canonical: 'none' to run them uncorrected."
            )
        return self
