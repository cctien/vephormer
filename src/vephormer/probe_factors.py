r"""Random probes as attention factors over a query's Levi ball, the query's
edit carried onto the probe stack.

A probe matrix $Z \in \mathbb{R}^{n \times m}$ -- Rademacher columns, or the
identity with $m = n$ for the exact case -- is propagated through the operator
$M$ on the training graph, giving the stack $Z^{(k)} = M^k Z$ for $k \in [0, K]$.
A token reads the average of its two endpoints' rows, a vertex token's two
endpoints being itself, so an edge token's row is what one Levi step from it
would give. Head $h$ of an ``S`` layer adds to its logit at $(i, j)$, $i$
attending,

$$
\frac{s}{m} \left\langle \tilde \xi_i^h, z_j \right\rangle, \qquad
\tilde \xi_i^h = \sum_{k=0}^{K} \gamma_{hk} \tilde z_i^{(k)}, \qquad \tilde Z^{(k)} = (M^c)^k Z ,
$$

the sketch of $f_h(M^c)_{ij}$ for the head's polynomial $f_h$ on the query's
canonical operator $M^c = M + \Delta$, with $z_j$ the raw row and $s$ a fixed
scale. The attending side's row on the canonical graph is built from the
on-$G$ stack by the finite Duhamel identity

$$
\big( (M^c)^k - M^k \big) Z
= \sum_{a, b \ge 0,\ a + b \le k - 1} M^a U\, C H_{k-1-a-b}\, V^{\top} M^b Z ,
$$

where $\Delta = U C V^{\top}$ is the rank-two edit, $H_t$ the query's
coefficient sequence from its own blocks $B_a = V^{\top} M^a U$, and the
token's part is $\alpha_i^{(a)} = e_i^{\top} M^a U$, its exact walk entries to
the two endpoints. The endpoints' propagated probe rows $V^{\top} M^b Z$ are
rows of the stack. Nothing beyond the final product is estimated, so the
corrected row is identical on the training graph with the query edge and
without it under one draw, and the product's noise is that of $f_h(M^c)$'s
row alone; with the identity probe every product is the entry itself.

The stack does not depend on the batch, so it is propagated once per draw and
held (`ProbeStack`): at evaluation one fixed draw per graph, in training at the
cadence the config names. The corrected row is linear in the head's table,
$\tilde \xi_i^h = \sum_k \gamma_{hk} \tilde z_i^{(k)}$, so a forward corrects
every depth once, for the identity table and with no gradient to keep, and
each reader -- a block's query filter, its key filter, the moments input --
is one contraction over depth of that tensor (`ProbeState.corrected`). The
same identity with the endpoint one-hots in place of $Z$ carries
$\alpha_i^{(a)}$ itself onto the canonical graph, which `ProbeFactors.endpoint_entries`
reads as an input where the config asks for it. The exact entries $\alpha_i^{(a)}$ and the blocks
$B_a$ do depend on the batch, and come from the endpoints' columns $M^a e_u$
and $M^a e_v$ expanded sparsely from the CSR: a column at depth $a$ is
supported on the endpoint's $a$-hop neighbourhood, which is what the
expansion costs per query where a dense column costs $n$. The columns are held
through depth $K - 2$ only, the depth-2 ones read from the rows of $M^2$
built once per graph (`two_hop`); an entry at depth $K - 1$ is one step of
$M$ from them, read at the token's endpoint, and the block at depth $K$ a
product of a held column with a stored one, so a batch expands nothing
beyond one hop at depth 4.

For $A$: $U = V = [e_u, e_v]$ and $C = \delta \begin{pmatrix} 0 & 1 \\ 1 & 0
\end{pmatrix}$. For $P$: $U = [e_u, e_v]$, $V = \delta [\mu_u e_v - P_u^{\top},
\mu_v e_u - P_v^{\top}]$ and $C = \operatorname{diag}(c_u, c_v)$ with
$c_w = 1 / (d_w + \delta)$ and $\mu_w = 1$ where the edited degree is
positive, and $c_w = -1$, $\mu_w = 0$ where the edit isolates $w$, whose row
then changes by $-P_w$ outright, the $V$ column there being $P_w^{\top}$.

The products are taken over a list of every within-segment pair, so the
exact case needs no factor of width $n$ in the attention kernel and the two
cases share one path; the price is that the layers carrying factors run a
scatter softmax over $\sum_q T_q^2$ pairs rather than the flash kernel.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, assert_never, final

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from vephormer.endpoint_pass import (
    EditFactors,
    EndpointPass,
    carry_entries,
    edit_blocks,
    edit_factors,
    read_entries,
    run_endpoint_pass,
)
from vephormer.link_prediction.config import (
    ProbeOperatorName,
    ProbesConfig,
    SupergraphWalkFactorsSpec,
)
from vephormer.link_prediction.features.spec import (
    FeaturesConfig,
    GramSpec,
    PostName,
    StandardizeName,
    VectorName,
    WalkSpec,
    gram_index,
    resolve_spec,
)
from vephormer.schema import FilterSides, TokenClass
from vephormer.two_hop import TwoHopRows, inverse_degree

_PAIR_CHUNK: int = 1 << 18
"""Pairs per chunk of the sketch product, bounding the gathered rows to
``chunk * heads * m`` floats at a time."""


def _csr_ones(
    crow: Int[Tensor, " n_plus_1"], col: Int[Tensor, " nnz"], n: int, device: torch.device
) -> Tensor:
    values = torch.ones(col.numel(), dtype=torch.float32, device=device)
    return torch.sparse_csr_tensor(
        crow.to(device), col.to(device), values, size=(n, n), device=device
    )


def _apply(
    adjacency: Tensor,
    inv_degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    x: Float[Tensor, "n c"],
) -> Float[Tensor, "n c"]:
    """``M x`` for a dense ``x``."""
    ax = torch.sparse.mm(adjacency, x)
    match operator:
        case "A":
            return ax
        case "P":
            return ax * inv_degree[:, None]
        case "D+A" | "D-A":
            degree = torch.where(inv_degree > 0, 1.0 / inv_degree.clamp_min(1e-30), 0.0)
            return degree[:, None] * x + (ax if operator == "D+A" else -ax)
        case unreachable:
            assert_never(unreachable)


def segment_pairs(offsets: Int[Tensor, " B_plus_1"]) -> tuple[Int[Tensor, " P"], Int[Tensor, " P"]]:
    """Every ordered within-segment pair ``(src, dst)``: ``dst`` attends,
    ``src`` is the key. ``sum_q T_q^2`` pairs, grouped by ``dst``."""
    lengths = offsets[1:] - offsets[:-1]
    n_tokens = int(offsets[-1])
    segment = torch.repeat_interleave(torch.arange(lengths.numel(), device=offsets.device), lengths)
    per_token = lengths[segment]
    dst = torch.repeat_interleave(torch.arange(n_tokens, device=offsets.device), per_token)
    first = torch.cumsum(per_token, 0) - per_token
    within = torch.arange(dst.numel(), device=offsets.device) - first[dst]
    src = offsets[segment[dst]] + within
    return src, dst


@final
@dataclass(frozen=True)
class ProbeStack:
    """One draw propagated on one graph: the powers ``Z^(k) = M^k Z`` for
    ``k`` in ``[0, K]``, and whether ``Z`` is the identity. Nothing in it
    depends on the batch, so `ProbeFactors` holds it between forwards; a
    sketch is a reading of it."""

    powers: Float[Tensor, "K_plus_1 n m"]
    exact: bool


@final
@dataclass(frozen=True)
class ProbeState:
    """One forward's probe-side quantities, none of which depend on a head's
    coefficients: the stack and every token's rows of it, each token's
    endpoints and query, its exact entries to the endpoints, and the query's
    edit factors."""

    stack: Float[Tensor, "K_plus_1 n m"]
    """The probe stack's powers, which the exact pair path reads at its endpoints."""
    token_rows: Float[Tensor, "K_plus_1 T m"]
    """Every token's on-G row at every depth, the average of its endpoints'
    rows: the stack gathered once, filtered by each reading block."""
    token_va: Int[Tensor, " T"]
    token_vb: Int[Tensor, " T"]
    token_query: Int[Tensor, " T"]
    token_position: Int[Tensor, " T"]
    """Each token's position within its query's segment."""
    segment_max: int
    """The longest segment, the padded width the correction is applied at."""
    computed: EndpointPass
    """The batch's endpoint pass on the probes' operator: every token's
    exact entries to the endpoints and every query's blocks."""
    factors: EditFactors
    """The queries' edit factors, ``C``, the blocks in the edit's coordinates
    and ``H``, from the pass."""
    alpha: Float[Tensor, "T K 2"]
    """``computed.alpha``: ``e_i^T M^a U`` averaged over the token's
    endpoints, ``a`` in ``[0, K)``."""
    edit_rows: Float[Tensor, "B K 2 m"]
    """``V^T M^b Z``, ``b`` in ``[0, K)``."""
    exact: bool
    corrected: Float[Tensor, "T K_plus_1 m"] | None
    """Every token's corrected row at every depth under a sketch, the identity
    table's filtered rows, which every reader contracts over depth; ``None``
    under the identity probe, whose rows are ``n`` wide and are gathered as
    entries instead."""


@final
@dataclass(frozen=True)
class SketchCell:
    """One cell read through the sketch, as `ProbeFactors.sketch_cell_rows`
    evaluates it: a walk cell's window and reading, or the Gram."""

    label: str
    kind: Literal["walk", "gram"]
    signal: VectorName
    """The walk cell's signal; the token's own vector for the Gram, whose
    reading has no signal to name."""
    start: int
    stop: int
    post: PostName
    standardize: StandardizeName
    width: int


@final
@dataclass(frozen=True)
class SketchCellPlan:
    """The sketched cells of both token classes, in the inventories' order."""

    v: tuple[SketchCell, ...]
    e: tuple[SketchCell, ...]

    def cells(self, token_class: TokenClass) -> tuple[SketchCell, ...]:
        match token_class:
            case "v":
                return self.v
            case "e":
                return self.e
            case unreachable:
                assert_never(unreachable)

    def width(self, token_class: TokenClass) -> int:
        return sum(cell.width for cell in self.cells(token_class))


def plan_sketch_cells(features: FeaturesConfig) -> SketchCellPlan | None:
    """The inventories' sketched cells as the model's plan, or ``None`` where
    neither class carries one."""
    cells: dict[TokenClass, list[SketchCell]] = {"v": [], "e": []}
    for token_class in ("v", "e"):
        for spec in features.sketch_specs(token_class):
            label = resolve_spec(spec, token_class)
            match spec:
                case WalkSpec():
                    cell = SketchCell(
                        label=label,
                        kind="walk",
                        signal=spec.signal,
                        start=spec.exponents.start,
                        stop=spec.exponents.stop,
                        post=spec.post,
                        standardize=spec.standardize,
                        width=spec.width,
                    )
                case GramSpec():
                    cell = SketchCell(
                        label=label,
                        kind="gram",
                        signal=VectorName.SELF_MEAN,
                        start=0,
                        stop=spec.depth + 1,
                        post=PostName.NONE,
                        standardize=spec.standardize,
                        width=spec.width,
                    )
                case unreachable:
                    assert_never(unreachable)
            cells[token_class].append(cell)
    if not cells["v"] and not cells["e"]:
        return None
    return SketchCellPlan(v=tuple(cells["v"]), e=tuple(cells["e"]))


@final
class ProbeFactors(nn.Module):
    """The probe draw, its propagation and edit, one coefficient table per
    layer carrying factors, and a second per layer whose key side carries a
    filter of its own.

    Holds at most two probe stacks, one per mode: evaluation's fixed draw, kept
    for as long as the graph is, and training's, kept for as long as the
    cadence says. Each process of a data-parallel run draws its own, as it
    does its dropout; the draw needs no agreement, since every process
    learns one coefficient table over the distribution of draws.
    """

    def __init__(
        self, cfg: ProbesConfig, readers: Mapping[int, SupergraphWalkFactorsSpec], num_heads: int
    ):
        """``readers`` maps each block position carrying walk factors to how
        that block reads the probes: its filter sides, its start and its
        scale."""
        super().__init__()
        self.cfg = cfg
        self.num_heads = num_heads
        self.readers: dict[int, SupergraphWalkFactorsSpec] = dict(readers)
        self.coeffs = nn.ParameterDict(
            {str(p): nn.Parameter(torch.zeros(num_heads, cfg.depth + 1)) for p in readers}
        )
        self.key_coeffs = nn.ParameterDict(
            {
                str(p): nn.Parameter(torch.zeros(num_heads, cfg.depth + 1))
                for p, spec in readers.items()
                if spec.filter == "qk"
            }
        )
        """``eta_h`` per block whose key side carries its own filter; under
        ``q`` the key row is the depth-zero stack row exactly and under
        ``q=k`` it is the query table's, so neither has a table here."""
        self._draw: torch.Generator | None = None
        self._train_stack: ProbeStack | None = None
        self._eval_stack: ProbeStack | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for position, table in self.coeffs.items():
                table.zero_()
                match self.readers[int(position)].init:
                    case "zero":
                        pass  # the arm starts at the model without factors
                    case "walk":
                        table[:, 1] = 1.0
                    case unreachable:
                        assert_never(unreachable)
            for table in self.key_coeffs.values():
                # The raw row, so the two-sided term starts at the one-sided one.
                table.zero_()
                table[:, 0] = 1.0
        self._draw = None
        self.forget()

    def forget(self) -> None:
        """Drop both held probe stacks: the graph they were propagated on is
        being replaced."""
        self._train_stack = None
        self._eval_stack = None

    def redraw(self) -> None:
        """Drop the held training stack, so the next training forward draws
        afresh: the epoch boundary of the ``per_epoch`` cadence, and nothing
        under ``per_forward``, which holds none, or under the identity,
        which has nothing to redraw."""
        if self.cfg.train == "exact":
            return
        self._train_stack = None

    def _generator(self, device: torch.device, training: bool) -> torch.Generator:
        """Training draws come from the module's own stream, seeded from the
        global one at first use; evaluation reseeds a fixed stream every
        draw, so every eval batch sees one draw and the scores are
        deterministic."""
        if training:
            if self._draw is None or self._draw.device != device:
                self._draw = torch.Generator(device=device)
                self._draw.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            return self._draw
        fixed = torch.Generator(device=device)
        fixed.manual_seed(0x5EED)
        return fixed

    def draw(
        self, n: int, device: torch.device, training: bool
    ) -> tuple[Float[Tensor, "n m"], bool]:
        """The probe matrix for one draw, and whether it is the identity."""
        count = self.cfg.count(training)
        if count == "exact":
            return torch.eye(n, dtype=torch.float32, device=device), True
        signs = torch.randint(
            0, 2, (n, count), generator=self._generator(device, training), device=device
        )
        return signs.to(torch.float32) * 2.0 - 1.0, False

    def probe_stack(
        self,
        crow: Int[Tensor, " n_plus_1"],
        col: Int[Tensor, " nnz"],
        degree: Float[Tensor, " n"],
        device: torch.device,
        training: bool,
    ) -> ProbeStack:
        """This forward's probe stack on the graph given: the held one where
        the mode and the cadence keep it, a fresh draw propagated otherwise."""
        if training:
            draw = self.cfg.train
            # The identity is one draw for as long as the graph is; a random
            # draw is held only under the per-epoch cadence, until the
            # driver's `redraw` at the epoch's top.
            held = isinstance(draw, str) or draw.redraw == "per_epoch"
            if not held:
                return self._propagate(crow, col, degree, device, training=True)
            if self._train_stack is None:
                self._train_stack = self._propagate(crow, col, degree, device, training=True)
            return self._train_stack
        if self._eval_stack is None:
            self._eval_stack = self._propagate(crow, col, degree, device, training=False)
        return self._eval_stack

    def _propagate(
        self,
        crow: Int[Tensor, " n_plus_1"],
        col: Int[Tensor, " nnz"],
        degree: Float[Tensor, " n"],
        device: torch.device,
        training: bool,
    ) -> ProbeStack:
        """A draw and its powers through ``depth``, in fp32; ``depth`` sparse
        products over the whole graph, the expensive part."""
        n = degree.numel()
        with torch.no_grad():
            probe, exact = self.draw(n, device, training)
            adjacency = _csr_ones(crow, col, n, device)
            inv_degree = inverse_degree(degree.to(device))
            stack = [probe]
            for _ in range(self.cfg.depth):
                stack.append(_apply(adjacency, inv_degree, self.cfg.operator, stack[-1]))
        return ProbeStack(powers=torch.stack(stack), exact=exact)

    def prepare(
        self,
        probes: ProbeStack,
        rows: TwoHopRows,
        edges: Int[Tensor, "B 2"],
        delta: Float[Tensor, " B"],
        token_va: Int[Tensor, " T"],
        token_vb: Int[Tensor, " T"],
        token_query: Int[Tensor, " T"],
        crow: Int[Tensor, " n_plus_1"],
        col: Int[Tensor, " nnz"],
        degree: Float[Tensor, " n"],
        computed: EndpointPass | None = None,
    ) -> ProbeState:
        """The batch's reading of the probe stack: every token's rows, the exact
        endpoint entries from the graph's two-hop ``rows`` -- or the pass
        ``computed`` already, where the model ran it for another consumer --
        and each query's edit factors."""
        depth = self.cfg.depth
        operator = self.cfg.operator
        stack_t = probes.powers
        device = stack_t.device
        degree = degree.to(device)
        token_rows = 0.5 * (stack_t[:, token_va] + stack_t[:, token_vb])
        if computed is None:
            computed = run_endpoint_pass(
                edges,
                token_va,
                token_vb,
                token_query,
                crow.to(device),
                col.to(device),
                degree,
                operator,
                depth,
                rows,
            )
        if computed.operator != operator or computed.depth != depth:
            raise ValueError(
                f"the pass computed is on {computed.operator!r} to depth {computed.depth}; "
                f"the probes are on {operator!r} to depth {depth}."
            )
        factors = edit_factors(computed, edges, delta, degree)

        u, v = edges[:, 0], edges[:, 1]
        rows_u = stack_t[:, u]
        rows_v = stack_t[:, v]
        match operator:
            case "A" | "D+A" | "D-A":
                edit_rows = torch.stack([rows_u[:depth], rows_v[:depth]], dim=2).transpose(0, 1)
            case "P":
                mu_u, mu_v = factors.mask[:, 0], factors.mask[:, 1]
                y0 = mu_u[None, :, None] * rows_v[:depth] - rows_u[1:]
                y1 = mu_v[None, :, None] * rows_u[:depth] - rows_v[1:]
                edit_rows = delta[None, :, None, None] * torch.stack([y0, y1], dim=2)
                edit_rows = edit_rows.transpose(0, 1)
            case unreachable:
                assert_never(unreachable)

        n_queries = edges.size(0)
        # Tokens sit in one segment per query, in query order, so a token's
        # position is its index less its segment's start.
        counts = torch.bincount(token_query, minlength=n_queries)
        token_position = (
            torch.arange(token_query.numel(), device=device)
            - (torch.cumsum(counts, 0) - counts)[token_query]
        )
        segment_max = int(counts.max()) if n_queries else 0
        state = ProbeState(
            stack=stack_t,
            token_rows=token_rows,
            token_va=token_va,
            token_vb=token_vb,
            token_query=token_query,
            token_position=token_position,
            segment_max=segment_max,
            computed=computed,
            factors=factors,
            alpha=computed.alpha,
            edit_rows=edit_rows,
            exact=probes.exact,
            corrected=None,
        )
        if probes.exact:
            return state
        with torch.no_grad():
            corrected = self._filtered_rows(torch.eye(depth + 1, device=device), state)
        return replace(state, corrected=corrected)

    def endpoint_entries(self, state: ProbeState) -> Float[Tensor, "T two_K"]:
        """Every token's exact entries to the query endpoints on the
        canonical graph, flattened depth-major (`endpoint_pass.carry_entries`)."""
        n_tokens = state.alpha.size(0)
        return carry_entries(state.computed, state.factors, state.token_query).reshape(n_tokens, -1)

    def _edit_blocks(
        self, gamma: Float[Tensor, "Hd K_plus_1"], state: ProbeState
    ) -> Float[Tensor, "B Hd K 2 2"]:
        """`endpoint_pass.edit_blocks` for the probes' depth."""
        return edit_blocks(gamma, state.factors, self.cfg.depth)

    def filtered_rows(self, position: int, state: ProbeState) -> Float[Tensor, "T Hd m"]:
        """Every token's ``xi^h``: the head's polynomial of the corrected rows,
        the edit included."""
        return self._combine(self.coeffs[str(position)], state)

    def _combine(
        self, gamma: Float[Tensor, "Hd K_plus_1"], state: ProbeState
    ) -> Float[Tensor, "T Hd m"]:
        """``sum_k gamma_hk z~_i^(k)``: a contraction of the held corrected
        rows where the state holds them, and the correction rebuilt for
        ``gamma`` where it does not, the identity probe's ``n``-wide case."""
        if state.corrected is None:
            return self._filtered_rows(gamma, state)
        return torch.einsum("hk,tkm->thm", gamma, state.corrected)

    def _filtered_rows(
        self, gamma: Float[Tensor, "Hd K_plus_1"], state: ProbeState
    ) -> Float[Tensor, "T Hd m"]:
        depth = self.cfg.depth
        rows = torch.einsum("hk,ktm->thm", gamma, state.token_rows)
        g_blocks = self._edit_blocks(gamma, state)
        w_rows = torch.stack(
            [
                sum(g_blocks[:, :, a + b] @ state.edit_rows[:, None, b] for b in range(depth - a))
                for a in range(depth)
            ],
            dim=2,
        )
        """``(B, Hd, K, 2, m)``: ``W_a = sum_b G_{a+b} Y_b``."""
        # The correction ``sum_{a, c} alpha_i^(a, c) W_{q(i), a, c}`` as one
        # matmul per query over its padded segment, rather than a term per
        # ``(a, c)`` materialized at every token: each such term is a
        # ``(T, Hd, m)`` tensor, gigabytes at a million tokens, where the
        # matmul's operands are the per-query factors and the per-token
        # ``alpha`` alone.
        n_queries, heads, _, _, m = w_rows.shape
        w_flat = w_rows.permute(0, 2, 3, 1, 4).reshape(n_queries, 2 * depth, heads * m)
        alpha_padded = w_flat.new_zeros(n_queries, state.segment_max, 2 * depth)
        alpha_padded[state.token_query, state.token_position] = state.alpha.reshape(-1, 2 * depth)
        correction = torch.bmm(alpha_padded, w_flat)
        return rows + correction[state.token_query, state.token_position].view(-1, heads, m)

    def _exact_pair_bias(
        self,
        gamma: Float[Tensor, "Hd K_plus_1"],
        state: ProbeState,
        pair_src: Int[Tensor, " P"],
        pair_dst: Int[Tensor, " P"],
    ) -> Float[Tensor, "P Hd"]:
        """With the identity probe the stack is the powers themselves, so a
        pair's entry is gathered rather than read off an ``n``-wide row: the
        base entry from the stack at the two tokens' endpoints, and the edit
        as ``sum_{a,b} alpha_i^(a) G_{a+b} beta_j^(b)`` with ``beta_j^(b)`` the
        column of ``V^T M^b`` at ``j``'s endpoints."""
        depth = self.cfg.depth
        ends_i = torch.stack([state.token_va, state.token_vb], 1)[pair_dst]
        ends_j = torch.stack([state.token_va, state.token_vb], 1)[pair_src]
        base = 0.0
        for c in range(2):
            for d in range(2):
                base = base + state.stack[:, ends_i[:, c], ends_j[:, d]]
        bias = torch.einsum("hk,kp->ph", gamma, 0.25 * base)
        query = state.token_query[pair_dst]
        alpha = state.alpha[pair_dst]
        beta = 0.5 * (
            state.edit_rows[query[:, None], :, :, ends_j[:, 0, None]].squeeze(1)
            + state.edit_rows[query[:, None], :, :, ends_j[:, 1, None]].squeeze(1)
        )
        """``(P, K, 2)``."""
        g_blocks = self._edit_blocks(gamma, state)
        for s in range(depth):
            outer = sum(alpha[:, a, :, None] * beta[:, s - a, None, :] for a in range(s + 1))
            bias = bias + torch.einsum("pcd,phcd->ph", outer, g_blocks[query, :, s])
        return bias

    def flash_factors(
        self, position: int, state: ProbeState
    ) -> tuple[Float[Tensor, "T Hd m"], Float[Tensor, "T Hd m"]]:
        """The sketch as a (query, key) factor pair for the flash kernel: the
        filtered row scaled by ``s / m`` against the raw row, the same on every
        head. Sketches only; the identity probe is ``n`` wide."""
        if state.exact:
            raise ValueError("the exact kernel is n wide and goes through the pair list.")
        rows = self.filtered_rows(position, state)
        m = state.token_rows.size(-1)
        scale = self.readers[position].scale
        return (scale / m) * rows, self.key_rows(position, state)

    def key_rows(self, position: int, state: ProbeState) -> Float[Tensor, "T Hd m"]:
        """Every token's row on the key side of a sketch, by the block's
        `schema.FilterSides`: the raw row on every head, the block's second
        filter of the corrected stack, or its query filter again, unscaled."""
        match self.readers[position].filter:
            case FilterSides.Q:
                return state.token_rows[0][:, None, :].expand(-1, self.num_heads, -1)
            case FilterSides.QK:
                return self._combine(self.key_coeffs[str(position)], state)
            case FilterSides.Q_EQUALS_K:
                return self._combine(self.coeffs[str(position)], state)
            case unreachable:
                assert_never(unreachable)

    def sketch_cell_rows(
        self,
        state: ProbeState,
        cells: tuple[SketchCell, ...],
        edges: Int[Tensor, "B 2"],
        n: int,
    ) -> Float[Tensor, "T width"]:
        """The columns of the cells read through the sketch, at every token,
        in the cells' order: a walk cell against the token's own indicator is
        its corrected rows at the window's depths against its raw row, over
        ``m``, the return probabilities on the canonical graph; against a
        query endpoint it is the same rows against the endpoint's raw row,
        the sketched entries, read as `endpoint_pass.read_entries` does; the
        Gram is every pair of corrected depths. With the identity probe the
        walk cells are the entries themselves and the Gram is refused.
        Constant inputs, so no graph."""
        depth = self.cfg.depth
        device = state.stack.device
        columns: list[Tensor] = []
        with torch.no_grad():
            for cell in cells:
                match cell.kind:
                    case "gram":
                        if state.corrected is None:
                            raise ValueError("the exact probe's Gram is not implemented.")
                        rows = state.corrected
                        gram = torch.einsum("tam,tbm->tab", rows, rows) / rows.size(-1)
                        index = torch.tensor(gram_index(depth), device=device)
                        columns.append(gram[:, index[:, 0], index[:, 1]])
                    case "walk":
                        columns.append(self._sketched_walk(state, cell, edges, n))
                    case unreachable:
                        assert_never(unreachable)
        return torch.cat(columns, dim=1)

    def _sketched_walk(
        self, state: ProbeState, cell: SketchCell, edges: Int[Tensor, "B 2"], n: int
    ) -> Float[Tensor, "T width"]:
        window = slice(cell.start, cell.stop)
        if cell.signal == VectorName.SELF_MEAN:
            if state.corrected is None:
                gamma = torch.eye(self.cfg.depth + 1, device=state.stack.device)[window]
                index = torch.arange(state.token_va.numel(), device=state.stack.device)
                return self._exact_pair_bias(gamma, state, index, index)
            keys = state.token_rows[0]
            return torch.einsum("tkm,tm->tk", state.corrected[:, window], keys) / keys.size(1)
        if state.corrected is None:
            carried = carry_entries(state.computed, state.factors, state.token_query)
            return read_entries(carried[:, window], cell.signal, cell.post, n)
        endpoints = edges[state.token_query]
        rows = state.corrected[:, window]
        m = rows.size(-1)
        x_u = torch.einsum("tkm,tm->tk", rows, state.stack[0][endpoints[:, 0]]) / m
        x_v = torch.einsum("tkm,tm->tk", rows, state.stack[0][endpoints[:, 1]]) / m
        return read_entries(torch.stack([x_u, x_v], dim=2), cell.signal, cell.post, n)

    def pair_bias(
        self,
        position: int,
        state: ProbeState,
        pair_src: Int[Tensor, " P"],
        pair_dst: Int[Tensor, " P"],
    ) -> Float[Tensor, "P Hd"]:
        """The factor term of every within-segment pair, ``dst`` attending to
        ``src``: the filtered row of ``dst`` against the raw row of ``src``,
        over ``m``; with the identity probe, the entry itself."""
        gamma = self.coeffs[str(position)]
        scale = self.readers[position].scale
        if state.exact:
            return scale * self._exact_pair_bias(gamma, state, pair_src, pair_dst)
        rows = self.filtered_rows(position, state)
        keys = self.key_rows(position, state)
        m = keys.size(-1)

        def product(rows_: Tensor, keys_: Tensor) -> Tensor:
            out = []
            for lo in range(0, pair_src.numel(), _PAIR_CHUNK):
                dst = pair_dst[lo : lo + _PAIR_CHUNK]
                src = pair_src[lo : lo + _PAIR_CHUNK]
                out.append(torch.einsum("phm,phm->ph", rows_[dst], keys_[src]))
            return torch.cat(out, dim=0)

        # Recomputed in backward rather than holding every pair's gathered
        # row, which is ``P * Hd * m`` floats per layer.
        return (scale / m) * checkpoint(product, rows, keys, use_reentrant=False)
