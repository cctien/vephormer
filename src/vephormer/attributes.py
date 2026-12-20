"""The attribute pathway: the dataset's own rows, projected into the residual stream.

Projects raw vertex attributes (and, in principle, edge attributes) from
``input_dim`` to the model's ``hidden_dim`` so they can be added
into the same residual stream as the structural-feature projection.
A single instance is shared across token positions of the same class —
one V-class projection covers both u and v, preserving the u↔v swap
symmetry.

Why pre-norm here is ``layer_norm`` by default while the transformer
trunk uses ``rms_norm``: dataset-provided features arrive with
arbitrary, non-centered statistics (TF-IDF-positive on Planetoid,
binary on OGB-PPA, real-valued on OGB-Collab). LayerNorm's mean
subtraction adapts to that at the input boundary; RMSNorm's pure scale
normalization would leave the dataset-dependent mean for the first
Linear to absorb. Inside the trunk activations are mean-zero by
construction, so RMSNorm is fine there.

When ``kind="mlp"``, the inner FFN type follows the model's ``ffn_type``
and ``mlp_activation`` settings — one knob set controls both trunk and
adapter. The expansion factor is fixed at 1× (``ffn_dim = hidden_dim``)
because the projection is an input adapter, not a representation mixer.
"""

from collections.abc import Iterable
from typing import Literal, assert_never, final

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from vephormer.schema import EdgeLiftTerm
from vephormer.transformer import (
    Activation,
    FeedForward,
    FFNType,
    NormKind,
    SwiGLUFeedForward,
    make_norm,
)

ProjectionKind = Literal["linear", "mlp"]


@final
class AttributeProjection(nn.Module):
    """Pre-norm + Linear (or MLP) for the dataset's attribute rows.

    Shape: ``(*, input_dim) → (*, hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kind: ProjectionKind,
        pre_norm: NormKind,
        ffn_type: FFNType,
        mlp_activation: Activation,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kind = kind
        self.norm = make_norm(pre_norm, input_dim)
        self.proj: nn.Module
        match kind:
            case "linear":
                self.proj = nn.Linear(input_dim, hidden_dim)
            case "mlp":
                # 1× expansion: the projection is an input adapter, not a
                # representation mixer. Full 4× FFN here would dominate the
                # model's parameter count on high-D node-feature datasets.
                ffn_dim = hidden_dim
                match ffn_type:
                    case "gated":
                        self.proj = SwiGLUFeedForward(input_dim, ffn_dim, dim_out=hidden_dim)
                    case "plain":
                        self.proj = FeedForward(
                            input_dim, ffn_dim, activation=mlp_activation, dim_out=hidden_dim
                        )
                    case unreachable:
                        assert_never(unreachable)
            case unreachable:
                assert_never(unreachable)

    def forward(self, x: Float[Tensor, "B D_in"]) -> Float[Tensor, "B H"]:
        return self.proj(self.norm(x))


def gcn_propagate(
    h: Float[Tensor, "N H"], crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"]
) -> Float[Tensor, "N H"]:
    r"""$\hat A h$ with $\hat A = \tilde D^{-1/2} (A + I) \tilde D^{-1/2}$ and
    $\tilde D = D + I$, in float32, over the CSR of a symmetric unweighted $A$
    with no self-loop; the degrees are the CSR's row lengths."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        h = h.float()
        scale = (crow.diff().to(torch.float32) + 1.0).rsqrt().unsqueeze(-1)
        adjacency = torch.sparse_csr_tensor(
            crow.long(),
            col.long(),
            torch.ones(col.numel(), dtype=torch.float32, device=h.device),
            size=(h.size(0), h.size(0)),
        )
        scaled = h * scale
        return scale * (torch.sparse.mm(adjacency, scaled) + scaled)


def unit_sum_rows(x: Float[Tensor, "N D"]) -> Float[Tensor, "N D"]:
    """Each row divided by its sum, a row summing to zero left as it is."""
    total = x.sum(-1, keepdim=True)
    return torch.where(total == 0, x, x / torch.where(total == 0, 1.0, total))


def held_entries(
    crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"], held: Int[Tensor, "B 2"]
) -> Bool[Tensor, " nnz"]:
    r"""Which entries of the CSR stand for a pair of ``held``, in either
    orientation; a row of ``held`` holding ``-1`` names no pair.
    Static in shape, so a compiled forward does not specialize on how many
    pairs a batch holds."""
    n = crow.numel() - 1
    rows = torch.repeat_interleave(
        torch.arange(n, device=col.device), crow.diff(), output_size=col.numel()
    )
    keys = rows * n + col.long()
    u, v = held[:, 0].long(), held[:, 1].long()
    named = u >= 0
    pairs = torch.cat([torch.where(named, u * n + v, -1), torch.where(named, v * n + u, -1)])
    return torch.isin(keys, pairs)


def weighted_gcn_propagate(
    h: Float[Tensor, "N H"],
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"],
) -> Float[Tensor, "N H"]:
    r"""$\hat A h$ with $\hat A = \tilde D^{-1/2} (A_w + I) \tilde D^{-1/2}$ and
    $\tilde D = D_w + I$, $A_w$ the CSR's pattern carrying ``weight`` and $D_w$
    its row sums, in float32; a zero weight is an entry the graph lacks, so a
    weight of ones is `gcn_propagate`."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        h = h.float()
        weight = weight.float()
        degree = torch.segment_reduce(weight, "sum", offsets=crow.long())
        scale = (degree + 1.0).rsqrt().unsqueeze(-1)
        adjacency = torch.sparse_csr_tensor(
            crow.long(), col.long(), weight, size=(h.size(0), h.size(0))
        )
        scaled = h * scale
        return scale * (torch.sparse.mm(adjacency, scaled) + scaled)


AttributeRows = Literal["as_given", "unit_sum"]
BatchEdges = Literal["kept", "removed"]
WeightInit = Literal["torch_default", "xavier_uniform"]


def initialize_linears(linears: Iterable[nn.Linear], weight_init: WeightInit) -> None:
    r"""Initialize each map in place by ``weight_init``.

    ``torch_default`` keeps what `nn.Linear` drew, the weight and the bias each
    $U(\pm 1/\sqrt{\mathrm{fan_{in}}})$, and draws nothing more.
    ``xavier_uniform`` draws the weight $U(\pm\sqrt{6 / (\mathrm{fan_{in}} + \mathrm{fan_{out}})})$
    and zeros the bias, as DGL's ``GraphConv`` and PyG's ``GCNConv`` reset theirs.
    The bound is symmetric in the two fans,
    so the weight stored ``(out, in)`` here draws from the distribution DGL's stored ``(in, out)`` does.
    """
    match weight_init:
        case "torch_default":
            return
        case "xavier_uniform":
            for linear in linears:
                nn.init.xavier_uniform_(linear.weight)
                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)
        case unreachable:
            assert_never(unreachable)


def batch_edge_weight(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    held: Int[Tensor, "B 2"],
    batch_edges: BatchEdges,
    training: bool,
) -> Float[Tensor, " nnz"] | None:
    """The CSR's entry weights a training step propagates over under
    ``removed``, zero at the pairs of ``held``; ``None`` for the whole
    unweighted graph, at evaluation or under ``kept``."""
    if not training:
        return None
    match batch_edges:
        case "kept":
            return None
        case "removed":
            ones = torch.ones(col.numel(), dtype=torch.float32, device=col.device)
            return ones.masked_fill(held_entries(crow, col, held), 0.0)
        case unreachable:
            assert_never(unreachable)


@final
class AttributeGCN(nn.Module):
    r"""The vertex attributes encoded by a GCN over a graph:
    $H^{(0)} = \mathrm{norm}(X)$ and $H^{(l)} = \hat A\, H^{(l-1)} W_l + b_l$
    (`gcn_propagate`), a ReLU and dropout between layers and none after the
    last, every layer ``hidden_dim`` wide.
    The rows of every vertex come out at once, so a caller gathers the
    endpoints' and the ball's from one call.

    In training under ``removed``, $\hat A$ is built on the graph less every
    pair of the batch it holds (`weighted_gcn_propagate`), as HeaRT's GCN
    removes a batch's loss edges from its aggregation, and at evaluation on
    the whole graph; under ``kept`` every step reads the whole graph.

    Shape: ``(N, input_dim), CSR, (B, 2) -> (N, hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        pre_norm: NormKind,
        dropout: float,
        batch_edges: BatchEdges,
        weight_init: WeightInit,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError(f"AttributeGCN needs a layer, got {layers}.")
        self.batch_edges: BatchEdges = batch_edges
        self.norm = make_norm(pre_norm, input_dim)
        self.linears = nn.ModuleList(
            nn.Linear(input_dim if depth == 0 else hidden_dim, hidden_dim)
            for depth in range(layers)
        )
        self.weight_init: WeightInit = weight_init
        self.apply_weight_init()
        self.dropout = nn.Dropout(dropout)

    def apply_weight_init(self) -> None:
        """Start the maps as ``weight_init`` names over what `nn.Linear` drew,
        which a reset of every linear map undoes and must call again."""
        initialize_linears(self.linears, self.weight_init)

    def forward(
        self,
        x: Float[Tensor, "N D_in"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        held: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "N H"]:
        """``held`` names the batch's pairs the graph holds, ``-1`` in a row that
        names none; read only in training under ``removed``."""
        weight = batch_edge_weight(crow, col, held, self.batch_edges, self.training)
        h = self.norm(x)
        for depth, linear in enumerate(self.linears):
            if depth:
                h = self.dropout(F.relu(h))
            # The weight before the propagation, which is then hidden_dim wide.
            projected = F.linear(h, linear.weight)
            propagated = (
                gcn_propagate(projected, crow, col)
                if weight is None
                else weighted_gcn_propagate(projected, crow, col, weight)
            )
            h = propagated + linear.bias
        return h


def mean_neighbours(
    h: Float[Tensor, "N H"],
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"] | None,
) -> Float[Tensor, "N H"]:
    r"""$\sum_{w} A_{vw} h_w / \sum_w A_{vw}$ at every vertex, in float32, over
    the CSR of a symmetric $A$ with no self-loop carrying ``weight`` (ones
    where ``None``), a zero weight being an entry the graph lacks; zero at a
    vertex with no neighbour, as PyG's mean aggregation gives it."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        h = h.float()
        values = (
            torch.ones(col.numel(), dtype=torch.float32, device=h.device)
            if weight is None
            else weight.float()
        )
        degree = torch.segment_reduce(values, "sum", offsets=crow.long())
        adjacency = torch.sparse_csr_tensor(
            crow.long(), col.long(), values, size=(h.size(0), h.size(0))
        )
        total = torch.sparse.mm(adjacency, h)
        return total / degree.clamp(min=1.0).unsqueeze(-1)


@final
class AttributeSAGE(nn.Module):
    r"""The vertex attributes encoded by GraphSAGE over a graph:
    $H^{(0)} = \mathrm{norm}(X)$ and
    $H^{(l)} = \mathrm{mean}_{w \in N(v)} H^{(l-1)}_w W_l + b_l + H^{(l-1)}_v R_l$
    (`mean_neighbours`), a ReLU and dropout between layers and none after the
    last, every layer ``hidden_dim`` wide: PyG's ``SAGEConv`` with its mean
    aggregation, ``lin_l`` the neighbours' map with the bias and ``lin_r`` the
    vertex's own with none.
    ``batch_edges`` is `AttributeGCN`'s.

    Shape: ``(N, input_dim), CSR, (B, 2) -> (N, hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        pre_norm: NormKind,
        dropout: float,
        batch_edges: BatchEdges,
        weight_init: WeightInit,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError(f"AttributeSAGE needs a layer, got {layers}.")
        self.batch_edges: BatchEdges = batch_edges
        self.norm = make_norm(pre_norm, input_dim)
        widths = [input_dim, *(hidden_dim for _ in range(layers))]
        self.neighbours = nn.ModuleList(
            nn.Linear(widths[depth], hidden_dim) for depth in range(layers)
        )
        self.roots = nn.ModuleList(
            nn.Linear(widths[depth], hidden_dim, bias=False) for depth in range(layers)
        )
        self.weight_init: WeightInit = weight_init
        self.apply_weight_init()
        self.dropout = nn.Dropout(dropout)

    def apply_weight_init(self) -> None:
        """As `AttributeGCN.apply_weight_init`."""
        initialize_linears([*self.neighbours, *self.roots], self.weight_init)

    def forward(
        self,
        x: Float[Tensor, "N D_in"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        held: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "N H"]:
        """``held`` names the batch's pairs the graph holds, ``-1`` in a row that
        names none; read only in training under ``removed``."""
        weight = batch_edge_weight(crow, col, held, self.batch_edges, self.training)
        h = self.norm(x)
        for depth, (neighbour, root) in enumerate(zip(self.neighbours, self.roots, strict=True)):
            if depth:
                h = self.dropout(F.relu(h))
            h = neighbour(mean_neighbours(h, crow, col, weight)) + root(h)
        return h


@final
class AttributeLightGCN(nn.Module):
    r"""The vertex attributes encoded by one weight and ``steps`` propagations,
    each step's output weighted by a learned softmax:
    $H^{(0)} = \mathrm{norm}(\rho(X))$, $H^{(1)} = \hat A H^{(0)} W$ with no bias,
    $H^{(k+1)} = \hat A\, \mathrm{drop}(\mathrm{norm}_k(H^{(k)}))$, and
    $\sum_{k=1}^{K} \mathrm{softmax}(\alpha)_k H^{(k)}$ out, $\alpha$ starting at
    zero, so the steps start equally weighted; $\rho$ divides each row by its sum
    under ``unit_sum`` and is the identity under ``as_given``.
    This is the encoder of Refined-GAE's `LightGCN` on Planetoid, with no
    activation between steps.

    In training under ``removed``, $\hat A$ is built on the graph less every pair
    of the batch it holds -- a held-out query's edge is absent from the graph,
    so its training twin is then encoded on a graph without it too --
    and at evaluation on the whole graph.

    Shape: ``(N, input_dim), CSR, (B, 2) -> (N, hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        steps: int,
        pre_norm: NormKind,
        step_norm: NormKind,
        attribute_rows: AttributeRows,
        batch_edges: BatchEdges,
        dropout: float,
        weight_init: WeightInit,
    ):
        super().__init__()
        if steps < 1:
            raise ValueError(f"AttributeLightGCN needs a step, got {steps}.")
        self.attribute_rows: AttributeRows = attribute_rows
        self.batch_edges: BatchEdges = batch_edges
        self.norm = make_norm(pre_norm, input_dim)
        self.weight = nn.Linear(input_dim, hidden_dim, bias=False)
        self.weight_init: WeightInit = weight_init
        self.apply_weight_init()
        self.step_norms = nn.ModuleList(make_norm(step_norm, hidden_dim) for _ in range(steps - 1))
        self.step_logits = nn.Parameter(torch.zeros(steps))
        self.dropout = nn.Dropout(dropout)

    def apply_weight_init(self) -> None:
        """As `AttributeGCN.apply_weight_init`."""
        initialize_linears([self.weight], self.weight_init)

    def _rows(self, x: Float[Tensor, "N D_in"]) -> Float[Tensor, "N D_in"]:
        match self.attribute_rows:
            case "as_given":
                return x
            case "unit_sum":
                return unit_sum_rows(x)
            case unreachable:
                assert_never(unreachable)

    def _weight(
        self, crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"], held: Int[Tensor, "B 2"]
    ) -> Float[Tensor, " nnz"]:
        weight = batch_edge_weight(crow, col, held, self.batch_edges, self.training)
        if weight is None:
            return torch.ones(col.numel(), dtype=torch.float32, device=col.device)
        return weight

    def forward(
        self,
        x: Float[Tensor, "N D_in"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        held: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "N H"]:
        """``held`` names the batch's pairs the graph holds, ``-1`` in a row that
        names none."""
        weight = self._weight(crow, col, held)
        h = weighted_gcn_propagate(self.weight(self.norm(self._rows(x))), crow, col, weight)
        mix = torch.softmax(self.step_logits, dim=0)
        out = mix[0] * h
        for step, norm in enumerate(self.step_norms, start=1):
            h = weighted_gcn_propagate(self.dropout(norm(h)), crow, col, weight)
            out = out + mix[step] * h
        return out


MPLPConvolution = Literal["pure", "gcn"]
MPLPInputs = Literal["attributes", "embedding", "attributes_and_embedding"]


@final
class AttributeMPLPGCN(nn.Module):
    r"""MPLP's encoder (the release's ``models.GCN``): its inputs $X$, the vertex attributes,
    a learned embedding $E$ of every vertex, or both as $[X, E]$, then input dropout, then
    ``layers`` propagations by $\hat A$ (`weighted_gcn_propagate`) with no nonlinearity
    between them, the layers' outputs summed under learned weights that no softmax
    normalizes, $\sum_{l=1}^{L} w_l H^{(l)}$.

    Under ``pure`` (the release's ``puregcn``) one linear map and dropout come first and
    every propagation is parameter-free,
    $H^{(0)} = \mathrm{drop}(\mathrm{drop}_x(X) W + b)$ and $H^{(l)} = \hat A H^{(l-1)}$;
    under ``gcn`` each propagation carries a map of its own, as PyG's ``GCNConv`` does,
    $H^{(0)} = \mathrm{drop}_x(X)$ and $H^{(l)} = \hat A H^{(l-1)} W_l + b_l$.
    The release draws $w \sim N(0, 1)$ at construction and the embedding Xavier-uniform,
    and its ``reset_parameters`` resets neither, so `apply_weight_init` draws both again.

    In training under ``removed`` $\hat A$ is built on the graph less every pair of the
    batch it holds, the release's ``--mask_target``, and at evaluation on the whole graph.

    Shape: ``(N, input_dim), CSR, (B, 2) -> (N, hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        vertex_count: int,
        convolution: MPLPConvolution,
        layers: int,
        inputs: MPLPInputs,
        input_dropout: float,
        dropout: float,
        batch_edges: BatchEdges,
        weight_init: WeightInit,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError(f"AttributeMPLPGCN needs a layer, got {layers}.")
        self.convolution: MPLPConvolution = convolution
        self.inputs: MPLPInputs = inputs
        self.batch_edges: BatchEdges = batch_edges
        self.embedding: nn.Embedding | None = (
            None if inputs == "attributes" else nn.Embedding(vertex_count, hidden_dim)
        )
        width = (0 if inputs == "embedding" else input_dim) + (
            0 if inputs == "attributes" else hidden_dim
        )
        self.input_dropout = nn.Dropout(input_dropout)
        self.dropout = nn.Dropout(dropout)
        self.linears = nn.ModuleList(
            [nn.Linear(width, hidden_dim)]
            if convolution == "pure"
            else [
                nn.Linear(width if depth == 0 else hidden_dim, hidden_dim)
                for depth in range(layers)
            ]
        )
        self.layers = layers
        self.layer_weights = nn.Parameter(torch.randn(layers))
        self.weight_init: WeightInit = weight_init
        self.apply_weight_init()

    def apply_weight_init(self) -> None:
        """Start the maps as ``weight_init`` names over what `nn.Linear` drew, the layer
        weights $N(0, 1)$ and the embedding Xavier-uniform, as the release builds them;
        a reset of every linear map undoes the first and must call this again."""
        initialize_linears(self.linears, self.weight_init)
        with torch.no_grad():
            self.layer_weights.normal_()
        if self.embedding is not None:
            nn.init.xavier_uniform_(self.embedding.weight)

    def _inputs(self, x: Float[Tensor, "N D_in"]) -> Float[Tensor, "N D"]:
        match self.inputs:
            case "attributes":
                return x
            case "embedding":
                assert self.embedding is not None
                return self.embedding.weight
            case "attributes_and_embedding":
                assert self.embedding is not None
                return torch.cat([x, self.embedding.weight.to(x.dtype)], dim=1)
            case unreachable:
                assert_never(unreachable)

    def forward(
        self,
        x: Float[Tensor, "N D_in"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        held: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "N H"]:
        """``held`` names the batch's pairs the graph holds, ``-1`` in a row that names none;
        read only in training under ``removed``."""
        weight = batch_edge_weight(crow, col, held, self.batch_edges, self.training)
        if weight is None:
            weight = torch.ones(col.numel(), dtype=torch.float32, device=col.device)
        h = self.input_dropout(self._inputs(x))
        out = torch.zeros((), dtype=torch.float32, device=x.device)
        match self.convolution:
            case "pure":
                h = self.dropout(self.linears[0](h))
                for depth in range(self.layers):
                    h = weighted_gcn_propagate(h, crow, col, weight)
                    out = out + self.layer_weights[depth] * h
            case "gcn":
                for depth, linear in enumerate(self.linears):
                    projected = F.linear(h, linear.weight)
                    h = weighted_gcn_propagate(projected, crow, col, weight) + linear.bias
                    out = out + self.layer_weights[depth] * h
            case unreachable:
                assert_never(unreachable)
        return out


@final
class AttributeSIGN(nn.Module):
    r"""BUDDY's propagated attributes (the reference's ``HashDataset._generate_sign_features``),
    parameter-free and in float32: $\hat A X$ (`gcn_propagate`) at ``sign_k`` 0, and otherwise
    $[X, \hat A X, \dots, \hat A X]$ with ``sign_k`` copies of $\hat A X$, since the reference's
    loop propagates the attributes themselves at every step rather than the last step's output.
    The rows are a function of the graph alone, so they are built once a graph and kept for the
    last two graphs while their CSR tensors return, an eval tick swapping the test graph in and
    the training graph back; BUDDY's predictor (`structural_heads.BUDDYPairHead`) reads them.

    Shape: ``(N, input_dim), CSR, (B, 2) -> (N, width)``.
    """

    def __init__(self, input_dim: int, sign_k: int):
        super().__init__()
        if sign_k < 0:
            raise ValueError(f"AttributeSIGN takes a non-negative sign_k, got {sign_k}.")
        self.input_dim = input_dim
        self.sign_k = sign_k
        self._rows: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []

    @property
    def width(self) -> int:
        """The width of a row: the attributes once at ``sign_k`` 0, else ``sign_k + 1`` times."""
        return self.input_dim * (1 if self.sign_k == 0 else self.sign_k + 1)

    def apply_weight_init(self) -> None:
        """Nothing to start: the rows hold no parameter."""

    def forward(
        self,
        x: Float[Tensor, "N D_in"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        held: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "N W"]:
        """``held`` is unread: the reference propagates over the whole graph at every step."""
        del held
        for held_x, held_crow, held_col, rows in self._rows:
            if held_x is x and held_crow is crow and held_col is col:
                return rows
        with torch.no_grad():
            propagated = gcn_propagate(x, crow, col)
            rows = (
                propagated
                if self.sign_k == 0
                else torch.cat([x.float(), *([propagated] * self.sign_k)], dim=-1)
            )
        self._rows = [*self._rows[-1:], (x, crow, col, rows)]
        return rows


def lazy_plus_correction(
    stack_u: Float[Tensor, "B k_plus_1 d"],
    stack_v: Float[Tensor, "B k_plus_1 d"],
    deg_u: Float[Tensor, " B"],
    deg_v: Float[Tensor, " B"],
    is_edge: Bool[Tensor, " B"],
) -> Float[Tensor, "B k_plus_1 d"]:
    r"""The smoothed rows at ``u``, re-read on ``G^+ = G u {(u, v)}``.

    Restores train-eval invariance to a propagated node feature. Smoothing runs
    on the training graph, where a *training* positive's own edge is present and
    a held-out one's is not, so the row read at ``u`` carries ``x_v`` for the
    first and not the second. Under the additive canonical the edge is present
    for every query, and the difference goes away.

    Exact for the lazy walk ``M = (I + P)/2`` at depths 0, 1 and 2, from the
    on-``G`` stack alone, because ``(A M^k X)[u] = d_u (2 M^(k+1) X[u] -
    M^k X[u])`` recovers the neighbourhood sum the edited row needs::

        M'X[u]   = (x_u + ((A X)[u] + x_v) / (d_u + 1)) / 2
        M'^2X[u] = (M'X[u] + ((A M X)[u] + M'X[v]) / (d_u + 1)) / 2

    It is not exact from depth 3, where the correction at ``u`` needs the
    per-depth delta summed over ``u``'s *neighbours* and this two-endpoint
    state carries only the endpoints' own. The general form is the Duhamel one
    ``AttributeCanonicalName`` records, whose extra ingredient is the corrected
    endpoint powers of ``M'``; the schema refuses the depths this cannot reach
    rather than returning a plausible wrong row.

    ``is_edge`` marks the queries the additive canonical leaves alone -- the
    edge is already there, so editing it in again would double-count the
    endpoint. Those rows pass through unchanged.
    """
    keep = (~is_edge).reshape(-1, 1, 1)
    inv_u = 1.0 / (deg_u + 1.0).reshape(-1, 1)
    inv_v = 1.0 / (deg_v + 1.0).reshape(-1, 1)
    du = deg_u.reshape(-1, 1)
    dv = deg_v.reshape(-1, 1)

    depth = stack_u.size(1)
    out = [stack_u[:, 0]]
    prev_u, prev_v = stack_u[:, 0], stack_v[:, 0]
    for k in range(1, depth):
        # (A M^(k-1) X) at each endpoint, recovered from two cached depths.
        adj_u = du * (2.0 * stack_u[:, k] - stack_u[:, k - 1])
        adj_v = dv * (2.0 * stack_v[:, k] - stack_v[:, k - 1])
        next_u = 0.5 * (prev_u + (adj_u + prev_v) * inv_u)
        next_v = 0.5 * (prev_v + (adj_v + prev_u) * inv_v)
        prev_u, prev_v = next_u, next_v
        out.append(prev_u)
    corrected = torch.stack(out, dim=1)
    return torch.where(keep, corrected, stack_u)


@final
class EdgeLift(nn.Module):
    """An edge token's attribute input, from its endpoints' attribute embeddings.

    Concatenates the `EdgeLiftTerm`s of the two embeddings, in the order
    named, and projects the result to ``hidden_dim``. Each term is symmetric
    under the endpoint swap, so ``forward(a, b)`` and ``forward(b, a)`` are
    bit-identical, and one instance serves every edge token a model has, as
    one V projection serves every vertex token. The operands are embeddings
    already formed once per vertex, so an edge token costs two gathers and
    this call, never a gather of raw rows.

    Shape: ``(*, hidden_dim), (*, hidden_dim) -> (*, hidden_dim)``.
    """

    def __init__(self, hidden_dim: int, terms: tuple[EdgeLiftTerm, ...]):
        super().__init__()
        if not terms:
            raise ValueError("EdgeLift needs at least one term.")
        if len(set(terms)) != len(terms):
            raise ValueError(f"EdgeLift terms repeat: {terms!r}.")
        self.terms = terms
        self.proj = nn.Linear(hidden_dim * len(terms), hidden_dim)

    def forward(
        self, a: Float[Tensor, "*batch hidden"], b: Float[Tensor, "*batch hidden"]
    ) -> Float[Tensor, "*batch hidden"]:
        return self.proj(torch.cat([_lift_term(term, a, b) for term in self.terms], dim=-1))


def _lift_term(
    term: EdgeLiftTerm, a: Float[Tensor, "*batch hidden"], b: Float[Tensor, "*batch hidden"]
) -> Float[Tensor, "*batch hidden"]:
    match term:
        case EdgeLiftTerm.SUM:
            return a + b
        case EdgeLiftTerm.HADAMARD:
            return a * b
        case EdgeLiftTerm.ABS_DIFF:
            return (a - b).abs()
        case unreachable:
            assert_never(unreachable)
