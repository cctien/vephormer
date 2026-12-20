"""Trunk-free scorers that read the graph beside the encoder's rows: MPLP+'s estimate of the
pair's walk counts by random signatures (`MPLPPairHead`), Neo-GNN's learned neighbourhood
overlap mixed with a feature MLP (`NeoGNNPairHead`), and BUDDY's counts at each pair of
distances estimated from MinHash and HyperLogLog sketches (`BUDDYPairHead`).

Each reads every vertex's encoder row, the graph's CSR and the query edge's token, where the
pair heads of `pair_head` read the query's three tokens alone.
The graph a head reads is the one the encoder propagates over, a training batch's own edges
removed or kept as the encoder's ``batch_edges`` says, except Neo-GNN's overlap, which reads
the whole graph at every step, as its reference does.
"""

import math
from typing import Literal, assert_never, final

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from vephormer.pair_head import PairMLPHead
from vephormer.schema import PairTerm
from vephormer.sketches import (
    HashHops,
    SketchTables,
    build_sketch_tables,
    feature_count,
    subgraph_features,
)
from vephormer.transformer import Activation

SIGNATURE_FLOOR = 64
"""The fewest random coordinates a signature keeps beside its hub one-hots; the release
(``node_label.MINIMUM_SIGNATURE_DIM``) refuses a hub threshold that leaves fewer."""

NodeWeight = Literal["mlp", "resource_allocation", "adamic_adar", "none"]
MPLPQueryEdge = Literal["unread", "concatenated"]


def draw_signatures(count: int, dim: int, device: torch.device) -> Float[Tensor, "count dim"]:
    """``count`` vectors of ``dim`` entries, each $\\pm 1$ with probability one half, drawn
    from the global generator as torchhd's MAP ``random`` draws them: one Bernoulli bool a
    coordinate, true read as $-1$."""
    select = torch.empty((count, dim), dtype=torch.bool, device=device).bernoulli_()
    return torch.where(select, -1.0, 1.0)


def _csr_matvec(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"],
    x: Float[Tensor, "N D"],
) -> Float[Tensor, "N D"]:
    n = crow.numel() - 1
    adjacency = torch.sparse_csr_tensor(crow.long(), col.long(), weight, size=(n, n))
    return torch.sparse.mm(adjacency, x)


def two_hop_subset(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"],
    edges: Int[Tensor, "B 2"],
) -> Bool[Tensor, " N"]:
    """Every vertex within two hops of an endpoint of ``edges``, over the entries whose weight
    is nonzero: the vertex set of PyG's ``k_hop_subgraph`` at ``k = 2``, which the release draws
    its signatures over."""
    n = crow.numel() - 1
    reached = torch.zeros(n, dtype=torch.float32, device=col.device)
    reached[edges.reshape(-1)] = 1.0
    for _ in range(2):
        grown = _csr_matvec(crow, col, weight, reached.unsqueeze(-1)).squeeze(-1)
        reached = ((reached + grown) > 0).to(torch.float32)
    return reached > 0


def mplp_signatures(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"],
    edges: Int[Tensor, "B 2"],
    signature_dim: int,
    hub_degree: int | None,
) -> Float[Tensor, "N F"]:
    r"""The release's ``NodeLabel.get_random_node_vectors`` over the two-hop subgraph of
    ``edges``: a vertex outside it holds zero; a hub, one whose degree within the induced
    subgraph is at least ``hub_degree``, a one-hot coordinate of its own, the $i$-th hub in
    ascending vertex order the $i$-th coordinate; every other vertex of the subgraph, in
    ascending order, a draw of `draw_signatures` scaled to unit norm over the
    ``signature_dim`` less the hubs' coordinates.

    Raises:
        ValueError: so many hubs that fewer than `SIGNATURE_FLOOR` random coordinates remain,
            as the release refuses it.
    """
    n = crow.numel() - 1
    subset = two_hop_subset(crow, col, weight, edges)
    hubs = torch.zeros_like(subset)
    if hub_degree is not None:
        inside = _csr_matvec(crow, col, weight, subset.to(torch.float32).unsqueeze(-1)).squeeze(-1)
        hubs = subset & (inside >= hub_degree)
    hub_count = int(hubs.sum())
    if hub_count + SIGNATURE_FLOOR > signature_dim:
        raise ValueError(
            f"{hub_count} vertices have degree at least {hub_degree} in the batch's subgraph, "
            f"leaving fewer than {SIGNATURE_FLOOR} of {signature_dim} coordinates random; raise "
            "the hub degree."
        )
    rand_dim = signature_dim - hub_count
    others = (subset & ~hubs).nonzero().squeeze(-1)
    signatures = torch.zeros(n, signature_dim, dtype=torch.float32, device=col.device)
    hub_ids = hubs.nonzero().squeeze(-1)
    signatures[hub_ids, torch.arange(hub_count, device=col.device)] = 1.0
    drawn = draw_signatures(others.numel(), rand_dim, col.device) * math.sqrt(1 / rand_dim)
    signatures[others, hub_count:] = drawn
    return signatures


def mplp_counts(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    weight: Float[Tensor, " nnz"],
    edges: Int[Tensor, "B 2"],
    signatures: Float[Tensor, "N F"],
) -> Float[Tensor, "B 8"]:
    r"""MPLP+'s eight structural estimates of each pair (the release's
    ``NodeLabel.propagation_only``), in float32, the signatures $x$ already scaled by the node
    weights: with $o = A x$ and $t = A o$ at the endpoints,
    $\langle o_u, o_v \rangle$, $\langle o_u, t_v \rangle$, $\langle t_u, o_v \rangle$,
    $\langle t_u - d_u x_u, t_v - d_v x_v \rangle$, $\langle o_u, t_u \rangle$,
    $\langle o_v, t_v \rangle$, $d_u$ and $d_v$, $d$ the degree.
    A vertex outside the two-hop subgraph holds a zero signature, so every term at an endpoint
    is the release's over its subgraph."""
    with torch.autocast(device_type=signatures.device.type, enabled=False):
        weight = weight.float()
        degree = torch.segment_reduce(weight, "sum", offsets=crow.long())
        one_hop = _csr_matvec(crow, col, weight, signatures)
        two_hop = _csr_matvec(crow, col, weight, one_hop)
        u, v = edges[:, 0], edges[:, 1]
        o_u, o_v, t_u, t_v = one_hop[u], one_hop[v], two_hop[u], two_hop[v]
        d_u, d_v = degree[u], degree[v]
        return torch.stack(
            [
                (o_u * o_v).sum(-1),
                (o_u * t_v).sum(-1),
                (t_u * o_v).sum(-1),
                (
                    (t_u - d_u.unsqueeze(-1) * signatures[u])
                    * (t_v - d_v.unsqueeze(-1) * signatures[v])
                ).sum(-1),
                (o_u * t_u).sum(-1),
                (o_v * t_v).sum(-1),
                d_u,
                d_v,
            ],
            dim=1,
        )


def _norm_drop_relu(dim: int, dropout: float, affine: bool) -> list[nn.Module]:
    return [nn.BatchNorm1d(dim, affine=affine), nn.Dropout(dropout), nn.ReLU()]


@final
class MPLPPairHead(nn.Module):
    r"""MPLP+'s predictor (the release's ``models.MPLP`` with ``prop_type="prop_only"``):
    the eight walk-count estimates of `mplp_counts` through a linear map, a batch norm,
    dropout and a ReLU, beside $h_u \odot h_v$ through two such layers, and a linear map of
    the two concatenated, $h_e$ appended under ``concatenated``, to the logit.

    The signatures are drawn afresh at every forward (`mplp_signatures`) and scaled by each
    vertex's weight: under ``mlp`` a two-layer MLP of $[h, d]$ plus one, under
    ``resource_allocation`` $(d + 1)^{-1/2}$, under ``adamic_adar``
    $\log(d + 1)^{-1/2}$ with a non-finite weight zero, and none under ``none``.

    Shape: ``(N, H), CSR, (B, 2), (B, H) -> (B,)``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        signature_dim: int,
        hub_degree: int | None,
        node_weight: NodeWeight,
        dropout: float,
        label_dropout: float,
        batchnorm_affine: bool,
        query_edge: MPLPQueryEdge,
    ):
        super().__init__()
        self.signature_dim = signature_dim
        self.hub_degree = hub_degree
        self.node_weight: NodeWeight = node_weight
        self.query_edge: MPLPQueryEdge = query_edge
        self.node_weight_encode: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(hidden_dim + 1, 32),
                *_norm_drop_relu(32, dropout, batchnorm_affine),
                nn.Linear(32, 1),
            )
            if node_weight == "mlp"
            else None
        )
        self.struct_encode = nn.Sequential(
            nn.Linear(8, 8), *_norm_drop_relu(8, label_dropout, batchnorm_affine)
        )
        self.feat_encode = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            *_norm_drop_relu(hidden_dim, dropout, batchnorm_affine),
            nn.Linear(hidden_dim, hidden_dim),
            *_norm_drop_relu(hidden_dim, dropout, batchnorm_affine),
        )
        edge_width = hidden_dim if query_edge == "concatenated" else 0
        self.classifier = nn.Linear(hidden_dim + 8 + edge_width, 1)

    def reset_parameters(self) -> None:
        """Every linear map and batch norm back at its construction draw, running statistics
        included, as the release's ``reset_parameters``."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.BatchNorm1d)):
                module.reset_parameters()

    def vertex_weight(
        self, h: Float[Tensor, "N H"], degree: Float[Tensor, " N"]
    ) -> Float[Tensor, " N"] | None:
        """Each vertex's signature scale, ``None`` under ``none``."""
        match self.node_weight:
            case "mlp":
                assert self.node_weight_encode is not None
                read = torch.cat([h, degree.unsqueeze(-1).to(h.dtype)], dim=1)
                return self.node_weight_encode(read).squeeze(-1).float() + 1
            case "resource_allocation":
                return torch.nan_to_num((degree + 1).rsqrt(), nan=0.0, posinf=0.0, neginf=0.0)
            case "adamic_adar":
                return torch.nan_to_num(
                    torch.log(degree + 1).rsqrt(), nan=0.0, posinf=0.0, neginf=0.0
                )
            case "none":
                return None
            case unreachable:
                assert_never(unreachable)

    def forward(
        self,
        h: Float[Tensor, "N H"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        weight: Float[Tensor, " nnz"],
        edges: Int[Tensor, "B 2"],
        h_e: Float[Tensor, "B H"],
    ) -> Float[Tensor, " B"]:
        """``weight`` is the graph's entry weights the encoder propagated over, zero at an
        entry the step removed."""
        degree = torch.segment_reduce(weight.float(), "sum", offsets=crow.long())
        scale = self.vertex_weight(h, degree)
        signatures = mplp_signatures(crow, col, weight, edges, self.signature_dim, self.hub_degree)
        if scale is not None:
            signatures = signatures * scale.unsqueeze(-1)
        counts = mplp_counts(crow, col, weight, edges, signatures)
        structure = self.struct_encode(counts)
        features = self.feat_encode(h[edges[:, 0]] * h[edges[:, 1]])
        parts = [features, structure.to(features.dtype)]
        match self.query_edge:
            case "unread":
                pass
            case "concatenated":
                parts.append(h_e.to(features.dtype))
            case unreachable:
                assert_never(unreachable)
        return self.classifier(torch.cat(parts, dim=1)).squeeze(-1)


NeoGNNAdjacency = Literal["upper_triangle", "symmetric"]
StructureDType = Literal["float64", "float32"]


def _dtype(name: StructureDType) -> torch.dtype:
    match name:
        case "float64":
            return torch.float64
        case "float32":
            return torch.float32
        case unreachable:
            assert_never(unreachable)


def neognn_structure(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    adjacency: NeoGNNAdjacency,
    beta: float | None,
    dtype: torch.dtype,
) -> tuple[Int[Tensor, " N1"], Int[Tensor, " m"], Float[Tensor, " m"]]:
    r"""Neo-GNN's structural matrix $A_1 + \beta A_1^2$ as a CSR with sorted columns, $A_1$ the
    graph's entries under ``symmetric`` or those above the diagonal under ``upper_triangle``,
    each entry 1, and $A_1$ alone where ``beta`` is ``None``."""
    n = crow.numel() - 1
    rows = torch.repeat_interleave(
        torch.arange(n, device=col.device), crow.diff(), output_size=col.numel()
    )
    keep = (
        col.long() > rows
        if adjacency == "upper_triangle"
        else torch.ones_like(rows, dtype=torch.bool)
    )
    first = torch.sparse_coo_tensor(
        torch.stack([rows[keep], col.long()[keep]]),
        torch.ones(int(keep.sum()), dtype=dtype, device=col.device),
        (n, n),
    ).coalesce()
    matrix = first if beta is None else (first + beta * torch.sparse.mm(first, first)).coalesce()
    csr = matrix.to_sparse_csr()
    return csr.crow_indices(), csr.col_indices(), csr.values()


def row_overlap(
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " m"],
    values: Float[Tensor, " m"],
    edges: Int[Tensor, "B 2"],
) -> Float[Tensor, " B"]:
    r"""$\sum_k M_{uk} M_{vk}$ for every pair, over a CSR whose columns are sorted within each
    row, by matching the two rows' stored entries; differentiable in ``values``."""
    n = crow.numel() - 1

    def entries(vertex: Int[Tensor, " B"]) -> tuple[Tensor, Tensor]:
        starts = crow[vertex].long()
        counts = (crow[vertex + 1] - crow[vertex]).long()
        pair = torch.repeat_interleave(torch.arange(vertex.numel(), device=col.device), counts)
        before = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        index = (
            torch.repeat_interleave(starts, counts)
            + torch.arange(pair.numel(), device=col.device)
            - before
        )
        return pair * n + col[index].long(), index

    key_u, index_u = entries(edges[:, 0])
    key_v, index_v = entries(edges[:, 1])
    out = values.new_zeros(edges.size(0))
    if key_u.numel() == 0 or key_v.numel() == 0:
        return out
    at = torch.searchsorted(key_u, key_v).clamp(max=key_u.numel() - 1)
    hit = key_u[at] == key_v
    product = values[index_u[at[hit]]] * values[index_v[hit]]
    return out.index_add(0, key_v[hit] // n, product)


def _scalar_mlp(width: int, dtype: torch.dtype) -> nn.Sequential:
    return nn.Sequential(nn.Linear(1, width), nn.ReLU(), nn.Linear(width, 1)).to(dtype)


@final
class NeoGNNPairHead(nn.Module):
    r"""Neo-GNN's scorer as HeaRT runs it (``baseline_models/neognn.py``): a structural score
    $p_s = \sigma(g_\phi(\sum_k M_{uk} M_{vk} f_n(c_k)^2))$ over the structural matrix $M$
    (`neognn_structure`), $c_k = \sum_i f_e(M_{ik})$ over the stored entries of column $k$, and
    a feature score $p_f = \sigma(\mathrm{MLP}(\cdot))$ over the named terms of the query's
    tokens (`pair_head.PairMLPHead`, HeaRT's ``mlp_score``), mixed as
    $p = a_0 p_s + a_1 p_f$ with $a = \mathrm{softmax}(\alpha)$, $\alpha$ starting at zero.
    $f_e$, $f_n$ and $g_\phi$ are scalar MLPs of one hidden ReLU layer in ``dtype``, and $M$
    reads the whole graph whatever the encoder's batch edges.

    In training it returns $[p_s, p_f, p + 10^{-15}]$ for `config.TrainLossName.NEO_GNN`,
    at evaluation the logit of $p$, $\log p - \log(1 - p)$ with each side a log-sum of the two
    terms in ``dtype``, which ranks the pairs as $p$ does, stays finite where $p$ rounds to one,
    and keeps apart in float32 the probabilities near one that float32 would round together.

    Shape: ``(N, H), CSR, (B, 2), (B, H) -> (B, 3)`` in training, ``(B,)`` otherwise.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        terms: tuple[PairTerm, ...],
        hidden_layers: int,
        width: int,
        activation: Activation,
        dropout: float,
        adjacency: NeoGNNAdjacency,
        beta: float | None,
        edge_dim: int,
        node_dim: int,
        score_dim: int,
        structure_dtype: StructureDType,
    ):
        super().__init__()
        self.adjacency: NeoGNNAdjacency = adjacency
        self.beta = beta
        self.dtype = _dtype(structure_dtype)
        self.feature = PairMLPHead(
            hidden_dim=hidden_dim,
            terms=terms,
            hidden_layers=hidden_layers,
            width=width,
            activation=activation,
            dropout=dropout,
            norm="none",
        )
        self.f_edge = _scalar_mlp(edge_dim, self.dtype)
        self.f_node = _scalar_mlp(node_dim, self.dtype)
        self.g_phi = _scalar_mlp(score_dim, self.dtype)
        self.alpha = nn.Parameter(torch.zeros(2))
        self._structures: list[tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor]]] = []

    def reset_parameters(self) -> None:
        """The mix back at zero and every map at its `nn.Linear` draw, as HeaRT's
        ``NeoGNN.reset_parameters``; the feature MLP's maps are the caller's."""
        with torch.no_grad():
            self.alpha.zero_()
        for mlp in (self.f_edge, self.f_node, self.g_phi):
            for module in mlp.modules():
                if isinstance(module, nn.Linear):
                    module.reset_parameters()

    def structure(
        self, crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """`neognn_structure` of the graph, built once a graph and kept for the last two graphs
        while their CSR tensors return, an eval tick swapping the test graph in and the
        training graph back; holding the tensors keeps another graph from reusing their
        storage."""
        for held_crow, held_col, built in self._structures:
            if held_crow is crow and held_col is col:
                return built
        built = neognn_structure(crow, col, self.adjacency, self.beta, self.dtype)
        self._structures = [*self._structures[-1:], (crow, col, built)]
        return built

    def forward(
        self,
        h_u: Float[Tensor, "B H"],
        h_v: Float[Tensor, "B H"],
        h_e: Float[Tensor, "B H"],
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        edges: Int[Tensor, "B 2"],
    ) -> Float[Tensor, "B ..."]:
        feature_logit = self.feature(h_u, h_v, h_e).float()
        feature = torch.sigmoid(feature_logit).to(self.dtype)
        with torch.autocast(device_type=h_u.device.type, enabled=False):
            s_crow, s_col, s_values = self.structure(crow, col)
            column_sum = torch.zeros(crow.numel() - 1, 1, dtype=self.dtype, device=col.device)
            column_sum = column_sum.index_add(0, s_col.long(), self.f_edge(s_values.unsqueeze(-1)))
            node = self.f_node(column_sum).squeeze(-1)
            weighted = s_values * node[s_col.long()]
            overlap = row_overlap(s_crow, s_col, weighted, edges)
            structure_logit = self.g_phi(overlap.unsqueeze(-1)).squeeze(-1)
            mix = torch.softmax(self.alpha, dim=0).to(self.dtype)
            if self.training:
                structure = torch.sigmoid(structure_logit)
                joint = mix[0] * structure + mix[1] * feature
                return torch.stack([structure, feature, joint + 1e-15], dim=1)
            # log p - log(1 - p), each side a log-sum of the two terms, so a mix that rounds
            # to one stays finite and ordered.
            logits = torch.stack([structure_logit, feature_logit.to(self.dtype)])
            log_mix = torch.log(mix).unsqueeze(-1)
            present = torch.logsumexp(log_mix + F.logsigmoid(logits), dim=0)
            absent = torch.logsumexp(log_mix + F.logsigmoid(-logits), dim=0)
            return present - absent


BUDDYNodeFeatures = Literal["none", "linear", "sign"]
BUDDYQueryEdge = Literal["unread", "concatenated"]


@final
class BUDDYPairHead(nn.Module):
    r"""BUDDY's predictor (the reference's ``model.BUDDY``): the pair's subgraph features
    (`sketches.subgraph_features`, with their degree-normalized copies under
    ``normalized_counts``) through a linear map, a batch norm, a ReLU and dropout
    ``label_dropout``; beside them the endpoints' propagated attributes (`attributes.AttributeSIGN`)
    mapped to the hidden width, by one linear map under ``linear`` or by SIGN under ``sign``,
    multiplied elementwise and passed through a linear map, a batch norm, a ReLU and dropout
    ``feature_dropout``; beside both under ``resource_allocation`` the pair's RA through a batch
    norm; and a linear map of the concatenation, $h_e$ appended under ``concatenated``, to the
    logit.
    SIGN maps each of the ``sign_k + 1`` blocks of a row by a linear map, a batch norm taken over
    the batch's first endpoints and again over its second, a ReLU and dropout ``sign_dropout``,
    and the blocks' concatenation by a linear map.

    The sketches are built once a graph (`sketches.build_sketch_tables`) on the graph the model
    holds, every training positive's own edge included, as the reference hashes the training
    graph, and kept for the last two graphs while their CSR tensors return.
    They, the degrees and RA are float32 outside autocast, as the reference's are.

    Shape: ``(N, W) | None, CSR, (B, 2), (B, H) -> (B,)``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        hops: HashHops,
        num_perm: int,
        use_zero_one: bool,
        floor: bool,
        normalized_counts: bool,
        resource_allocation: bool,
        label_dropout: float,
        feature_dropout: float,
        node_features: BUDDYNodeFeatures,
        attribute_dim: int,
        sign_k: int,
        sign_dropout: float,
        query_edge: BUDDYQueryEdge,
    ):
        super().__init__()
        self.hops: HashHops = hops
        self.num_perm = num_perm
        self.use_zero_one = use_zero_one
        self.floor = floor
        self.normalized_counts = normalized_counts
        self.node_features: BUDDYNodeFeatures = node_features
        self.query_edge: BUDDYQueryEdge = query_edge
        self.sign_k = sign_k
        self.label_dropout = nn.Dropout(label_dropout)
        self.feature_dropout = nn.Dropout(feature_dropout)
        self.sign_dropout = nn.Dropout(sign_dropout)
        counts = feature_count(hops) * (2 if normalized_counts else 1)
        self.label_lin_layer = nn.Linear(counts, counts)
        self.bn_labels = nn.BatchNorm1d(counts)
        self.lin_feat: nn.Linear | None = None
        self.sign_lins = nn.ModuleList()
        self.sign_bns = nn.ModuleList()
        self.sign_out: nn.Linear | None = None
        self.lin_out: nn.Linear | None = None
        self.bn_feats: nn.BatchNorm1d | None = None
        match node_features:
            case "none":
                pass  # the reference's --use_feature 0: the score reads no attribute
            case "linear":
                self.lin_feat = nn.Linear(attribute_dim, hidden_dim)
            case "sign":
                for _ in range(sign_k + 1):
                    self.sign_lins.append(nn.Linear(attribute_dim, hidden_dim))
                    self.sign_bns.append(nn.BatchNorm1d(hidden_dim))
                self.sign_out = nn.Linear((sign_k + 1) * hidden_dim, hidden_dim)
            case unreachable:
                assert_never(unreachable)
        if node_features != "none":
            self.lin_out = nn.Linear(hidden_dim, hidden_dim)
            self.bn_feats = nn.BatchNorm1d(hidden_dim)
        self.bn_ra = nn.BatchNorm1d(1) if resource_allocation else None
        width = (
            counts
            + (0 if node_features == "none" else hidden_dim)
            + (1 if resource_allocation else 0)
            + (hidden_dim if query_edge == "concatenated" else 0)
        )
        self.lin = nn.Linear(width, 1)
        self._graphs: list[tuple[Tensor, Tensor, SketchTables, Tensor, Tensor]] = []

    def reset_parameters(self) -> None:
        """Every linear map and batch norm back at its construction draw, running statistics
        included, as a model the reference builds anew for each run starts."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.BatchNorm1d)):
                module.reset_parameters()

    def graph_state(
        self, crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"]
    ) -> tuple[SketchTables, Float[Tensor, " N"], Float[Tensor, " nnz"]]:
        """The graph's sketches, its degrees, and each entry's weight
        $d_{\\mathrm{col}}^{-1/2}$ in float64, whose row overlap is RA; built once a graph."""
        for held_crow, held_col, tables, degree, ra_weight in self._graphs:
            if held_crow is crow and held_col is col:
                return tables, degree, ra_weight
        with torch.no_grad():
            tables = build_sketch_tables(crow, col, self.hops, self.num_perm)
            degree = crow.diff().to(torch.float32)
            inverse = torch.nan_to_num(1.0 / crow.diff().to(torch.float64), posinf=0.0)
            ra_weight = inverse.sqrt()[col.long()]
        self._graphs = [*self._graphs[-1:], (crow, col, tables, degree, ra_weight)]
        return tables, degree, ra_weight

    def _structure(
        self, crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"], edges: Int[Tensor, "B 2"]
    ) -> tuple[Float[Tensor, "B F"], Float[Tensor, " B"] | None]:
        """The pair's counts, normalized as the reference's ``_append_degree_normalised`` under
        ``normalized_counts``, and its RA, $\\sum_k A_{uk} A_{vk} / d_k$, where read."""
        tables, degree, ra_weight = self.graph_state(crow, col)
        with torch.autocast(device_type=edges.device.type, enabled=False):
            counts = subgraph_features(edges, tables, self.hops, self.use_zero_one, self.floor)
            if self.normalized_counts:
                normaliser = torch.sqrt(degree[edges[:, 0]] * degree[edges[:, 1]])
                normed = torch.divide(counts, normaliser.unsqueeze(dim=1))
                normed[torch.isnan(normed)] = 0
                normed[torch.isinf(normed)] = 0
                counts = torch.cat([counts, normed], dim=1)
            ra = (
                None
                if self.bn_ra is None
                else row_overlap(crow, col, ra_weight, edges).to(torch.float32)
            )
        return counts, ra

    def _sign(self, pair: Float[Tensor, "B 2 W"]) -> Float[Tensor, "B 2 H"]:
        assert self.sign_out is not None
        blocks = torch.tensor_split(pair, self.sign_k + 1, dim=-1)
        mapped = []
        for linear, norm, block in zip(self.sign_lins, self.sign_bns, blocks, strict=True):
            h = linear(block)
            h = torch.stack([norm(h[:, 0, :]), norm(h[:, 1, :])], dim=1)
            mapped.append(self.sign_dropout(F.relu(h)))
        return self.sign_out(torch.cat(mapped, dim=-1))

    def forward(
        self,
        rows: Float[Tensor, "N W"] | None,
        crow: Int[Tensor, " N1"],
        col: Int[Tensor, " nnz"],
        edges: Int[Tensor, "B 2"],
        h_e: Float[Tensor, "B H"],
    ) -> Float[Tensor, " B"]:
        counts, ra = self._structure(crow, col, edges)
        parts = [self.label_dropout(F.relu(self.bn_labels(self.label_lin_layer(counts))))]
        if self.node_features != "none":
            assert rows is not None and self.lin_out is not None and self.bn_feats is not None
            pair = rows[edges]
            match self.node_features:
                case "linear":
                    assert self.lin_feat is not None
                    z = self.lin_feat(pair)
                case "sign":
                    z = self._sign(pair)
                case unreachable:
                    assert_never(unreachable)
            z = self.lin_out(z[:, 0, :] * z[:, 1, :])
            parts.append(self.feature_dropout(F.relu(self.bn_feats(z))))
        if ra is not None:
            assert self.bn_ra is not None
            parts.append(self.bn_ra(ra.unsqueeze(-1)))
        match self.query_edge:
            case "unread":
                pass
            case "concatenated":
                parts.append(h_e)
            case unreachable:
                assert_never(unreachable)
        dtype = parts[0].dtype
        return self.lin(torch.cat([part.to(dtype) for part in parts], dim=1)).squeeze(-1)
