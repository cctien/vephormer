"""The pair scorer with no trunk: the query's tokens as the input layer forms
them, joined by `schema.PairTerm` and scored by an MLP.

It stands where the trunk and its linear head stand in the ball model, so an arm
under it differs from Vephormer by the attention among the query's tokens alone.
"""

from typing import Literal, assert_never, final

import torch
from jaxtyping import Float
from torch import Tensor, nn

from vephormer.schema import PairTerm
from vephormer.transformer import Activation, NormKind, make_norm


def _activation(kind: Activation) -> nn.Module:
    match kind:
        case "gelu":
            return nn.GELU()
        case "relu":
            return nn.ReLU()
        case "silu":
            return nn.SiLU()
        case unreachable:
            assert_never(unreachable)


def _pair_term(
    term: PairTerm,
    h_u: Float[Tensor, "B H"],
    h_v: Float[Tensor, "B H"],
    h_e: Float[Tensor, "B H"],
) -> Float[Tensor, "B H"]:
    match term:
        case PairTerm.QUERY_EDGE:
            return h_e
        case PairTerm.ENDPOINT_SUM:
            return h_u + h_v
        case PairTerm.ENDPOINT_PRODUCT:
            return h_u * h_v
        case unreachable:
            assert_never(unreachable)


@final
class PairMLPHead(nn.Module):
    """The named terms of the query's tokens, concatenated, normed, and scored
    by ``hidden_layers`` linear maps of width ``width``, each followed by the
    activation and dropout, and a linear map to one logit.

    Every term is symmetric under the endpoint swap, so ``forward(u, v, e)``
    and ``forward(v, u, e)`` are bit-identical.

    Shape: ``(B, H), (B, H), (B, H) -> (B,)``.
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
        norm: NormKind,
    ):
        super().__init__()
        if not terms or len(set(terms)) != len(terms):
            raise ValueError(f"PairMLPHead needs distinct terms, got {terms!r}.")
        if hidden_layers < 1:
            raise ValueError(f"PairMLPHead needs a hidden layer, got {hidden_layers}.")
        self.terms = terms
        input_dim = hidden_dim * len(terms)
        self.norm = make_norm(norm, input_dim)
        layers: list[nn.Module] = []
        for depth in range(hidden_layers):
            layers += [
                nn.Linear(input_dim if depth == 0 else width, width),
                _activation(activation),
                nn.Dropout(dropout),
            ]
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        h_u: Float[Tensor, "B H"],
        h_v: Float[Tensor, "B H"],
        h_e: Float[Tensor, "B H"],
    ) -> Float[Tensor, " B"]:
        read = torch.cat([_pair_term(term, h_u, h_v, h_e) for term in self.terms], dim=-1)
        return self.mlp(self.norm(read)).squeeze(-1)


@final
class InnerProductPairHead(nn.Module):
    r"""$s = \langle z_u, z_v \rangle$, with $w^\top h_e + b$ added where
    ``query_edge`` is ``linear``, in float32.
    Symmetric under the endpoint swap.

    Shape: ``(B, H), (B, H), (B, H) -> (B,)``.
    """

    def __init__(self, *, hidden_dim: int, query_edge: Literal["unread", "linear"]):
        super().__init__()
        self.edge: nn.Linear | None = None
        match query_edge:
            case "unread":
                pass
            case "linear":
                self.edge = nn.Linear(hidden_dim, 1)
            case unreachable:
                assert_never(unreachable)

    def forward(
        self,
        z_u: Float[Tensor, "B H"],
        z_v: Float[Tensor, "B H"],
        h_e: Float[Tensor, "B H"],
    ) -> Float[Tensor, " B"]:
        score = (z_u.float() * z_v.float()).sum(-1)
        return score if self.edge is None else score + self.edge(h_e).squeeze(-1).float()


@final
class HadamardPairMLPHead(nn.Module):
    r"""The named terms of the query's tokens, concatenated with no norm, then
    ``hidden_layers`` linear maps of width ``hidden_dim``, each followed by
    $h_u \odot h_v$ added back where ``product_residual`` holds, the norm, the
    activation and dropout, and a linear map to one logit:
    $x_{l+1} = \mathrm{drop}(\sigma(\mathrm{norm}_l(W_l x_l + b_l + h_u \odot h_v)))$.
    Over the endpoint product alone this is Refined-GAE's Hadamard MLP decoder.

    Every term is symmetric under the endpoint swap, so ``forward(u, v, e)``
    and ``forward(v, u, e)`` are bit-identical.

    Shape: ``(B, H), (B, H), (B, H) -> (B,)``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        terms: tuple[PairTerm, ...],
        hidden_layers: int,
        hidden_norm: NormKind,
        product_residual: bool,
        activation: Activation,
        dropout: float,
    ):
        super().__init__()
        if not terms or len(set(terms)) != len(terms):
            raise ValueError(f"HadamardPairMLPHead needs distinct terms, got {terms!r}.")
        if hidden_layers < 1:
            raise ValueError(f"HadamardPairMLPHead needs a hidden layer, got {hidden_layers}.")
        self.terms = terms
        self.product_residual = product_residual
        self.linears = nn.ModuleList(
            nn.Linear(hidden_dim * len(terms) if depth == 0 else hidden_dim, hidden_dim)
            for depth in range(hidden_layers)
        )
        self.norms = nn.ModuleList(make_norm(hidden_norm, hidden_dim) for _ in range(hidden_layers))
        self.activation = _activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        h_u: Float[Tensor, "B H"],
        h_v: Float[Tensor, "B H"],
        h_e: Float[Tensor, "B H"],
    ) -> Float[Tensor, " B"]:
        product = h_u * h_v
        x = torch.cat([_pair_term(term, h_u, h_v, h_e) for term in self.terms], dim=-1)
        for linear, norm in zip(self.linears, self.norms, strict=True):
            x = linear(x) + product if self.product_residual else linear(x)
            x = self.dropout(self.activation(norm(x)))
        return self.out(x).squeeze(-1)
