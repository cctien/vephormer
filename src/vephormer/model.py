"""Vephormer: vanilla pre-norm transformer over three structural tokens.

The vanilla-transformer commitment:
"all structural information enters as input features at the three
tokens; the transformer body stays a stock pre-norm MHA stack. PE work
is feature work, not architecture work." This file is the model body;
all PE / spectral / bilinear-form work lives in
`vephormer.link_prediction.tokenize` and
`vephormer.link_prediction.features`.

Architecture (no attention bias, no relative position encoding, no
structural mask — everything is carried by the input features)::

    For each token w in {u, v}:
      x_w = TokenInputProjection_V(phi_w) + type_emb[V_CLASS]
              [+ FeatureProjection_V(vertex_attributes[w_idx])  if wired]
    x_e   = TokenInputProjection_E(phi_e) + type_emb[E_CLASS]

    X = stack([x_u, x_v, x_e])              # (B, T=3, H)

    For l in [1, L]:
      X = PreNormTransformerBlock_l(X)

    X = HeadNorm(X)
    logit = ClassificationHead( X[E_POS] )  # edge-token readout

Swap-symmetry under u ↔ v is automatic: both the V-class structural
projection and the V-class node-feature projection are shared between
u and v, the V/E type embedding doesn't distinguish u from v,
self-attention is permutation-equivariant over input positions, and the
edge-token readout has swap-symmetric inputs.

The dataset-feature pathway is an *opt-in* additive contribution that
short-circuits when no features are wired in — featureless graphs
(ogbl-ddi, MPLP) run the structural-only model unchanged.
"""

from typing import Literal, final

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from vephormer.attributes import (
    AttributeProjection,
    EdgeLift,
    ProjectionKind,
    lazy_plus_correction,
)
from vephormer.schema import EdgeLiftTerm
from vephormer.transformer import (
    AttentionImpl,
    PreNormTransformerBlock,
    make_norm,
)

# Token positions in the (B, T, H) sequence. ``u`` and ``v`` are V-class
# (interchangeable under the V-projection's weight sharing); ``e`` is the
# E-class token and the readout token.
U_POS: int = 0
V_POS: int = 1
E_POS: int = 2

# Token-type embedding indices. The V-class index is shared between u
# and v (this is what makes the u/v swap invariant after the input
# projection).
V_CLASS: int = 0
E_CLASS: int = 1
NUM_TOKEN_CLASSES: int = 2


@final
class TokenInputProjection(nn.Module):
    """Per-class input projection bundling standardization + linear.

    A token class's raw features ``phi_w`` (a ``(B, d_class)`` tensor)
    first get per-group standardized — selective signed-log1p on dims
    flagged in ``log1p_mask``, then z-score with the precomputed
    ``mean`` and ``std`` — and then linearly projected to the model's
    residual stream width ``hidden_dim``.

    The standardization buffers live here (not as bare attributes on
    the parent model) so the V-class and E-class projections are
    self-contained, and so the V-projection (shared between u and v)
    naturally also shares its standardization.

    Defaults: zero mean, unit std, no log1p → an identity transform,
    so the projection is just ``Linear(input_dim, hidden_dim)`` when
    standardization is off.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        mean: Tensor | None = None,
        std: Tensor | None = None,
        log1p_mask: Tensor | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        if mean is None:
            mean = torch.zeros(input_dim, dtype=torch.float32)
        if std is None:
            std = torch.ones(input_dim, dtype=torch.float32)
        if log1p_mask is None:
            log1p_mask = torch.zeros(input_dim, dtype=torch.float32)
        for name, buf in [("mean", mean), ("std", std), ("log1p_mask", log1p_mask)]:
            if buf.shape != (input_dim,):
                raise ValueError(
                    f"{name} shape mismatch: expected ({input_dim},), got {tuple(buf.shape)}"
                )
        self.register_buffer("mean", mean.clone().to(torch.float32))
        self.register_buffer("std", std.clone().to(torch.float32))
        self.register_buffer("log1p_mask", log1p_mask.clone().to(torch.float32))
        self._refresh_standardize_active()

        self.linear = nn.Linear(input_dim, hidden_dim)

    def _refresh_standardize_active(self) -> None:
        """Recompute the standardization short-circuit from the buffers.

        Identity stats (zero mean, unit std, no log1p) skip the whole
        transform in ``forward``; the ``(std + 1e-6)`` division would
        otherwise perturb even the identity case.
        """
        self._standardize_active = bool(
            torch.any(self.mean != 0.0).item()
            or torch.any(self.std != 1.0).item()
            or torch.any(self.log1p_mask != 0.0).item()
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        # The short-circuit flag is derived state: a model constructed
        # with identity stats and then loaded from a checkpoint carrying
        # real stats must re-derive it, or standardization is silently
        # skipped on the loaded buffers.
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._refresh_standardize_active()

    def standardize(self, phi: Float[Tensor, "*batch D"]) -> Float[Tensor, "*batch D"]:
        """The raw features as the linear map reads them."""
        if not self._standardize_active:
            return phi
        phi_log = torch.sign(phi) * torch.log1p(phi.abs())
        phi = torch.where(self.log1p_mask.bool(), phi_log, phi)
        return (phi - self.mean) / (self.std + 1e-6)

    def forward(self, phi: Float[Tensor, "*batch D"]) -> Float[Tensor, "*batch H"]:
        return self.linear(self.standardize(phi))


def reset_vertex_identity(table: nn.Embedding) -> None:
    """Draw a vertex-identity table at a scale the residual stream absorbs:
    ``N(0, 1/hidden)`` per entry, so a row's norm is about one, the size of a
    projected token, where ``nn.Embedding``'s own ``N(0, 1)`` would drown the
    structural projection at the first step."""
    nn.init.normal_(table.weight, std=table.embedding_dim**-0.5)


@final
class VephormerTransformer(nn.Module):
    """Vanilla pre-norm transformer over three structurally-featured tokens.

    Per-token input dimensions are passed at construction time (V-class
    and E-class may differ). Token order is fixed as
    ``(u=U_POS, v=V_POS, e=E_POS)``. The readout is from the edge-token
    at position ``E_POS``.
    """

    def __init__(
        self,
        v_dim: int,
        e_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_blocks: int = 3,
        dropout: float = 0.3,
        activation: Literal["gelu", "relu", "silu"] = "gelu",
        block_norm: Literal["layer_norm", "rms_norm", "none"] = "rms_norm",
        ffn_type: Literal["plain", "gated"] = "gated",
        ffn_dim_mult: float = 4.0,
        use_residual: bool = True,
        head_norm: Literal["layer_norm", "rms_norm", "none"] = "rms_norm",
        attention_impl: AttentionImpl = "mha",
        v_mean: Tensor | None = None,
        v_std: Tensor | None = None,
        v_log1p_mask: Tensor | None = None,
        e_mean: Tensor | None = None,
        e_std: Tensor | None = None,
        e_log1p_mask: Tensor | None = None,
        vertex_attributes: Tensor | None = None,
        attribute_projection: ProjectionKind = "linear",
        attribute_pre_norm: Literal["layer_norm", "rms_norm", "none"] = "layer_norm",
        attribute_degrees: Tensor | None = None,
        attribute_depth_width: int = 0,
        edge_lift_terms: tuple[EdgeLiftTerm, ...] | None = None,
        vertex_identity_count: int | None = None,
    ):
        super().__init__()
        self.v_dim = v_dim
        self.e_dim = e_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads

        # Per-class input projection, one V-class instance for both u and
        # v (module docstring); standardization is bundled into each.
        self.v_input = TokenInputProjection(
            input_dim=v_dim,
            hidden_dim=hidden_dim,
            mean=v_mean,
            std=v_std,
            log1p_mask=v_log1p_mask,
        )
        self.e_input = TokenInputProjection(
            input_dim=e_dim,
            hidden_dim=hidden_dim,
            mean=e_mean,
            std=e_std,
            log1p_mask=e_log1p_mask,
        )

        # Dataset-feature pathway. Parallel additive contribution to the
        # residual stream, projected to the same hidden_dim.
        # ``vertex_attributes`` is registered non-persistent: it's static
        # dataset content, not learned state, so checkpoints don't carry it.
        # Degrees ride beside the buffer, and only under a corrected
        # propagation: their presence is what says the rows are smoothed and
        # need re-reading on the additive canonical.
        self.attribute_depth_width = attribute_depth_width
        if attribute_degrees is None:
            self.attribute_degrees = None
        else:
            if attribute_depth_width < 1:
                raise ValueError(
                    "attribute_degrees given without attribute_depth_width; the correction "
                    "cannot split the buffer into depths without the per-depth width."
                )
            self.register_buffer("attribute_degrees", attribute_degrees, persistent=False)

        # The edge tokens' attribute input, formed from the endpoints' embeddings.
        self.e_attribute_lift: EdgeLift | None = None
        if edge_lift_terms is not None:
            if vertex_attributes is None:
                raise ValueError(
                    "edge_lift_terms given without vertex_attributes; the lift reads the "
                    "endpoints' attribute embeddings, so there is nothing to lift."
                )
            self.e_attribute_lift = EdgeLift(hidden_dim, edge_lift_terms)

        self.v_attribute_input: AttributeProjection | None = None
        if vertex_attributes is not None:
            self.register_buffer("vertex_attributes", vertex_attributes, persistent=False)
            self.v_attribute_input = AttributeProjection(
                input_dim=vertex_attributes.size(1),
                hidden_dim=hidden_dim,
                kind=attribute_projection,
                pre_norm=attribute_pre_norm,
                ffn_type=ffn_type,
                mlp_activation=activation,
            )
        else:
            self.vertex_attributes = None  # type: ignore[assignment]

        # A learned identity per vertex, at the hidden width so it adds to
        # the residual stream directly; ``None`` where vertices have none.
        self.vertex_identity = (
            None
            if vertex_identity_count is None
            else nn.Embedding(vertex_identity_count, hidden_dim)
        )
        if self.vertex_identity is not None:
            reset_vertex_identity(self.vertex_identity)

        # No edge-feature pathway: no HeaRT dataset supplies query-edge
        # attributes, and the routing convention (how a candidate non-edge
        # gets an attribute vector) is undefined. Add it when a dataset
        # needs it.

        # Token-type embedding: one learnable vector per class (V, E).
        # u and v share the V-class embedding; e_uv gets the E-class.
        self.type_emb = nn.Parameter(torch.zeros(NUM_TOKEN_CLASSES, hidden_dim))

        ffn_dim = max(1, round(hidden_dim * ffn_dim_mult))
        self.blocks = nn.ModuleList(
            PreNormTransformerBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                norm=block_norm,
                ffn_type=ffn_type,
                activation=activation,
                dropout=dropout,
                use_residual=use_residual,
                attention_impl=attention_impl,
                attention_dropout=0.0,
            )
            for _ in range(num_blocks)
        )

        self.head_norm = make_norm(head_norm, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def reset_parameters(self) -> None:
        """Re-initialize every parameter to its construction-time distribution.

        Called once per seed by the training driver, so this must land on
        the *same* distribution ``__init__`` produces — otherwise the model
        that trains is not the model the constructor builds.

        Two passes, and the order matters. ``nn.MultiheadAttention`` owns an
        ``out_proj`` that is an ``nn.Linear`` subclass, and ``modules()``
        yields the parent before the child. A single fused pass therefore
        ran ``MHA._reset_parameters()`` (which zeroes ``out_proj.bias``)
        and *then* ``out_proj.reset_parameters()`` (which re-randomizes it
        uniformly), leaving a bias that fresh construction never produces.
        Resetting the plain modules first and the MHA blocks second gives
        MHA's initializer the last word on the tensors it owns, matching
        ``nn.MultiheadAttention.__init__``.
        """
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm, nn.RMSNorm)):
                m.reset_parameters()
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                m._reset_parameters()
        with torch.no_grad():
            self.type_emb.zero_()
        if self.vertex_identity is not None:
            reset_vertex_identity(self.vertex_identity)

    def forward(
        self,
        phi_u: Float[Tensor, "B Dv"],
        phi_v: Float[Tensor, "B Dv"],
        phi_e: Float[Tensor, "B De"],
        edges: Int[Tensor, "B 2"] | None = None,
        is_edge: Bool[Tensor, " B"] | None = None,
    ) -> Float[Tensor, " B"]:
        x_u = self.v_input(phi_u)
        x_v = self.v_input(phi_v)
        x_e = self.e_input(phi_e)

        # Dataset-feature pathway, gathered per-batch from the static buffer.
        if self.v_attribute_input is not None:
            assert edges is not None, "edges required when vertex_attributes are wired in"
            u_idx = edges[:, 0]
            v_idx = edges[:, 1]
            raw_u = self.vertex_attributes[u_idx]
            raw_v = self.vertex_attributes[v_idx]
            if self.attribute_degrees is not None:
                # The smoothed rows are read on the additive canonical, so a
                # training positive's row is the one a held-out edge would
                # have. Both endpoints are corrected, and the shared V
                # projection sees them in the same coordinates.
                assert is_edge is not None, "is_edge required under a corrected propagation"
                depth = raw_u.size(1) // self.attribute_depth_width
                stack_u = raw_u.view(-1, depth, self.attribute_depth_width)
                stack_v = raw_v.view(-1, depth, self.attribute_depth_width)
                deg_u = self.attribute_degrees[u_idx]
                deg_v = self.attribute_degrees[v_idx]
                raw_u = lazy_plus_correction(stack_u, stack_v, deg_u, deg_v, is_edge).reshape(
                    raw_u.shape
                )
                raw_v = lazy_plus_correction(stack_v, stack_u, deg_v, deg_u, is_edge).reshape(
                    raw_v.shape
                )
            a_u = self.v_attribute_input(raw_u)
            a_v = self.v_attribute_input(raw_v)
            x_u = x_u + a_u
            x_v = x_v + a_v
            if self.e_attribute_lift is not None:
                x_e = x_e + self.e_attribute_lift(a_u, a_v)
        if self.vertex_identity is not None:
            assert edges is not None, "edges required when vertices carry identities"
            x_u = x_u + self.vertex_identity(edges[:, 0])
            x_v = x_v + self.vertex_identity(edges[:, 1])

        x_u = x_u + self.type_emb[V_CLASS]
        x_v = x_v + self.type_emb[V_CLASS]
        x_e = x_e + self.type_emb[E_CLASS]

        # (B, T=3, H) with positions (U_POS, V_POS, E_POS) = (0, 1, 2).
        X = torch.stack([x_u, x_v, x_e], dim=1)

        for block in self.blocks:
            X = block(X)

        # head_norm normalizes per token over the feature dim, and only
        # the E-token is read out — norming just that slice is identical
        # output at a third of the (tiny) norm work.
        return self.head(self.head_norm(X[:, E_POS, :])).squeeze(-1)
