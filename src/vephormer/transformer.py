"""Generic transformer building blocks used by Vephormer (and reusable
for future structural-token transformer variants).

This module is deliberately model-agnostic: no Vephormer-specific assumptions
about token classes, feature schemas, or readout. The blocks here are
plain pre-norm transformer infrastructure — what is needed to assemble
any small structural-token transformer over an arbitrary number of
input tokens.

This is the stock pre-norm MHA stack that `vephormer.model` commits to
(see its docstring). Positional-encoding and spectral-feature work happens
upstream in `vephormer.link_prediction.tokenize`; nothing here knows
about the graph.

What's here:
    - ``make_norm(kind, dim)``: layer-norm / rms-norm / identity factory.
    - ``FeedForward``: configurable-activation expand-then-contract FFN
      (``Linear -> activation -> Linear``).
    - ``SwiGLUFeedForward``: LLaMA-style gated FFN.
    - ``MHASelfAttention`` / ``SeparateQKVSelfAttention`` and the
      ``make_self_attention(impl, dim, num_heads)`` factory: the two
      self-attention implementations.
    - ``PreNormTransformerBlock``: one pre-norm transformer layer
      (MHA sublayer + FFN sublayer, each with optional residual).
      Dropout is applied once per sublayer, on the sublayer output before
      the residual add, with no internal FFN dropout; attention-weight
      dropout is its own rate.
    - ``AttentionPooling``: single-seed pooling by multihead attention.
    - ``SetAttentionPooling``: multiple learned queries with residual refinement.

Both attention implementations and the block take an optional boolean
``attn_mask`` of shape ``(B, T, T)`` in the SDPA sense — True marks a
pair that *may* attend — restricting attention beyond key padding (a
masked block over graph connectivity, in the graph pipeline). The mask's
builder must leave no query row all-False, or SDPA yields ``nan`` for
that row rather than raising; giving every token its diagonal is the
standing fix.
"""

from dataclasses import dataclass
from typing import Final, Literal, assert_never, final

import torch
import torch.nn.functional as F
from vephormer_layers.attention import MHASelfAttention
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import softmax as segment_softmax

from vephormer.schema import MaskName

# Which SDPA backends the ``separate_qkv`` path admits, by device kind. One
# list cannot serve both vendors, and the cost of pretending otherwise is a
# factor rather than a fraction: a backend absent on one device is merely
# skipped, but a backend that exists and is slow is selected.
#
# On CUDA, flash is blocked deliberately. At large training batch sizes (e.g.
# 65536 on ogbl-ppa) ``_scaled_dot_product_flash_attention`` returns
# ``cudaErrorInvalidValue`` on Blackwell regardless of seq_len; ``EFFICIENT``
# (xformers-style memory-efficient) handles the same shape fine.
#
# On XPU the ordering inverts. Measured on an Intel Max 1550 tile at
# (64, 8, 512, 64) in bf16: ``FLASH`` 2297 calls/s, ``OVERRIDEABLE`` 2067,
# ``EFFICIENT`` 177, ``MATH`` 172 -- so the CUDA list would pick the slowest
# backend the device has, thirteen times below what sits beside it, and
# nothing would raise. The batch-size hazard that blocks flash on CUDA is a
# CUDA grid limit and has no counterpart here.
_SDPA_BACKENDS_BY_DEVICE: Final = {
    "cuda": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
    "xpu": [SDPBackend.FLASH_ATTENTION, SDPBackend.OVERRIDEABLE, SDPBackend.MATH],
}
_SDPA_BACKENDS_ANY_DEVICE: Final = [SDPBackend.MATH]
"""What a device nobody has measured gets: the one backend every device
implements. Slow rather than wrong, and a device worth running gets a row
above once someone has timed it."""


def sdpa_backends(device_type: str) -> list[SDPBackend]:
    """The admitted backends for a device kind, widest first."""
    if device_type in _SDPA_BACKENDS_BY_DEVICE:
        return _SDPA_BACKENDS_BY_DEVICE[device_type]
    return _SDPA_BACKENDS_ANY_DEVICE


NormKind = Literal["layer_norm", "rms_norm", "none"]
FFNType = Literal["plain", "gated"]
Activation = Literal["gelu", "relu", "silu"]
AttentionImpl = Literal["mha", "separate_qkv"]


def make_norm(kind: NormKind, dim: int) -> nn.Module:
    """Return a normalization module for the given kind."""
    match kind:
        case "layer_norm":
            return nn.LayerNorm(dim)
        case "rms_norm":
            return nn.RMSNorm(dim)
        case "none":
            return nn.Identity()
        case unreachable:
            assert_never(unreachable)


@final
class FeedForward(nn.Module):
    """Expand-then-contract FFN: ``Linear -> activation -> Linear``.

    Modern pre-norm convention: no internal dropout — the enclosing
    block applies one dropout on the sublayer output before the residual
    add. Default activation is GELU; ``relu`` and ``silu`` are also
    supported.

    ``dim_out`` defaults to ``dim_in``: the symmetric case used by
    transformer block FFNs. Passing a different ``dim_out`` produces a
    rectangular adapter (``dim_in → ffn_dim → dim_out``) suitable for
    input-side projections.
    """

    def __init__(
        self,
        dim_in: int,
        ffn_dim: int,
        activation: Activation,
        dim_out: int | None = None,
    ):
        super().__init__()
        if dim_out is None:
            dim_out = dim_in
        self.fc1 = nn.Linear(dim_in, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim_out)
        match activation:
            case "gelu":
                self.act = F.gelu
            case "relu":
                self.act = F.relu
            case "silu":
                self.act = F.silu
            case unreachable:
                assert_never(unreachable)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


@final
class SwiGLUFeedForward(nn.Module):
    """LLaMA-style gated FFN: ``(gate, up) -> SiLU(gate) * up -> down``.

    No internal dropout — see `FeedForward` for the convention.
    ``dim_out`` defaults to ``dim_in`` (symmetric block FFN); a different
    ``dim_out`` gives a rectangular gated adapter.
    """

    def __init__(self, dim_in: int, ffn_dim: int, dim_out: int | None = None):
        super().__init__()
        if dim_out is None:
            dim_out = dim_in
        self.w_gate = nn.Linear(dim_in, ffn_dim, bias=False)
        self.w_up = nn.Linear(dim_in, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


@final
@dataclass(frozen=True, slots=True)
class RelativeWalkInputs:
    """What one block's relative walk readings contract against.

    ``by_row`` and ``by_col`` are the stack ``(M^k)_ij``, ``i`` the attending
    token, laid out for the two batched products, ``[b, i, k, j]`` and
    ``[b, j, k, i]``, built once per forward and shared by every block naming
    the stack. A ``None`` table is a side the block does not read.
    """

    by_row: Float[Tensor, "B T K_plus_1 T"]
    by_col: Float[Tensor, "B T K_plus_1 T"]
    query_table: Float[Tensor, "Hd K_plus_1 D"] | None
    key_table: Float[Tensor, "Hd K_plus_1 D"] | None
    scale: float = 1.0
    key_from_sender: bool = False
    r"""Whether the key term reads the attended token's walks, $\zeta_{ji}$."""


def relative_walk_views(
    stack: Float[Tensor, "B K_plus_1 T T"],
) -> tuple[Float[Tensor, "B T K_plus_1 T"], Float[Tensor, "B T K_plus_1 T"]]:
    """The stack laid out by attending token and by attended token, each
    contiguous so the batched products below are plain ``matmul``s."""
    return stack.permute(0, 2, 1, 3).contiguous(), stack.permute(0, 3, 1, 2).contiguous()


def relative_walk_logits(
    q: Float[Tensor, "B Hd T D"],
    k: Float[Tensor, "B Hd T D"],
    by_row: Float[Tensor, "B T K_plus_1 T"],
    by_col: Float[Tensor, "B T K_plus_1 T"],
    query_table: Float[Tensor, "Hd K_plus_1 D"] | None,
    key_table: Float[Tensor, "Hd K_plus_1 D"] | None,
    *,
    scale: float = 1.0,
    key_from_sender: bool = False,
) -> Float[Tensor, "B Hd T T"] | None:
    r"""$(A_h q_i)\cdot\zeta_{ij} + (B_h k_j)\cdot\zeta_{ij}$ for the tables given, ``None`` for neither.

    Each term is one batched product of per-token coefficients against the
    stack, ``(B T, H, K+1) @ (B T, K+1, T)``, so no pair-by-channel tensor
    is formed. The terms are added to the logit unscaled, as a bias is.
    """
    terms: Tensor | None = None
    if query_table is not None:
        coefficients = torch.einsum("bhid,hkd->bihk", q, query_table.to(q.dtype))
        terms = (coefficients @ by_row.to(q.dtype)).transpose(1, 2)
    if key_table is not None:
        coefficients = torch.einsum("bhjd,hkd->bjhk", k, key_table.to(k.dtype))
        # From the sender, the key term reads the attended token's row, so it
        # contracts against the row view with the attended token as the batch.
        view = by_row if key_from_sender else by_col
        term = (coefficients @ view.to(k.dtype)).permute(0, 2, 3, 1)
        terms = term if terms is None else terms + term
    return terms if terms is None or scale == 1.0 else terms * scale


def relative_walk_polynomial(
    stack: Float[Tensor, "B K_plus_1 T T"],
    coefficients: Float[Tensor, " Hd K_plus_1"] | None,
    form: Float[Tensor, "Hd K_plus_1 K_plus_1"] | None,
    *,
    dtype: torch.dtype,
) -> Float[Tensor, "B Hd T T"] | None:
    r"""$c_h\cdot\zeta_{ij}+\zeta_{ij}^\top D_h\zeta_{ij}$, the pair's walk vector read without content.

    Both read $\zeta_{ij}$ from the attending token, whatever orientation the
    key term takes. The linear part is the kernel a ``subgraph_walk`` factors
    block adds and is contained in a query or key reading through that
    projection's bias; the quadratic part is not, its basis being the
    entrywise products $M^a\odot M^b$, which the powers themselves do not
    span -- $M^0$ being the identity, no product returns a power.

    Only the symmetric part of the form acts, and its gradient
    $\sum_{ij}\partial L/\partial y_{ij}\,\zeta_{ij}\zeta_{ij}^\top$ is
    symmetric, so a form started at zero stays symmetric up to the backward's
    rounding and is held full rather than factored; what rounding leaves is
    an antisymmetric part the logit does not read. The linear part folds into
    the quadratic's intermediate, so naming both costs one broadcast add.

    ``dtype`` is the attention's working dtype, as the readings take the
    query's.
    """
    if form is None:
        if coefficients is None:
            return None
        term = torch.einsum("hk,bkm->bhm", coefficients.to(dtype), stack.flatten(2).to(dtype))
        return term.unflatten(-1, stack.shape[-2:])
    flat = stack.flatten(2).to(dtype)
    # (1, Hd, K+1, K+1) against (B, 1, K+1, T*T): the form read against the
    # stack once per head, the pair axis flat so the read is a plain matmul.
    read = form.to(dtype)[None] @ flat[:, None]
    read = read if coefficients is None else read + coefficients.to(dtype)[None, :, :, None]
    return torch.einsum("bhkm,bkm->bhm", read, flat).unflatten(-1, stack.shape[-2:])


@final
class SeparateQKVSelfAttention(nn.Module):
    """Self-attention with separate Q, K, V projections.

    Alternative to `MHASelfAttention` for large-batch configs
    (``attention_impl='separate_qkv'``). Dodges a torch.compile + inductor
    bug: MHA's internal in-proj packs QKV via ``reinterpret_tensor`` with a
    stride that the SDPA backward op's fake (meta) kernel mis-checks under
    inductor's lowering on the short seq_len=3 case, producing
    ``AssertionError: expected size ..., stride ...==... at dim=2`` on the
    backward — and, at ``batch_size > 65535``, flash-SDPA itself returns
    ``cudaErrorInvalidValue``. Separate Q/K/V projections produce a vanilla
    stride layout, and the call is pinned to the efficient / math SDPA
    backends (no flash), so both issues are avoided. Mathematically
    identical to MHA; slightly slower at small batch (no flash / no fused
    in-proj).
    """

    def __init__(self, dim: int, num_heads: int, *, attention_dropout: float):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attention_dropout = attention_dropout
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: Float[Tensor, "B T H"],
        key_padding_mask: Bool[Tensor, "B T"] | None = None,
        attn_mask: Bool[Tensor, "B T T"] | None = None,
    ) -> Float[Tensor, "B T H"]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # SDPA's boolean mask marks the positions that *do* attend — the
        # inverse of the key-padding convention, the same sense as
        # ``attn_mask`` — broadcast over heads (and, for key padding, over
        # query positions).
        allowed = None if attn_mask is None else attn_mask[:, None, :, :]
        if key_padding_mask is not None:
            keys_allowed = ~key_padding_mask[:, None, None, :]
            allowed = keys_allowed if allowed is None else allowed & keys_allowed
        dropout_p = self.attention_dropout if self.training else 0.0
        with sdpa_kernel(sdpa_backends(q.device.type)):
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, dropout_p=dropout_p, scale=self.head_dim**-0.5
            )
        return self.out_proj(attn.transpose(1, 2).contiguous().view(B, T, self.dim))


def make_self_attention(
    impl: AttentionImpl,
    dim: int,
    num_heads: int,
    *,
    attention_dropout: float,
) -> nn.Module:
    """Return the self-attention module for the given implementation.

    ``mha`` (default) is stock ``nn.MultiheadAttention``; ``separate_qkv``
    is the large-batch-safe variant. Both expose ``forward(x) -> x``, and
    both drop attention weights at ``attention_dropout`` in training.
    """
    match impl:
        case "mha":
            return MHASelfAttention(dim, num_heads, attention_dropout=attention_dropout)
        case "separate_qkv":
            return SeparateQKVSelfAttention(dim, num_heads, attention_dropout=attention_dropout)
        case unreachable:
            assert_never(unreachable)


@final
class PreNormTransformerBlock(nn.Module):
    """One pre-norm transformer layer.

    Each sublayer follows the standard modern pre-norm pattern
    (LLaMA / Mistral / ViT)::

        x = x + dropout( sublayer( norm(x) ) )

    ``dropout`` is applied once per sublayer, on the sublayer output before
    the residual add, and the FFN classes carry no internal dropout, which
    would compound with it into an effective rate ``~2p``.
    ``attention_dropout`` is a separate rate on the attention weights inside
    the attention module.

    Order: MHA sublayer → FFN sublayer. ``use_residual=False`` removes
    both residual connections; ``norm='none'`` disables both pre-norms.

    ``key_padding_mask`` follows the ``nn.MultiheadAttention`` convention:
    ``True`` marks a padded token, excluded as an attention *key* in both
    implementations. Padded *query* rows still produce values — every real
    token is a valid key, so no row is fully masked — and dropping them at
    readout is the caller's job.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        norm: NormKind,
        ffn_type: FFNType,
        activation: Activation,
        dropout: float,
        use_residual: bool,
        attention_impl: AttentionImpl = "mha",
        *,
        attention_dropout: float,
    ):
        super().__init__()
        self.attn_norm = make_norm(norm, dim)
        self.attn = make_self_attention(
            attention_impl, dim, num_heads, attention_dropout=attention_dropout
        )
        self.ffn_norm = make_norm(norm, dim)
        self.ffn: nn.Module
        match ffn_type:
            case "gated":
                self.ffn = SwiGLUFeedForward(dim, ffn_dim)
            case "plain":
                self.ffn = FeedForward(dim, ffn_dim, activation)
            case unreachable:
                assert_never(unreachable)
        self.dropout = dropout
        self.use_residual = use_residual

    def forward(
        self,
        x: Float[Tensor, "B T H"],
        key_padding_mask: Bool[Tensor, "B T"] | None = None,
        attn_mask: Bool[Tensor, "B T T"] | None = None,
    ) -> Float[Tensor, "B T H"]:
        h = self.attn(self.attn_norm(x), key_padding_mask, attn_mask)
        h = F.dropout(h, p=self.dropout, training=self.training)
        x = x + h if self.use_residual else h
        h = self.ffn(self.ffn_norm(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        x = x + h if self.use_residual else h
        return x


def segment_positions(
    cu_seqlens: Int[Tensor, " B_plus_1"],
) -> tuple[Int[Tensor, " N"], Int[Tensor, " N"]]:
    """Each flat token's segment and its position within it, from the
    segment offsets: the coordinates of the padded ``(B, S)`` layout."""
    offsets = cu_seqlens.to(torch.long)
    lengths = offsets[1:] - offsets[:-1]
    segment = torch.repeat_interleave(torch.arange(lengths.numel(), device=offsets.device), lengths)
    position = torch.arange(int(offsets[-1]), device=offsets.device) - offsets[segment]
    return segment, position


@final
@dataclass(frozen=True)
class PairBias:
    """An additive per-head logit term over an explicit list of within-segment
    pairs, ``dst`` attending to ``src`` (`probe_factors`). A layer given one
    attends over the pair list with a scatter softmax rather than the flash
    kernel, since the term has no factor of fixed width to ride in."""

    src: Int[Tensor, " P"]
    dst: Int[Tensor, " P"]
    bias: Float[Tensor, "P Hd"]


@final
class VarlenSelfAttention(nn.Module):
    """Self-attention over a flat token list with segment offsets, on the
    variable-length flash kernel.

    The batch is one ``(N, H)`` list and ``cu_seqlens`` cuts it into
    segments; each token attends within its own segment and no mask is
    built. Measured on an RTX 4090 at 2048 queries this is 3-7x the padded
    masked path. The kernel takes bf16 or fp16
    only, so fp32 inputs are cast around the call; every shipped recipe
    runs under bf16 autocast, where the projections already emit bf16.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: Float[Tensor, "N H"],
        cu_seqlens: Int[Tensor, " B_plus_1"],
        max_len: int,
        pairs: PairBias | None = None,
        factors: tuple[Float[Tensor, "N Hd R"], Float[Tensor, "N Hd R"]] | None = None,
        dense_bias: Float[Tensor, "B Hd S S"] | None = None,
        relative: tuple[RelativeWalkInputs, ...] = (),
    ) -> Float[Tensor, "N H"]:
        """``factors`` is a (query-side, key-side) pair of per-head, per-token
        vectors whose inner product is added to the logit unscaled, riding
        ``R`` extra head dimensions as `SeparateQKVSelfAttention` carries
        them; ``pairs`` is the same term spelled over an explicit pair list;
        ``dense_bias`` is a term spelled as a matrix per segment, added
        unscaled under the padded kernel, the one path a kernel of the
        segment's own order can take. Those three are alternatives.

        ``relative`` is the projected-content reading, which is not: a query
        or key table contracts against the block's own ``q`` or ``k``, so it
        exists only inside this call, and it is a matrix of the segment's
        order like ``dense_bias``. It therefore takes the padded path and
        adds to whatever ``dense_bias`` carries, which is how one block reads
        a static term beside a content-dependent one.
        """
        given = [
            name for name, term in (("pairs", pairs), ("factors", factors)) if term is not None
        ]
        if len(given) > 1 or (given and (dense_bias is not None or relative)):
            spelled = given + (["dense_bias"] if dense_bias is not None else [])
            spelled += ["relative"] if relative else []
            raise ValueError(f"{spelled} are spellings of one term; pass one.")
        n = x.size(0)
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(n, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(n, self.num_heads, self.head_dim)
        if dense_bias is not None or relative:
            return self.out_proj(
                self._padded(q, k, v, cu_seqlens, max_len, dense_bias, relative).reshape(
                    n, self.dim
                )
            )
        if factors is not None:
            query_factors, key_factors = factors
            if self.head_dim + query_factors.size(-1) > 256:
                raise ValueError(
                    f"factors of width {query_factors.size(-1)} beside head_dim={self.head_dim} "
                    "exceed the flash kernel's head dimension of 256."
                )
            q = torch.cat([q, query_factors.to(q.dtype) * self.head_dim**0.5], dim=-1)
            k = torch.cat([k, key_factors.to(k.dtype)], dim=-1)
            # The kernel takes one head size for q, k and v, so v is padded
            # with zeros and the output sliced back to the head's width.
            v = torch.cat([v, torch.zeros_like(query_factors, dtype=v.dtype)], dim=-1)
        if pairs is not None:
            # The pair list is every within-segment pair, so this is the
            # segment attention with the term added, in whatever dtype the
            # projections emit. Recomputed in backward: the gathered rows are
            # ``P * Hd * head_dim`` per layer, which at a hub-heavy batch is
            # gigabytes a layer, and holding four of them is what runs out.
            def attend(q_: Tensor, k_: Tensor, v_: Tensor, bias: Tensor) -> Tensor:
                logits = (q_[pairs.dst] * k_[pairs.src]).sum(-1).float() * self.head_dim**-0.5
                logits = logits + bias.float()
                alpha = segment_softmax(logits, pairs.dst, num_nodes=n).to(v_.dtype)
                return torch.zeros_like(v_).index_add(
                    0, pairs.dst, alpha.unsqueeze(-1) * v_[pairs.src]
                )

            out = checkpoint(attend, q, k, v, pairs.bias, use_reentrant=False)
            return self.out_proj(out.reshape(n, self.dim))
        kernel_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        out = varlen_attn(
            q.to(kernel_dtype),
            k.to(kernel_dtype),
            v.to(kernel_dtype),
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            scale=self.head_dim**-0.5,
        )
        out = out[..., : self.head_dim]
        return self.out_proj(out.to(q.dtype).reshape(n, self.dim))

    def _padded(
        self,
        q: Float[Tensor, "N Hd d"],
        k: Float[Tensor, "N Hd d"],
        v: Float[Tensor, "N Hd d"],
        cu_seqlens: Int[Tensor, " B_plus_1"],
        max_len: int,
        dense_bias: Float[Tensor, "B Hd S S"] | None,
        relative: tuple[RelativeWalkInputs, ...] = (),
    ) -> Float[Tensor, "N Hd d"]:
        """The segment attention with a per-segment matrix added to the
        logits: the flat tokens scattered into a padded ``(B, S)`` layout,
        the padded keys masked out, and gathered back. The flash kernel takes
        no bias, so this is the path for a term that is a matrix of the
        segment's order rather than a product of token vectors.

        Each reading in ``relative`` contributes its query and key tables
        read against the padded ``q`` and ``k``, summed into the same matrix,
        so a content-dependent term costs the segment's square once however
        many readings name it."""
        segment, position = segment_positions(cu_seqlens)
        n_segments = cu_seqlens.numel() - 1
        if dense_bias is not None and (
            dense_bias.shape[0] != n_segments or dense_bias.shape[-1] != max_len
        ):
            raise ValueError(
                f"a dense bias of shape {tuple(dense_bias.shape)} against {n_segments} segments "
                f"of at most {max_len} tokens."
            )

        def pad(t: Tensor) -> Tensor:
            out = t.new_zeros(n_segments, max_len, self.num_heads, self.head_dim)
            out[segment, position] = t
            return out.transpose(1, 2)

        padded_q, padded_k = pad(q), pad(k)
        bias = None if dense_bias is None else dense_bias.to(q.dtype)
        for reading in relative:
            term = relative_walk_logits(
                padded_q,
                padded_k,
                reading.by_row,
                reading.by_col,
                reading.query_table,
                reading.key_table,
                scale=reading.scale,
                key_from_sender=reading.key_from_sender,
            )
            if term is None:
                continue
            bias = term.to(q.dtype) if bias is None else bias + term.to(q.dtype)
        if bias is None:
            raise ValueError("the padded path needs a dense bias or a reading that yields one.")
        valid = torch.zeros(n_segments, max_len, dtype=torch.bool, device=q.device)
        valid[segment, position] = True
        mask = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        out = F.scaled_dot_product_attention(
            padded_q, padded_k, pad(v), attn_mask=mask, scale=self.head_dim**-0.5
        )
        return out.transpose(1, 2)[segment, position]


@final
class RelationMaskedSelfAttention(nn.Module):
    """Self-attention restricted to a token's neighbours in one relation
    and itself, over the flat token list.

    The masked layer of an ``A I^k A`` trunk, as the graph pipeline's
    relation masks are, spelled for a token set that is one sparse graph per
    batch: a scatter softmax over the relation's edge list rather than a
    dense mask, so it costs the relation's edges rather than the segments'
    squares. Every token keeps a self-loop, so a token with no neighbour
    attends to itself and no row is empty.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: Float[Tensor, "N H"],
        relation_src: Int[Tensor, " L"],
        relation_dst: Int[Tensor, " L"],
    ) -> Float[Tensor, "N H"]:
        n = x.size(0)
        loops = torch.arange(n, device=x.device)
        src = torch.cat([relation_src, loops])
        dst = torch.cat([relation_dst, loops])
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(n, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(n, self.num_heads, self.head_dim)
        logits = (q[dst] * k[src]).sum(-1) * self.head_dim**-0.5
        alpha = segment_softmax(logits.float(), dst, num_nodes=n).to(v.dtype)
        out = torch.zeros_like(v).index_add(0, dst, alpha.unsqueeze(-1) * v[src])
        return self.out_proj(out.reshape(n, self.dim))


@final
class FlatPreNormTransformerBlock(nn.Module):
    """`PreNormTransformerBlock` over a flat token list: the same
    sublayers, the attention either over the whole segment
    (`VarlenSelfAttention`, ``mask: all``) or over a token's neighbours in
    the relation the mask names (`RelationMaskedSelfAttention`), and no
    padding masks, since a segment is its own attention scope."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        norm: NormKind,
        ffn_type: FFNType,
        activation: Activation,
        dropout: float,
        use_residual: bool,
        mask: MaskName = "all",
    ):
        super().__init__()
        self.mask: MaskName = mask
        self.attn_norm = make_norm(norm, dim)
        self.attn: nn.Module
        match mask:
            case "all":
                self.attn = VarlenSelfAttention(dim, num_heads)
            case "base" | "line" | "incidence" | "total":
                self.attn = RelationMaskedSelfAttention(dim, num_heads)
            case unreachable:
                assert_never(unreachable)
        self.ffn_norm = make_norm(norm, dim)
        self.ffn: nn.Module
        match ffn_type:
            case "gated":
                self.ffn = SwiGLUFeedForward(dim, ffn_dim)
            case "plain":
                self.ffn = FeedForward(dim, ffn_dim, activation)
            case unreachable:
                assert_never(unreachable)
        self.dropout = dropout
        self.use_residual = use_residual

    def forward(
        self,
        x: Float[Tensor, "N H"],
        cu_seqlens: Int[Tensor, " B_plus_1"],
        max_len: int,
        relation_src: Int[Tensor, " L"] | None,
        relation_dst: Int[Tensor, " L"] | None,
        pairs: PairBias | None = None,
        factors: tuple[Float[Tensor, "N Hd R"], Float[Tensor, "N Hd R"]] | None = None,
        dense_bias: Float[Tensor, "B Hd S S"] | None = None,
        relative: tuple[RelativeWalkInputs, ...] = (),
    ) -> Float[Tensor, "N H"]:
        """``pairs``, ``factors``, ``dense_bias`` or ``relative`` bias an
        unmasked layer's logits; a masked layer keeps its relation's support,
        given as ``relation_src`` and ``relation_dst``, and reads none of
        them."""
        match self.mask:
            case "all":
                h = self.attn(
                    self.attn_norm(x), cu_seqlens, max_len, pairs, factors, dense_bias, relative
                )
            case "base" | "line" | "incidence" | "total":
                if relation_src is None or relation_dst is None:
                    raise ValueError(f"a block masked on {self.mask!r} was given no relation.")
                h = self.attn(self.attn_norm(x), relation_src, relation_dst)
            case unreachable:
                assert_never(unreachable)
        h = F.dropout(h, p=self.dropout, training=self.training)
        x = x + h if self.use_residual else h
        h = self.ffn(self.ffn_norm(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        x = x + h if self.use_residual else h
        return x
