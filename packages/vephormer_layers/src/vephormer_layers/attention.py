"""Self-attention layers that take tensors and plain arguments."""

from typing import final

from jaxtyping import Bool, Float
from torch import Tensor, nn


@final
class MHASelfAttention(nn.Module):
    """Self-attention through stock ``nn.MultiheadAttention``, its query, key and value packed in one
    in-projection, under PyTorch's default SDPA backend selection.

    Not usable at a batch above 65535 under ``torch.compile`` on some GPUs: the packed in-projection
    lowers to a stride pattern that makes flash-SDPA return ``cudaErrorInvalidValue`` whatever the
    sequence length.
    """

    def __init__(self, dim: int, num_heads: int, *, attention_dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.attn = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=attention_dropout, batch_first=True
        )

    def forward(
        self,
        x: Float[Tensor, "B T H"],
        key_padding_mask: Bool[Tensor, "B T"] | None = None,
        attn_mask: Bool[Tensor, "B T T"] | None = None,
    ) -> Float[Tensor, "B T H"]:
        # ``attn_mask`` uses the SDPA convention (True = may attend);
        # ``nn.MultiheadAttention`` wants the inverse, materialized per head
        # as (B * num_heads, T, T), which grows with the sequence and the heads.
        mha_mask = (
            None if attn_mask is None else (~attn_mask).repeat_interleave(self.num_heads, dim=0)
        )
        h, _ = self.attn(
            x, x, x, need_weights=False, key_padding_mask=key_padding_mask, attn_mask=mha_mask
        )
        return h
