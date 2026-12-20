"""Which segments PyTorch's caching allocator takes on each accelerator. Torch-free at import."""

import os
from typing import Final

ALLOCATOR_VARIABLE: Final = "PYTORCH_ALLOC_CONF"


def choose_allocator_segments(accelerator_type: str | None) -> None:
    """Give CUDA's caching allocator expandable segments unless `ALLOCATOR_VARIABLE` is set.

    A tensor whose size varies from batch to batch fragments fixed segments, enough on a nearly full
    card to refuse a block smaller than the memory left idle.
    XPU keeps fixed segments, since an xccl collective on expandable ones crashes a Max 1550.
    Call this before the process's first allocation, which is when the allocator reads the variable.
    """
    if accelerator_type == "cuda":
        os.environ.setdefault(ALLOCATOR_VARIABLE, "expandable_segments:True")
