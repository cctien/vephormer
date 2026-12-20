"""Which launcher starts the inductor's Triton kernels on each accelerator. Torch-free at import."""

import os
from typing import Final

LAUNCHER_VARIABLE: Final = "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"


def choose_kernel_launcher(accelerator_type: str | None) -> None:
    """Start XPU's compiled kernels through Triton's own launcher unless `LAUNCHER_VARIABLE` is set.

    On a Max 1550 under the LTS2 graphics compiler, an autotuning config can compile to a zebin that holds
    no kernel, which loading by name refuses with Level Zero's `ZE_RESULT_ERROR_INVALID_KERNEL_NAME`
    (`L0 runtime error: 78000011`).
    Triton's own launcher drops such a config and keeps the rest, whereas the inductor's static launcher
    fails the compile, so a bfloat16 or float16 autocast forward that fuses a large backward never trains.
    Every other accelerator keeps the inductor's default.
    """
    if accelerator_type != "xpu" or LAUNCHER_VARIABLE in os.environ:
        return
    import torch._inductor.config

    # The canonical name, which XPU reads too; `use_static_triton_launcher` is its alias, which some
    # releases do not expose as an attribute.
    torch._inductor.config.use_static_cuda_launcher = False
