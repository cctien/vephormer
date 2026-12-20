"""Task-agnostic training mechanics: seeding, the LR schedule, autocast.

The pieces every training driver needs identically, regardless of task:
deterministic seeding, the per-step LR-multiplier lambda, and the autocast
context. Task-specific loop machinery (eval ticks, early-stop policies)
stays with its task pipeline.

Torch-free at import time: the config schemas import
`LRScheduleName` from here, and a config module must stay cheap to
import (see ``link_prediction.config``'s docstring), so the functions that
touch torch import it in-function.
"""

import math
import random
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Literal, assert_never

if TYPE_CHECKING:
    import torch

LRScheduleName = Literal["none", "warmup_cosine", "warmup_linear", "warmup_constant"]
"""Named once so `make_lr_lambda` dispatches on the same closed set
every task's config declares. Widening it to ``str`` at that boundary would
leave the ``assert_never`` there unable to check anything."""


def _autocast_ctx(dtype: torch.dtype | None) -> AbstractContextManager:
    """Return ``torch.amp.autocast(cuda, dtype)`` when set, else a no-op
    context. CPU autocast is left disabled — the speedup is only meaningful
    on Tensor Core GPUs and the test path doesn't need it.
    """
    import torch

    if dtype is None or not torch.cuda.is_available():
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=dtype)


def init_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def isolated_rng(seed: int) -> Generator[None]:
    """The three host streams `init_seed` seeds, seeded for the body and put
    back after it: a draw made inside is a function of ``seed`` alone, and
    the streams outside read as though it had not been made, so a run that
    reads the draw from a file and a run that makes it go on identically.
    The device streams are left alone; a draw on a device is not covered."""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def make_lr_lambda(
    kind: LRScheduleName,
    total_steps: int,
    warmup_steps: int,
    lr_floor_ratio: float,
) -> tuple[Callable[[int], float], int]:
    """Return ``(lr_lambda, effective_warmup_steps)`` for ``torch.optim.lr_scheduler.LambdaLR``.

    The lambda maps optimizer-step index → LR multiplier (relative to the
    base LR each param group was constructed with). ``effective_warmup_steps``
    is the requested ``warmup_steps`` after auto-clamp to
    ``total_steps // 10`` — returned so the caller can log what's actually
    in effect.

    Per-step granularity throughout: ``warmup_cosine`` / ``warmup_linear``
    / ``warmup_constant`` all index by step. ``none`` is a constant 1.0.

    The closure captures the schedule parameters at construction time;
    rebuild it whenever the optimizer or total budget changes.
    """
    # ``none`` is the exception the three warmup schedules are peers under: it
    # has no warmup and so none of the constants below.
    if kind == "none":
        return (lambda _step: 1.0), 0

    # Warmup is capped at 10% of training, even on short runs.
    warmup = max(min(warmup_steps, max(total_steps // 10, 1)), 1)
    floor = lr_floor_ratio
    post = max(total_steps - warmup, 1)

    def _warmup(step: int) -> float:
        return (step + 1) / warmup

    def _decayed(step: int) -> float:
        return min((step - warmup) / post, 1.0)

    match kind:
        case "warmup_constant":

            def lr_lambda(step: int) -> float:
                return _warmup(step) if step < warmup else 1.0

        case "warmup_linear":

            def lr_lambda(step: int) -> float:
                if step < warmup:
                    return _warmup(step)
                return max(floor, 1.0 - (1.0 - floor) * _decayed(step))

        case "warmup_cosine":

            def lr_lambda(step: int) -> float:
                if step < warmup:
                    return _warmup(step)
                cos = 0.5 * (1.0 + math.cos(math.pi * _decayed(step)))
                return floor + (1.0 - floor) * cos

        case unreachable:
            assert_never(unreachable)

    return lr_lambda, warmup
