"""A long pass's advance by its work: how far it is and how long it has left, said at most every
`PROGRESS_INTERVAL_SEC`, for any process, a run's or a script's.

The work is the caller's estimate of each item's cost, since a rate over items misleads where the costs are unlike,
as a cubic kernel's over graphs of all sizes. `Pace` keeps the account and logs it; `logged` gives a script a
`ports.ProgressOf` that only logs, and `run_records.Progress` adds a run's heartbeat to the same account.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, final

from loguru import logger

PROGRESS_INTERVAL_SEC: Final = 30.0
"""How often a long step says how far it is: far under the time a silent run is doubted."""


@final
@dataclass(frozen=True, slots=True)
class Estimate:
    """How far a step is: the share of its work done, and the seconds left at its rate so far, where known."""

    step: str
    done: float
    left_sec: float | None


@final
class Pace:
    """A step's account of its work, logging and returning an `Estimate` at most every `PROGRESS_INTERVAL_SEC`."""

    def __init__(self, step: str, work: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._step = step
        self._work = work
        self._done = 0.0
        self._clock = clock
        self._started = self._said = clock()

    def advance(self, work: float) -> Estimate | None:
        """Counts `work` done, and returns the estimate where the interval has passed since the last."""
        self._done += work
        now = self._clock()
        if now - self._said < PROGRESS_INTERVAL_SEC:
            return None
        self._said = now
        elapsed = now - self._started
        share = min(self._done / self._work, 1.0) if self._work > 0 else 1.0
        left = elapsed * (1.0 - share) / share if share > 0 else None
        logger.info(
            f"{self._step}: {share:.3f} of the work in {elapsed:.0f}s"
            + ("" if left is None else f", {left:.0f}s left at this rate")
        )
        return Estimate(self._step, share, left)

    def close(self) -> float:
        """The step's seconds, logged."""
        elapsed = self._clock() - self._started
        logger.info(f"{self._step}: done in {elapsed:.1f}s")
        return elapsed


@final
class Logged:
    """A step's progress said in the log alone, a `ports.PassProgress` for a process with no run."""

    def __init__(self, step: str, work: float) -> None:
        self._pace = Pace(step, work)

    def advance(self, work: float) -> None:
        self._pace.advance(work)

    def close(self) -> float:
        return self._pace.close()


def logged(step: str, work: float) -> Logged:
    """A `ports.ProgressOf` for a script: each step's progress in the log."""
    return Logged(step, work)
