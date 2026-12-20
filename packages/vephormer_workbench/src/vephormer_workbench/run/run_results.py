"""A run's ``results.json``: the numbers its closed seeds gave, written by the driver after every
closed seed and read by every tool that reports, joins or publishes them.

The schema is one model, `Results`, so the writer and each reader agree on it: a driver builds one
and writes it with `write_results`, and a reader takes `read_results`. The five statistics in each
block are `run.run_records.seed_stats`'s, a `nan` among them written as `null`.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal, Self, final

import orjson
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vephormer_workbench.run.run_records import STATS, atomic_write_json

RESULTS_FILE: Final = "results.json"

type MetricTree = dict[str, MetricTree | list[float | None]]
"""Per-seed readings by metric, one entry per closed seed in every leaf, `null` where the seed's
setting never ticked. Two nestings are written: ``{metric: {series: [...]}}``, and
``{best-<setting>: {<setting>: {metric: [...]}}}`` for a task whose checkpoint is selected on one
setting and read on several."""

PoolName = Literal["sample", "full"]
"""Which pool a sampled setting's number scores: the fixed sample its ticks read, or the whole pool
scored once per selected checkpoint after training."""


class _Stats(BaseModel):
    """The five statistics over the closed seeds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: float | None
    std: float | None
    max: float | None
    median: float | None
    min: float | None

    def stats(self) -> dict[str, float]:
        """The five statistics by name, as `run.run_records.fmt_stats` takes them, `null` read as `nan`."""
        values = (self.mean, self.std, self.max, self.median, self.min)
        return {
            name: math.nan if value is None else value
            for name, value in zip(STATS, values, strict=True)
        }


@final
class Primary(_Stats):
    """The headline: one setting's metric, its five statistics, and the pool it scores where the
    setting is sampled; absent ``pool`` means the setting scores its whole split at every tick."""

    setting: str
    metric: str
    pool: PoolName | None = None
    tick_positives: int | None = None


@final
class Oracle(_Stats):
    """The primary metric's test score at each seed's own best epoch, a diagnostic beside the
    protocol's; ``per_run`` is absent from records older than the field."""

    setting: str
    metric: str
    epochs: list[int | float]
    per_run: list[float] | None = None


@final
class PoolMetric(_Stats):
    """One metric of a scored pool: per-seed validation and test readings and the test's
    statistics."""

    valid: list[float | None]
    test: list[float | None]


@final
class PoolBlock(BaseModel):
    """A sampled setting's whole pool, scored at each seed's checkpoint selected on ``selected_by``,
    at ``commit_hash``, which may differ from the run's."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    setting: str
    pool: Literal["full"]
    selected_by: str
    epochs: list[int | None]
    commit_hash: str
    metrics: dict[str, PoolMetric]


@final
class Results(BaseModel):
    """``results.json``.

    ``primary`` is absent where no setting aggregated. Once the primary setting's whole pool is
    scored, ``full`` is its `PoolBlock`, ``primary`` is the pool's and ``primary_tick`` keeps the
    tick's headline; ``pools`` holds every scored setting's block. ``timing`` is
    `run.run_records.make_timing`'s and ``system`` the driver's system description. ``parameters`` is the
    model's parameter count where the driver counts one, absent from a record written before it did.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    primary: Primary | None
    metrics: MetricTree
    timing: dict[str, Any]
    system: dict[str, Any]
    parameters: int | None = Field(None, ge=1)
    oracle: Oracle | None = None
    full: PoolBlock | None = None
    primary_tick: Primary | None = None
    pools: dict[str, PoolBlock] | None = None

    @model_validator(mode="after")
    def _full_is_the_primary_pool(self) -> Self:
        """A record whose primary scores the full pool carries the pool, and the reverse."""
        full_primary = self.primary is not None and self.primary.pool == "full"
        if full_primary != (self.full is not None):
            raise ValueError("primary.pool is 'full' exactly where the record carries 'full'")
        return self

    @property
    def seed_count(self) -> int:
        """The closed seeds, the length of every leaf of ``metrics``."""
        return per_run_length(self.metrics)

    def primary_scores(self) -> list[float]:
        """The primary cell's per-seed test scores, holes dropped: the scored pool's where the
        primary is ``full``, the tick grid's otherwise.

        Raises:
            ValueError: the record has no primary, or its tree lacks the primary's cell.
        """
        if self.primary is None:
            raise ValueError("the record has no primary")
        setting, metric = self.primary.setting, self.primary.metric
        if self.full is not None:
            leaf: Sequence[float | None] = self.full.metrics[metric].test
            return [float(value) for value in leaf if value is not None]
        path = (
            (f"best-{setting}", setting, metric)
            if f"best-{setting}" in self.metrics
            else (metric, "test")
        )
        leaf = metric_leaf(self.metrics, path)
        if leaf is None:
            raise ValueError(f"the metrics tree has no cell {'/'.join(path)}")
        return [float(value) for value in leaf if value is not None]

    def primary_valid_scores(self) -> list[float] | None:
        """The primary metric's per-seed validation scores at the checkpoints its test scores read,
        holes dropped, or ``None`` where the record keeps none: a tree nested by selection setting
        names no validation cell.

        Raises:
            ValueError: the record has no primary.
        """
        if self.primary is None:
            raise ValueError("the record has no primary")
        metric = self.primary.metric
        if self.full is not None:
            return [float(value) for value in self.full.metrics[metric].valid if value is not None]
        if f"best-{self.primary.setting}" in self.metrics:
            return None
        leaf = metric_leaf(self.metrics, (metric, "valid"))
        return None if leaf is None else [float(value) for value in leaf if value is not None]


def metric_leaf(tree: MetricTree, path: Sequence[str]) -> list[float | None] | None:
    """The per-run list at ``path``, or ``None`` where the tree has none there."""
    node: MetricTree | list[float | None] = tree
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, list) else None


def per_run_length(metrics: MetricTree | list[float | None]) -> int:
    """The seed count behind a metrics tree: every leaf has one entry per closed seed, so the first
    leaf's length is the count under either nesting.

    Raises:
        ValueError: the tree holds no leaf.
    """
    if isinstance(metrics, list):
        return len(metrics)
    for value in metrics.values():
        return per_run_length(value)
    raise ValueError("a results metrics tree holds no per-run list")


def write_results(run_dir: Path, results: Results) -> None:
    """Write ``results.json`` atomically."""
    atomic_write_json(run_dir / RESULTS_FILE, results.model_dump(exclude_none=True))


def read_results(run_dir: Path) -> Results | None:
    """The run's results, or ``None`` before its first seed closes.

    Raises:
        pydantic.ValidationError: the file is not a `Results`.
        orjson.JSONDecodeError: the file is not JSON.
    """
    path = run_dir / RESULTS_FILE
    if not path.is_file():
        return None
    return Results.model_validate(orjson.loads(path.read_bytes()))
