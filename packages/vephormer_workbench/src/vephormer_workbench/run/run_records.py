"""Task-agnostic run-record machinery: provenance, statistics, atomic writes.

The pieces of a run's on-disk record that do not depend on any one task's
config schema: commit resolution and the citable-launch guard, system info,
run ids' suffixes and timestamps, the five-statistic seed aggregation, the
per-run metric logger, and the atomic file writers every record goes
through. Each task pipeline builds its run directories and aggregation
grids on top of these.

The rules this implements: save the resolved
config with the results, launch from a commit origin already has and record
it, and report mean / std / max / median / min over an arm's
seeds.
"""

import bisect
import hashlib
import math
import os
import re
import secrets
import socket
import statistics
import subprocess
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, Final, Literal, assert_never, final

import orjson
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vephormer_workbench.run.identity import current as current_identity, format_timestamp
from vephormer_workbench.run.pace import Pace

CONFIG_FILE: Final = "config.json"
"""The resolved experiment config a run ran, nothing else, so it reloads verbatim:
``--config <run>/config.json`` reproduces the run's config."""

MIGRATED_CONFIG_FILE: Final = "config.migrated.json"
"""A run's config as a later schema reads it, written by ``vephormer_workbench migrate`` beside `CONFIG_FILE`
where the two differ. `CONFIG_FILE` stays what ran, so a resume, a rerun or a checkpoint read at
the record's commit loads it; arms compare runs by this file where a run has one
(`run.run_index.IndexedRun.config`), so runs of one computation recorded under two schemas are one
arm. A migration writes it from `CONFIG_FILE` alone, never from an earlier migration's."""

PROVENANCE_FILE: Final = "provenance.json"
"""What launched the run (`RunProvenance`), written once beside `CONFIG_FILE`."""

ID_ALPHABET: Final = "23456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"
"""The 57 characters of every id a person quotes -- a run's suffix (`draw_run_suffix`) and an arm's
id (`run.run_index.arm_id`) -- none of which reads as another: no ``0``/``O``, no ``1``/``l``/``I``."""


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (``*.tmp`` then ``Path.rename``).

    A Ctrl-C / OOM / queue's kill between writes leaves either the prior
    file or the new file intact, never a half-written one, which matters for
    every record a later reader parses.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.rename(path)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write ``text``; see `atomic_write_bytes`."""
    atomic_write_bytes(path, text.encode())


def read_model[T: BaseModel](path: Path, model: type[T]) -> T:
    """The state file at ``path`` as ``model``.

    Raises:
        SystemExit: the file does not read as ``model``, naming it, its first field that fails,
            and what to do: a state of a shape this version does not write is migrated once or
            moved aside, never read on through an upgrade kept in the code.
    """
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the file"
        raise SystemExit(
            f"{path} does not read as the {model.__name__} this version writes ({where}: "
            f"{first['msg']}); migrate it once, or move it aside to start afresh"
        ) from None


def atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write ``obj`` as indented JSON a strict parser will accept.

    ``orjson`` renders a non-finite float as ``null``, the choice
    ``JSON.stringify`` makes. That is why it is used here rather than the
    stdlib encoder: a metric cell whose seed logged no eval tick carries
    ``nan`` into ``results.json``, and the stdlib encoder writes it as a
    bare ``NaN`` token, which is not JSON and which ``jq`` and every strict
    reader reject. A run record a report may cite has to stay readable.

    A ``Path``, which checkpoint metadata carries, is written as its string;
    any other value orjson cannot encode fails the write. A fallback that
    spelled every such value as its repr would write a record that reads as
    clean and fails at reload, hours after the run that could have raised.
    """
    atomic_write_bytes(path, json_bytes(obj))


def json_bytes(obj: Any) -> bytes:
    """``obj`` as `atomic_write_json` writes it, for a writer that puts the bytes elsewhere."""
    return orjson.dumps(
        obj, default=_path_as_str, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE
    )


def _path_as_str(value: object) -> str:
    """orjson's fallback for `atomic_write_json`: a ``Path`` and nothing else."""
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} has no JSON form; give it one at the schema.")


HISTORY_FILE: Final = "training_history.tsv"

HISTORY_HEADER: str = (
    "epoch\tloss\tsetting\tmetric\ttrain\tvalid\ttest\tbest_valid\tbest_test"
    "\tepoch_sec\teval_sec\telapsed_sec\n"
)
"""Column header of ``training_history.tsv``, one owner for both drivers.

``epoch_sec`` is the epoch that closed at this tick, negative draw included;
``eval_sec`` is the tick's own evaluation; ``elapsed_sec`` is wall time since
the seed began, so a run's cost curve is readable without differencing log
timestamps. The three are appended rather than inserted, so a reader written
against the metric columns keeps its positions.
"""


def stored_number(value: float) -> str:
    """``value`` as a record's text column holds it: the shortest text reading back as the same
    float. A record keeps every digit, and rounding belongs to whatever displays it."""
    return repr(float(value))


STATUS_FILE: Final = "status.json"
"""What a live run is doing, beside its record (`Heartbeat`)."""


@final
class PhaseProgress(BaseModel):
    """How far a phase has got, by the work it measured ahead rather than by items of unlike cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: str
    """What of the phase is under way."""
    done: float
    """The share of the step's work done, in $[0, 1]$."""
    left_hours: float | None
    """At the rate so far, ``None`` before there is one."""


@final
@dataclass(slots=True)
class Heartbeat:
    """What a live run is doing, written to `STATUS_FILE` beside its record as
    each phase starts, at every eval tick, and as a long phase advances (`Progress`).

    A watcher reads it rather than the log's prose: a pattern written against
    a banner line fails silently when the wording changes, and a phase with
    no line of its own reads as a run between ticks. ``updated`` against the
    tick interval is how long the run has been silent. A process that does not
    write the record passes ``run_dir=None`` and writes nothing.

    It holds only what the run is doing now; how the run ended is
    ``outcome.json``'s.
    """

    run_dir: Path | None
    state: dict[str, Any] = field(default_factory=dict)

    def phase(self, name: str) -> None:
        """The run starts phase ``name``; a tick's numbers are kept until the next tick."""
        self._enter(name)
        self._write()

    def progress(self, progress: PhaseProgress) -> None:
        """The phase the run is in has got this far."""
        self._write(progress=progress.model_dump())

    def tick(
        self,
        *,
        epoch: float,
        last_epoch: int,
        epoch_sec: float,
        eval_sec: float,
        setting: str,
        metric: str,
        valid: float,
        best_valid: float,
        best_test: float,
        stagnant: int | None,
        patience: int | None,
        left_hours: float,
    ) -> None:
        """An eval tick: where the seed is, its primary metric, and the hours left."""
        self._enter("training")
        self._write(
            epoch=epoch,
            last_epoch=last_epoch,
            epoch_sec=epoch_sec,
            eval_sec=eval_sec,
            setting=setting,
            metric=metric,
            valid=valid,
            best_valid=best_valid,
            best_test=best_test,
            stagnant=stagnant,
            patience=patience,
            left_hours=left_hours,
        )

    def _enter(self, name: str) -> None:
        if self.state.get("phase") == name:
            return
        self.state.pop("progress", None)
        self.state.update(phase=name, phase_started=time.time())

    def _write(self, **fields: Any) -> None:
        if self.run_dir is None:
            return
        self.state.update(fields, pid=os.getpid(), host=socket.gethostname(), updated=time.time())
        atomic_write_json(self.run_dir / STATUS_FILE, self.state)


def read_heartbeat(run_dir: Path) -> dict[str, Any] | None:
    """The run's `STATUS_FILE` as written, ``None`` where it wrote none or it cannot be read; a
    reader that decides on it reads `read_heartbeat_record` instead."""
    try:
        state = orjson.loads((run_dir / STATUS_FILE).read_bytes())
    except OSError, orjson.JSONDecodeError:
        return None
    return state if isinstance(state, dict) else None


@final
class HeartbeatTick(BaseModel):
    """An eval tick's fields of a heartbeat (`Heartbeat.tick`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    epoch: float
    last_epoch: int
    epoch_sec: float
    eval_sec: float
    setting: str
    metric: str
    valid: float | None
    """``None`` where the score was not finite, which the JSON writes as ``null``."""
    best_valid: float | None
    best_test: float | None
    stagnant: int | None
    patience: int | None
    left_hours: float


_TICK_FIELDS: Final = frozenset(HeartbeatTick.model_fields)


@final
class HeartbeatRecord(BaseModel):
    """A heartbeat as its readers take it, parsed once where it enters (`parse_heartbeat`): what
    every write carries, and the last tick's fields together, or none before the first tick."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: str
    pid: int
    host: str
    updated: float
    """The epoch second of the write, by the clock of the machine the run is on."""
    phase_started: float | None = None
    """The epoch second the phase started; ``None`` from a driver older than the field."""
    progress: PhaseProgress | None = None
    """How far the phase has got, ``None`` of one that measures no work."""
    tick: HeartbeatTick | None

    @model_validator(mode="before")
    @classmethod
    def _tick_together(cls, data: Any) -> Any:
        """The file is flat; its tick's fields are the tick."""
        if not isinstance(data, Mapping) or "tick" in data:
            return data
        tick = {key: value for key, value in data.items() if key in _TICK_FIELDS}
        rest = {key: value for key, value in data.items() if key not in _TICK_FIELDS}
        return {**rest, "tick": tick or None}

    @property
    def interval_sec(self) -> float | None:
        """The last tick's interval, its training and its evaluation; ``None`` before one."""
        return None if self.tick is None else self.tick.epoch_sec + self.tick.eval_sec


def parse_heartbeat(beat: object) -> HeartbeatRecord | None:
    """A heartbeat as written (a mapping, or its JSON text), ``None`` where it is absent or does
    not read as one: a reader degrades to what it says without one, never fails a pass on it."""
    if beat is None:
        return None
    try:
        if isinstance(beat, str | bytes):
            return HeartbeatRecord.model_validate_json(beat)
        return HeartbeatRecord.model_validate(beat)
    except ValidationError:
        return None


def read_heartbeat_record(run_dir: Path) -> HeartbeatRecord | None:
    """The run's `STATUS_FILE` as a `HeartbeatRecord`, ``None`` where it has none that reads."""
    return parse_heartbeat(read_heartbeat(run_dir))


@final
class PhaseTimer:
    """Wall-clock accounting for the phases of one run.

    A run's cost is not one number and an average over its epochs is not
    the epoch cost: a large graph spends hours in feature precompute before
    the first epoch, and a per-seed negative draw is paid once but divides
    into every epoch of the seed. Each phase is timed where it happens and
    lands in ``timing.phases``, in the order the phases ran.

    Started at construction, so the timer's own elapsed time is the whole
    call it was built at the top of -- which is what the phases have to be
    read against, since what they do not cover is the run's unattributed
    remainder.
    """

    def __init__(self, heartbeat: Heartbeat | None = None) -> None:
        self._start = time.monotonic()
        self._phases: dict[str, float] = {}
        self._heartbeat = heartbeat

    @contextmanager
    def phase(self, name: str) -> Generator[None]:
        """Time a block and record it under ``name``; a re-entered name sums.

        Records on the way out of a raise as well, so a crashed run's record
        still says which phase it died in. The heartbeat, where there is one,
        says the phase as it starts.
        """
        if self._heartbeat is not None:
            self._heartbeat.phase(name)
        started = time.monotonic()
        try:
            yield
        finally:
            self.add(name, time.monotonic() - started)

    def add(self, name: str, seconds: float) -> None:
        """Add seconds measured elsewhere -- inside a seed loop, say, where
        the phase is a per-epoch fragment rather than a block."""
        self._phases[name] = self._phases.get(name, 0.0) + seconds

    @property
    def heartbeat(self) -> Heartbeat:
        """The heartbeat the phases are said through; one writing nothing where none was given."""
        return self._heartbeat if self._heartbeat is not None else Heartbeat(None)

    @property
    def elapsed_sec(self) -> float:
        """Seconds since the timer was built."""
        return time.monotonic() - self._start

    def phases(self) -> dict[str, float]:
        """The recorded phases, insertion-ordered."""
        return dict(self._phases)


@final
class Progress:
    """A run's long step's advance by its work, logged and written to the heartbeat at most every
    `pace.PROGRESS_INTERVAL_SEC`, by the account `pace.Pace` keeps."""

    def __init__(self, heartbeat: Heartbeat, step: str, work: float) -> None:
        self._heartbeat = heartbeat
        self._pace = Pace(step, work)

    def advance(self, work: float) -> None:
        estimate = self._pace.advance(work)
        if estimate is None:
            return
        self._heartbeat.progress(
            PhaseProgress(
                step=estimate.step,
                done=estimate.done,
                left_hours=None if estimate.left_sec is None else estimate.left_sec / 3600.0,
            )
        )

    def close(self) -> float:
        """The step's seconds, logged."""
        return self._pace.close()


def wall_stats(seconds: Sequence[float]) -> dict[str, float]:
    """Five-statistic shape of a wall-time series; ``{}`` when nothing ran.

    The statistics `seed_stats` gives a metric cell, over per-epoch or
    per-eval wall times: the median ignores the first epoch that carries a
    one-off setup, and the max shows a stall that the mean absorbs. Empty
    rather than a sentinel where the phase never ran, so a reader can tell
    "no samples" from "zero seconds".
    """
    if len(seconds) == 0:
        return {}
    return seed_stats(list(seconds))


def make_timing(
    total_epochs: float,
    wall_start: float,
    ckpt_snapshot_sec: float,
    ckpt_async_sec: float,
    *,
    timer: PhaseTimer,
    epoch_secs: Sequence[float],
    eval_secs: Sequence[float],
    kernel_secs: Mapping[str, float],
) -> dict[str, Any]:
    """Build the per-run ``timing`` dict embedded in ``results.json`` and
    ``summary.txt``.

    Recomputed each time it's called (uses ``time.monotonic()``), so per-seed
    incremental writes get up-to-date wall-clock numbers.

    ``wall_total_sec`` measures the seed loop and ``wall_per_epoch_sec``
    divides it by the epochs, so both carry whatever one-off work the loop
    does -- a per-seed negative draw, most of it. ``wall_process_sec`` is the
    whole call including the setup phases before the loop, and ``epoch_sec``
    is the epoch itself. Reach for the last two to plan a queue; the first
    two are the run's totals, not its rates.

    Every extra argument is a required keyword, so a driver that grows a
    phase and forgets to hand it over fails the type check rather than
    writing a record that quietly accounts for less than the run did.
    ``kernel_secs`` is empty where a pipeline has no instrumented kernels.
    """
    wall_total = time.monotonic() - wall_start
    return {
        "total_epochs": total_epochs,
        "wall_total_sec": wall_total,
        "wall_per_epoch_sec": wall_total / (total_epochs if total_epochs > 0 else 1),
        "wall_process_sec": timer.elapsed_sec,
        "ckpt_snapshot_sec": ckpt_snapshot_sec,
        "ckpt_async_sec": ckpt_async_sec,
        "phases": timer.phases(),
        "epoch_sec": wall_stats(epoch_secs),
        "eval_sec": wall_stats(eval_secs),
        "feature_kernels": dict(kernel_secs),
    }


def format_timing_lines(timing: Mapping[str, Any]) -> list[str]:
    """Render a ``timing`` dict as the ``summary.txt`` timing block.

    One owner for the rendering, so both drivers' summaries agree on what
    each number means -- the distinction between the amortized rate and the
    epoch itself is exactly what a second spelling would lose. A record
    written without a field omits its line rather than inventing a zero.
    """
    total = (
        f"Timing:    {timing['total_epochs']} epochs, {timing['wall_total_sec']:.1f}s in the "
        f"seed loop, {timing['wall_per_epoch_sec']:.2f}s/epoch amortized"
    )
    if "wall_process_sec" in timing:
        total += f"; {timing['wall_process_sec']:.1f}s including setup"
    lines = [total]
    for label, key in (("Epoch:    ", "epoch_sec"), ("Eval:     ", "eval_sec")):
        stats = timing.get(key, {})
        if len(stats) > 0:
            lines.append(f"{label} {fmt_stats(stats, places=2)}")
    phases = timing.get("phases", {})
    if len(phases) > 0:
        lines.append(
            "Phases:    " + ", ".join(f"{name} {sec:.1f}s" for name, sec in phases.items())
        )
    lines.extend(_kernel_lines(timing.get("feature_kernels", {})))
    return lines


def _kernel_lines(kernels: Mapping[str, float]) -> list[str]:
    """One line per phase, its kernels in the order they first ran.

    Grouped rather than run together, because the comparison the section
    exists for is between phases: one pass of a kernel against another pass
    of the same kernel, which is legible on two aligned lines and lost in a
    single long one.
    """
    by_phase: dict[str, list[str]] = {}
    for key, seconds in kernels.items():
        phase, separator, kernel = key.partition("/")
        # A key carrying no phase names only its kernel, and goes in the
        # unlabelled group rather than being dropped from the report.
        group = phase if separator == "/" else ""
        name = kernel if separator == "/" else key
        by_phase.setdefault(group, []).append(f"{name} {seconds:.1f}s")

    label = "Kernels:  "
    lines: list[str] = []
    for phase, entries in by_phase.items():
        named = f"{phase}: " if len(phase) > 0 else ""
        lines.append(f"{label} {named}" + ", ".join(entries))
        label = " " * len(label)
    return lines


RUN_SUFFIX_LENGTH: Final = 6
"""Six of `ID_ALPHABET`'s characters, $57^6 \approx 3.4 \times 10^{10}$ suffixes, so ten thousand
runs draw two alike with a chance near 0.0015; the full run id, which begins with the launch's
second, is what is unique, and a lookup by suffix refuses one several runs answer to
(`run.run_index.run_by_reference`)."""


def draw_run_suffix() -> str:
    """A run id's random suffix, ending the run directory's name after its timestamp."""
    return "".join(secrets.choice(ID_ALPHABET) for _ in range(RUN_SUFFIX_LENGTH))


def make_timestamp() -> str:
    """The current moment as a run id's timestamp, in the project's time zone
    (`run.identity.ProjectIdentity.time_zone`, `run.identity.format_timestamp`).

    This is the convention's one
    implementation, so every task pipeline's run directories interleave
    chronologically under one clock.
    """
    return format_timestamp(datetime.now(tz=UTC), current_identity().zone)


@final
@dataclass(frozen=True, slots=True)
class Commit:
    """The commit a run's results cite, and whether that citation survives.

    ``hash`` names the code that ran: ``git HEAD``. A hash is
    content-addressed, so the commit it names can never change; what a record
    can lose is *reachability*, which is what the two conditions guard.

    ``pushed`` is the durable half. A commit reachable from origin's default
    branch is not collected, is fetchable by anyone holding a clone, and is
    not going to be rewritten.

    ``caveat`` is empty exactly when the working copy was clean and the commit
    was on origin at launch -- the state *then*, which is why
    `audit_recorded_commits` asks the record the same question later.
    Both let a reader of the record run the code it cites.
    """

    hash: str
    clean: bool
    pushed: bool

    def provenance(self) -> CommitProvenance:
        """What a run's ``provenance.json`` records of this commit."""
        return CommitProvenance(hash=self.hash, clean=self.clean, pushed=self.pushed)

    @property
    def caveat(self) -> str:
        """Short tag for a run's summary; empty when the commit is citable."""
        if not self.clean:
            return "uncommitted working-copy changes"
        if not self.pushed:
            return "commit not on origin"
        return ""

    @property
    def reason(self) -> str:
        """Why `caveat` breaks the citation; empty when it does not."""
        if not self.clean:
            return (
                f"the working copy has uncommitted changes, so commit {self.hash[:8]} does "
                "not describe the code this run would execute"
            )
        if not self.pushed:
            return (
                f"commit {self.hash[:8]} is not on origin's default branch, so it is "
                "reachable from this machine alone and nothing keeps it from being "
                "rewritten or collected"
            )
        return ""

    @property
    def remedy(self) -> str:
        """What to do about `caveat`; empty when there is nothing to do."""
        if not self.clean:
            return 'commit the working copy (`git commit -m "..." -- <your paths>`)'
        if not self.pushed:
            return "push the commit (`git push`), so it outlives this checkout"
        return ""


def _capture(cmd: list[str]) -> str | None:
    """Run ``cmd`` and return its stdout, or ``None`` if it failed at all."""
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode()
    except Exception:  # noqa: BLE001
        return None


def run_ok(cmd: list[str], timeout: float = 30.0) -> bool:
    """Whether ``cmd`` exited 0, a failure to run at all reading as no.

    ``GIT_TERMINAL_PROMPT`` is cleared because every caller runs unattended:
    a credential prompt on a machine with no terminal blocks until the
    timeout, turning a question about provenance into a stalled launch.
    """
    try:
        done = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
        )
    except OSError, subprocess.SubprocessError:
        return False
    return done.returncode == 0


def _origin_default_ref() -> str | None:
    """The remote-tracking ref for origin's default branch, or ``None``.

    ``refs/remotes/origin/HEAD`` is what ``git clone`` leaves behind and is
    the authoritative answer; a checkout whose clone left no such symbolic ref
    falls back to ``origin/main``. Nothing further is guessed -- reading the default branch off whichever side branch happens
    to exist would make a run's citability turn on that.
    """
    default = _capture(["git", "symbolic-ref", "--short", "-q", "refs/remotes/origin/HEAD"])
    if default is not None and default.strip():
        return default.strip()
    if _capture(["git", "rev-parse", "--verify", "-q", "refs/remotes/origin/main"]) is not None:
        return "origin/main"
    return None


@cache
def _fetch_origin() -> None:
    """Refresh the remote-tracking refs, at most once per process and bounded.

    Best effort: a launch on a machine that cannot reach the code host has to
    fail on the question it was asked -- whether this commit is on origin --
    rather than on the fetch, which the local refs may already answer.
    """
    run_ok(["git", "fetch", "--quiet", "origin"], timeout=60.0)


def _is_on_origin(commit_hash: str) -> bool:
    """Whether ``commit_hash`` is an ancestor of origin's default branch.

    Asked of the local remote-tracking ref first, which needs no network and
    errs in the direction that refuses: a ref that is behind calls a pushed
    commit unpushed, never the reverse. Only a no is worth a fetch, so the
    ordinary case -- a queue launched from a checkout that fetched to get
    here -- costs two subprocesses and no network at all.

    Ancestry rather than mere presence on some ref, because a commit pushed to
    a side branch is dropped with that branch where one on the mainline is
    not.
    """
    ref = _origin_default_ref()
    if ref is not None and run_ok(["git", "merge-base", "--is-ancestor", commit_hash, ref]):
        return True
    _fetch_origin()
    fetched = _origin_default_ref()
    if fetched is None:
        return False
    return run_ok(["git", "merge-base", "--is-ancestor", commit_hash, fetched])


@cache
def resolve_commit() -> Commit:
    """The commit this process's results cite.

    Git alone answers every part of it -- the hash, whether the tree adds
    anything on top of it, and whether origin has it. Keep it that way: a second tool is one a non-interactive shell on
    a remote machine may not have, and provenance that degrades there
    degrades silently, writing a record that reads as clean.

    Cached for the life of the process, and that is the point: the code that
    is running was fixed when it started, so an edit made mid-run must not
    retroactively change what the record says ran. It also keeps
    ``provenance.json`` (written once at setup) and ``summary.txt`` (rewritten
    after every seed) from disagreeing.
    """
    head = _capture(["git", "rev-parse", "HEAD"])
    if head is None:
        return Commit(hash="unknown", clean=False, pushed=False)
    commit_hash = head.strip()
    # A status that cannot answer is read as dirty, the direction that warns.
    status = _capture(["git", "status", "--porcelain"])
    return Commit(
        hash=commit_hash,
        clean=status is not None and not status.strip(),
        pushed=_is_on_origin(commit_hash),
    )


def writes_to_results_tree(output_dir: Path, results_root: Path) -> bool:
    """True when this run's outputs land in the results tree.

    Both sides are resolved, since the results tree is reached through a
    symlink: a path relative to the checkout and an absolute path into the
    results repository answer alike.
    """
    out, root = output_dir.resolve(), results_root.resolve()
    return out == root or root in out.parents


def check_commit_citable(commit: Commit, output_dir: Path, results_root: Path | None) -> None:
    """Refuse to start a results-tree run from an uncitable commit.

    The destination decides how the commit is held -- a run whose outputs a
    report may cite must be reproducible from its own record, and raising
    here costs seconds where the same run's feature precompute costs hours.
    Scratch output is for throwaway diagnostics, where the same demand would
    only stop smoke runs and the test suite, so it warns instead.
    A project with no results repository, ``results_root`` ``None``, cites its runs nowhere, so
    it is told what its record lacks and held to nothing.
    """
    if not commit.caveat:
        return
    if results_root is None:
        logger.info(f"Run provenance: {commit.reason}.")
        return
    if not writes_to_results_tree(output_dir, results_root):
        logger.warning(f"Run provenance: {commit.reason}. Throwaway output directory, continuing.")
        return
    raise RuntimeError(
        f"Refusing to launch: {commit.reason}.\n"
        f"This run writes to the results tree ({output_dir}), where a report may cite it. "
        f"Either {commit.remedy}, or point output_dir at a scratch directory for a "
        "throwaway run."
    )


# -- what launched a run ----------------------------------------------------


@final
class CommitProvenance(BaseModel):
    """The commit a run cites and its state at launch (`Commit`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hash: str
    """``unknown`` where git could not name ``HEAD``."""
    clean: bool | None
    """Whether the working copy added nothing on top of ``hash``; ``None`` on a
    record older than the question, which recorded no answer."""
    pushed: bool | None
    """Whether origin's default branch reached ``hash``; ``None`` as for ``clean``."""


@final
class RunProvenance(BaseModel):
    """What launched a run, apart from what it computed: a run's
    ``provenance.json``, written once at setup and never rewritten."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_name: str
    """The run directory's parent, the driver's name for what it ran."""
    timestamp: str
    """The launch instant as `make_timestamp` spells it, beginning the directory name."""
    commit: CommitProvenance
    system_info: dict[str, Any]
    """The machine, as the project's driver reads it; empty on a record older than it."""
    launch: str | None = None
    """The launcher and its row that started the run, ``chain:<chain>/<row>`` or
    ``places:<manifest>/<row>`` (`launch_from_environment`), by which a writing selects a screen's
    runs; ``None`` for a run started by hand, or recorded before launches were named."""


LAUNCH_VARIABLE: Final = "VEPHORMER_WORKBENCH_LAUNCH"
"""Where a launcher names itself to the run it starts. An environment variable rather than a
driver option, since it is provenance the run records and acts on in no way, and every project's
driver then takes it unchanged."""

_LAUNCH: Final = re.compile(r"(chain|places):[^/\s]+/[^/\s]+")


def launch_from_environment(environment: Mapping[str, str]) -> str | None:
    """The launch `LAUNCH_VARIABLE` names, ``None`` where it is unset or empty.

    Raises:
        RuntimeError: it names no launch, which a launcher's own mistake would leave in every run
            it starts.
    """
    launch = environment.get(LAUNCH_VARIABLE, "")
    if not launch:
        return None
    if not _LAUNCH.fullmatch(launch):
        raise RuntimeError(
            f"{LAUNCH_VARIABLE}={launch!r} is not chain:<chain>/<row> or places:<manifest>/<row>"
        )
    return launch


def write_provenance(run_dir: Path, provenance: RunProvenance) -> None:
    atomic_write_json(run_dir / PROVENANCE_FILE, provenance.model_dump())


RESUMES_FILE: Final = "resumes.jsonl"
"""Each continuation of a run, one `ResumedSegment` a line, appended as it opens: the record cites the
commit the run started at, and this the commit each later segment ran at."""


@final
class ResumedSegment(BaseModel):
    """A process continuing a run: when, at which commit, and why it may run there."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    """The instant it opened, as `make_timestamp` spells it."""
    commit: CommitProvenance
    closing: bool
    """Whether it only closes the seed at its resume point, training nothing."""
    launch: str | None
    """The launch that started it, as `RunProvenance.launch`."""
    account: str
    """What joins the record's training code to this commit's: the same commit, one code, the findings
    declaring the codes equivalent, or the closing."""


def append_resumed(run_dir: Path, segment: ResumedSegment) -> None:
    """Add a continuation to the run's `RESUMES_FILE`."""
    with (run_dir / RESUMES_FILE).open("ab") as file:
        file.write(orjson.dumps(segment.model_dump()) + b"\n")


def read_resumed(run_dir: Path) -> tuple[ResumedSegment, ...]:
    """The run's continuations in the order they opened, none for a run never resumed."""
    path = run_dir / RESUMES_FILE
    if not path.is_file():
        return ()
    return tuple(
        ResumedSegment.model_validate(orjson.loads(line))
        for line in path.read_bytes().splitlines()
        if line.strip()
    )


@final
@dataclass(frozen=True, slots=True)
class RunRecord:
    """A run directory's config and provenance."""

    run_dir: Path
    config: dict[str, Any]
    """The resolved experiment config, which reloads into the project's schema."""
    provenance: RunProvenance


def read_run_record(run_dir: Path) -> RunRecord:
    """A run directory's record: ``config.json``, exactly the resolved
    experiment config, and ``provenance.json``, a `RunProvenance`; run state
    lives in ``outcome.json``.

    Raises:
        ValueError: the directory holds no ``config.json`` or no
            ``provenance.json``, or a file is not JSON.
    """
    config_path = run_dir / CONFIG_FILE
    if not config_path.is_file():
        raise ValueError(f"{run_dir} holds no {CONFIG_FILE}; it is not a run directory.")
    provenance_path = run_dir / PROVENANCE_FILE
    if not provenance_path.is_file():
        raise ValueError(f"{run_dir} holds no {PROVENANCE_FILE}.")
    config = orjson.loads(config_path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} holds no mapping.")  # noqa: TRY004 - a file, not an argument
    provenance = RunProvenance.model_validate(orjson.loads(provenance_path.read_bytes()))
    return RunRecord(run_dir=run_dir, config=config, provenance=provenance)


def read_migrated_config(run_dir: Path) -> dict[str, Any] | None:
    """The run's `MIGRATED_CONFIG_FILE`, ``None`` where it has none.

    Raises:
        ValueError: the file holds no mapping.
    """
    path = run_dir / MIGRATED_CONFIG_FILE
    if not path.is_file():
        return None
    config = orjson.loads(path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError(f"{path} holds no mapping.")  # noqa: TRY004 - a file, not an argument
    return config


def config_digest(config: Mapping[str, Any]) -> str:
    """The SHA-256 of a record's config as sorted-key JSON, which names the
    configuration a run computed rather than the bytes of the file holding it:
    key order, indentation and the record's layout leave it unchanged.
    """
    return hashlib.sha256(orjson.dumps(config, option=orjson.OPT_SORT_KEYS)).hexdigest()


def audit_recorded_commits(root: Path) -> list[tuple[Path, str, str]]:
    """Every run record under ``root`` whose cited commit origin no longer reaches.

    `check_commit_citable` guards the *launch*, and only for a run whose
    output directory is the results tree; one launched to scratch and moved
    into it afterwards passes on a warning. This is the second
    check, over the record rather than the run, so a promoted directory still
    has to answer for its hash.

    A report and not a test: older records may predate the
    launch guard, so a failing assertion would need a grandfather list longer
    than the check.

    Returns ``(run directory relative to root, hash, what is wrong)``, empty
    when every record still resolves. Verdicts come from the repository and
    its remote rather than from the recorded ``commit.pushed``, which reports
    the state at launch; a commit citable then can lose its branch later,
    which is the point.
    """
    root = root.resolve()
    findings: list[tuple[Path, str, str]] = []
    for config_path in sorted(root.rglob(f"*/{CONFIG_FILE}")):
        run = config_path.parent.relative_to(root)
        try:
            record = read_run_record(config_path.parent)
        except Exception:  # noqa: BLE001
            findings.append((run, "", "unreadable record"))
            continue
        recorded = record.provenance.commit.hash
        if not recorded or recorded == "unknown":
            findings.append((run, recorded, "no commit recorded"))
            continue
        exists = _capture(["git", "cat-file", "-e", f"{recorded}^{{commit}}"]) is not None
        if exists and _is_on_origin(recorded):
            continue
        findings.append((run, recorded, "commit not on origin" if exists else "commit gone"))
    return findings


# -- what happened to a run ------------------------------------------------

OUTCOME_FILE: Final = "outcome.json"
"""The record of what happened to a run, beside ``results.json``, which
holds the statistics over its finished seeds and nothing about the others.
Written locally at every transition; published at each seed's close and at
each terminal failure, never while ``running``."""

FailedStatus = Literal["crashed", "killed", "diverged"]
"""How a seed fails. ``diverged``
is a non-finite training loss, which the driver stops the seed on; ``crashed``
an exception the driver saw; ``killed`` a signal, or an exit the launcher saw
without a terminal outcome written."""

CrashCause = Literal["out_of_memory", "exception"]
"""Why a ``crashed`` seed crashed, as the driver classified what it caught: ``out_of_memory`` where the
device ran out, which a rerun at the same packing meets again, and ``exception`` any other."""

SeedStatus = Literal["pending", "running", "suspended", "finished", FailedStatus]
"""Where one seed stands. ``suspended`` is a seed the driver stopped cleanly
before a deadline with a resume point written, to go on under the driver's
resume; no process holds it."""

RunOutcomeStatus = Literal[
    "running", "suspended", "finished", "diverged", "crashed", "killed", "abandoned"
]
"""Where the run stands, its seed's status, except ``abandoned``, which a
person writes for a run that was stopped outside any queue and will not go on.
A ``suspended`` run is one a later process continues; the publisher leaves it
alone as it leaves a running one."""

LIVE_STATUSES: frozenset[RunOutcomeStatus] = frozenset({"running", "suspended"})
"""The statuses of a run whose record is still moving: a process holds it, or one will continue it."""

_FAILED: frozenset[SeedStatus] = frozenset({"crashed", "killed", "diverged"})


@final
class SeedOutcome(BaseModel):
    """One seed's outcome. A finished seed carries its epoch count and wall
    time and nothing else, ``results.json`` holding its numbers; a failed one
    carries the reason and the last numbers the record can still cite,
    marked as what they are and never entering the statistics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    status: SeedStatus = "pending"
    epochs: int | float = Field(0, ge=0)
    """Epochs run, passes over the training rows: a fraction where a seed
    ticks several times an epoch and stopped within one."""
    wall_sec: float | None = None
    reason: str | None = None
    cause: CrashCause | None = None
    """Set on a ``crashed`` seed whose driver classified the crash; ``None`` on every other, and where
    the crash was seen from outside the driver."""
    last_finite: dict[str, float] | None = None
    """The last epoch with a finite loss: ``epoch``, ``loss``, and the eval
    tick's ``valid`` and ``test`` where one ran."""
    best_before: dict[str, float] | None = None
    """The best validation score before the failure with its epoch and test."""


@final
class HonouredStop(BaseModel):
    """A `StopRequest` the driver honoured (`record_stop`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    epoch: int = Field(ge=1)
    """The epoch the seed closed at, which ``train.stop_epoch`` in ``config.json`` names."""
    requested_epoch: int = Field(ge=1)
    """The epoch asked for, which a seed already past it overshoots to its next resume point."""


@final
class RunOutcome(BaseModel):
    """What happened to a run, which trains one seed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: RunOutcomeStatus
    updated: str
    seed: SeedOutcome
    stop_requested: HonouredStop | None = None
    """Where a stop request capped the run; ``None`` where none did."""

    def with_seed(self, **update: Any) -> RunOutcome:
        """This outcome with its seed updated and the run's status derived from it, an
        ``abandoned`` run's staying abandoned."""
        seed = self.seed.model_copy(update=update)
        return self.model_copy(
            update={
                "seed": seed,
                "status": "abandoned" if self.status == "abandoned" else _derive_status(seed),
                "updated": make_timestamp(),
            }
        )

    @property
    def open(self) -> bool:
        """Whether the seed is pending, running or suspended: the one an exit seen from outside
        lands on, and the one a resume continues."""
        return self.seed.status in ("pending", "running", "suspended")

    def stopped(self, status: FailedStatus, reason: str) -> RunOutcome:
        """This outcome once the process is gone: an open seed takes ``status`` and ``reason``."""
        return self.with_seed(status=status, reason=reason) if self.open else self

    def failed(self) -> bool:
        return self.seed.status in _FAILED

    def summary(self) -> str:
        """``seed 3 diverged at epoch 199`` -- what happened, for a subject line."""
        seed = self.seed
        cause = "" if seed.cause is None else f" ({seed.cause})"
        said = f"seed {seed.seed} {seed.status}{cause}" + (
            f" at epoch {seed.epochs}" if self.failed() else ""
        )
        return f"abandoned, {said}" if self.status == "abandoned" else said


def _derive_status(seed: SeedOutcome) -> RunOutcomeStatus:
    match seed.status:
        case "pending" | "running":
            return "running"
        case "suspended" | "finished" | "crashed" | "killed" | "diverged":
            return seed.status
        case unreachable:
            assert_never(unreachable)


def new_outcome(seed: int) -> RunOutcome:
    """A run just launched: its seed pending, the run running."""
    return RunOutcome(status="running", updated=make_timestamp(), seed=SeedOutcome(seed=seed))


def write_outcome(run_dir: Path, outcome: RunOutcome) -> None:
    atomic_write_json(run_dir / OUTCOME_FILE, outcome.model_dump())


def read_outcome(run_dir: Path) -> RunOutcome | None:
    """The run's outcome, or ``None`` for a record written before it was kept."""
    path = run_dir / OUTCOME_FILE
    if not path.is_file():
        return None
    return RunOutcome.model_validate(orjson.loads(path.read_bytes()))


STOP_REQUEST_FILE: str = "stop_request.json"


@final
class StopRequest(BaseModel):
    """A request, written beside a running run's record, that its seed stop at the
    first resume point at or past ``epoch`` and close there, as ``train.stop_epoch``
    closes a seed: the schedule's horizon stays ``epochs``, the seed finishes at its
    best checkpoint, and every later seed of the run takes the same cap.

    The driver reads it after each resume point on an epoch boundary, so a seed
    already past ``epoch`` stops at its next one and the record names that epoch.
    It stops the seed at the commit its record cites, where a kill followed by
    a resume that closes the seed would close it at another."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    epoch: int = Field(ge=1)
    """The epoch to stop at; below 1 there is no resume point to stop at."""
    requested: str
    """When the request was written, as `make_timestamp` spells it."""


def request_stop(run_dir: Path, epoch: int) -> StopRequest:
    """Ask the run in ``run_dir`` to stop at ``epoch`` (`StopRequest`).

    Raises:
        ValueError: the directory holds no run, the run is not running or
            suspended, or ``epoch`` is past the schedule.
    """
    config_path = run_dir / CONFIG_FILE
    if not config_path.is_file():
        raise ValueError(f"{run_dir} holds no {CONFIG_FILE}; it is not a run directory.")
    outcome = read_outcome(run_dir)
    if outcome is None or outcome.status not in LIVE_STATUSES:
        status = f"no {OUTCOME_FILE}" if outcome is None else outcome.status
        raise ValueError(f"{run_dir} is not running or suspended ({status}); nothing to stop.")
    horizon = orjson.loads(config_path.read_bytes())["train"]["epochs"]
    if epoch > horizon:
        raise ValueError(f"epoch {epoch} is past the run's schedule of {horizon} epochs.")
    request = StopRequest(epoch=epoch, requested=make_timestamp())
    atomic_write_json(run_dir / STOP_REQUEST_FILE, request.model_dump())
    return request


POOL_SKIP_FILE: str = "skip_pool.json"
"""A person's word, beside a run's record, that its pool need not be scored:
the automatic paths leave it owed, where only an explicit score scores it."""


def request_skip_pool(run_dir: Path) -> None:
    """Ask the run in ``run_dir`` to leave its whole pool unscored.

    The driver's pool phase and a chain's next link skip it, and a pass
    already under way ends at its next part, leaving the parts on disk; an
    explicit ``--score`` still scores it. What a run on a benchmark reported
    by its own split owes nothing to a pool of hours, and ending the pass by
    killing the process loses the record's close with it.

    Raises:
        ValueError: the directory holds no run.
    """
    if not (run_dir / CONFIG_FILE).is_file():
        raise ValueError(f"{run_dir} holds no {CONFIG_FILE}; it is not a run directory.")
    atomic_write_json(run_dir / POOL_SKIP_FILE, {"requested": make_timestamp()})


def pool_skip_requested(run_dir: Path) -> bool:
    """Whether a person asked the run to leave its pool unscored (`request_skip_pool`)."""
    return (run_dir / POOL_SKIP_FILE).is_file()


def read_stop_request(run_dir: Path) -> StopRequest | None:
    """The run's `StopRequest`, or ``None`` where there is none.

    An unreadable request is logged and read as none rather than raised: the
    reader is a seed days into its schedule, and `request_stop` is the writer
    that validates."""
    path = run_dir / STOP_REQUEST_FILE
    if not path.is_file():
        return None
    try:
        return StopRequest.model_validate(orjson.loads(path.read_bytes()))
    except (orjson.JSONDecodeError, ValueError) as error:
        logger.error(f"Ignoring an unreadable {path}: {error}")
        return None


def hours_left(
    *,
    position: float,
    last_epoch: int,
    epoch_sec: float,
    eval_sec: float,
    evals_per_epoch: int,
    epochs_per_eval: int,
) -> float:
    r"""Hours a run has left at a tick's pace, its seed's epochs to ``last_epoch``, early stopping
    ignored.

    An epoch costs $k (t_\mathrm{train} + t_\mathrm{eval} / e)$ with $k$ the ticks
    an epoch and $e$ the intervals between ticks, ``epoch_sec`` being one
    interval's training time. An upper bound, which is the side both a person
    waiting and a prepaid balance want to err on."""
    epoch = evals_per_epoch * (epoch_sec + eval_sec / epochs_per_eval)
    return max(last_epoch - position, 0.0) * epoch / 3600


def capped_config(config_dict: Mapping[str, Any], epoch: int) -> dict[str, Any]:
    """``config_dict`` with its seeds capped at ``epoch`` (``train.stop_epoch``)."""
    return {**config_dict, "train": {**config_dict["train"], "stop_epoch": epoch}}


def record_stop(
    run_dir: Path,
    config_dict: Mapping[str, Any],
    outcome: RunOutcome,
    epoch: int,
    requested_epoch: int,
) -> RunOutcome:
    """Record that a stop request closed the run's seed at ``epoch``:
    ``config.json`` takes it as ``train.stop_epoch``, so the record reads as the
    capped run it is, and ``outcome.json`` the `HonouredStop`. The request file
    is spent once the record carries it, so a process continuing the seed
    follows the cap alone rather than the epoch the request named. Returns the
    outcome as written."""
    atomic_write_json(run_dir / CONFIG_FILE, capped_config(config_dict, epoch))
    stopped = outcome.model_copy(
        update={"stop_requested": HonouredStop(epoch=epoch, requested_epoch=requested_epoch)}
    )
    write_outcome(run_dir, stopped)
    (run_dir / STOP_REQUEST_FILE).unlink(missing_ok=True)
    return stopped


def record_exit(run_dir: Path, returncode: int) -> RunOutcome | None:
    """What a process that watched the run writes when it exits without a
    terminal outcome: the seed in flight is ``killed`` on a signal and
    ``crashed`` on a non-zero exit, with the exit named as the reason. A run
    whose own driver already wrote a terminal outcome, or that kept no
    outcome, is left as it is; the return is what stands afterwards."""
    outcome = read_outcome(run_dir)
    if outcome is None or outcome.status != "running":
        return outcome
    status: FailedStatus = "killed" if returncode < 0 else "crashed"
    reason = f"signal {-returncode}" if returncode < 0 else f"exit {returncode}"
    outcome = stopped_outside(outcome, status, reason, read_progress(run_dir))
    write_outcome(run_dir, outcome)
    return outcome


def record_setup_failure(run_dir: Path, error: BaseException) -> RunOutcome | None:
    """What a driver writes when it fails before its seed opens -- in the data
    load, the feature pass, the model build or the process group's start: the
    seed takes ``killed`` on an interrupt and ``crashed`` otherwise, with the
    error as its reason, so the publisher takes the record. A run whose seed is
    past pending -- one that failed and recorded itself, a resumed run's
    suspended seed -- is left as it is; the return is what stands afterwards."""
    outcome = read_outcome(run_dir)
    if outcome is None or outcome.seed.status != "pending":
        return outcome
    status: FailedStatus = "killed" if isinstance(error, KeyboardInterrupt) else "crashed"
    reason = f"before the seed opened: {type(error).__name__}: {error}"[:200]
    outcome = outcome.stopped(status, reason)
    write_outcome(run_dir, outcome)
    return outcome


def history_progress(history: str, primary: tuple[str, str] | None) -> dict[str, Any]:
    """The seed fields a ``training_history.tsv`` answers for a process gone without writing them:
    the epoch its rows reach, the last row with a finite loss, and the best validation score with
    its epoch and test; empty where no row was written.

    A tick writes a row per setting and metric, so the scores are read from the rows of
    ``primary``, the heartbeat's ``(setting, metric)``, or of the one pair the rows hold where
    ``primary`` is ``None``; with neither, the progress is the epoch and the loss alone. The rows
    carry the running best, so its epoch is the first row holding the last row's best, whatever
    direction the metric improves in."""
    lines = history.splitlines()
    if len(lines) < 2:
        return {}
    columns = lines[0].split("\t")
    rows = [dict(zip(columns, line.split("\t"), strict=True)) for line in lines[1:] if line]
    if not rows:
        return {}
    pairs = {(row["setting"], row["metric"]) for row in rows}
    chosen = primary if primary is not None else next(iter(pairs)) if len(pairs) == 1 else None
    scored = [row for row in rows if (row["setting"], row["metric"]) == chosen]

    def number(row: dict[str, str], column: str) -> float:
        return float(row[column])

    finite = [row for row in rows if math.isfinite(number(row, "loss"))]
    last_finite: dict[str, float] | None = None
    if finite:
        last = finite[-1]
        last_finite = {"epoch": number(last, "epoch"), "loss": number(last, "loss")}
        tick = [row for row in scored if row["epoch"] == last["epoch"]]
        if tick and math.isfinite(number(tick[0], "valid")):
            last_finite.update(valid=number(tick[0], "valid"), test=number(tick[0], "test"))
    best_before: dict[str, float] | None = None
    if scored and math.isfinite(best := number(scored[-1], "best_valid")):
        first = next(row for row in scored if number(row, "best_valid") == best)
        best_before = {
            "epoch": number(first, "epoch"),
            "valid": best,
            "test": number(scored[-1], "best_test"),
        }
    epoch = number(rows[-1], "epoch")
    return {
        "epochs": int(epoch) if epoch.is_integer() else epoch,
        "last_finite": last_finite,
        "best_before": best_before,
    }


def heartbeat_primary(beat: HeartbeatRecord | None) -> tuple[str, str] | None:
    """The ``(setting, metric)`` a heartbeat's ticks score, ``None`` where it never ticked."""
    if beat is None or beat.tick is None:
        return None
    return beat.tick.setting, beat.tick.metric


def read_progress(run_dir: Path) -> dict[str, Any]:
    """`history_progress` of the run's history, under its heartbeat's primary where it wrote one;
    empty where the history is absent or does not read, since the outcome it fills stands without
    it; a history that exists and does not read is warned of, a run that ticked no epoch having
    none."""
    if not (run_dir / HISTORY_FILE).is_file():
        return {}
    try:
        return history_progress(
            (run_dir / HISTORY_FILE).read_text(), heartbeat_primary(read_heartbeat_record(run_dir))
        )
    except (OSError, ValueError, KeyError) as error:
        logger.warning(f"{run_dir}'s history does not read ({error}); its outcome says no epochs.")
        return {}


def stopped_outside(
    outcome: RunOutcome, status: FailedStatus, reason: str, progress: Mapping[str, Any]
) -> RunOutcome:
    """``outcome`` once its process is gone without writing one: an open seed takes ``status``,
    ``reason`` and the ``progress`` its history answers (`history_progress`), each field the seed
    has not already recorded."""
    if not outcome.open:
        return outcome
    seed = outcome.seed
    recorded = {
        "epochs": seed.epochs != 0,
        "last_finite": seed.last_finite is not None,
        "best_before": seed.best_before is not None,
    }
    filled = {
        name: value for name, value in progress.items() if not recorded[name] and value is not None
    }
    return outcome.with_seed(status=status, reason=reason, **filled)


def mark_abandoned(run_dir: Path, reason: str) -> RunOutcome:
    """A person's word that a ``running`` or ``suspended`` run stopped outside
    any queue and will not go on, which is what lets the publisher take it: the
    seed in flight is ``killed`` with the reason, and the run is ``abandoned``.

    A run directory that died before its driver wrote an outcome holds a
    ``config.json`` and a log and nothing else; its outcome is the one its
    driver would have written, its seed pending, read off the config.

    Raises:
        ValueError: the directory holds no run, or the run is neither running
            nor suspended.
    """
    outcome = read_outcome(run_dir)
    if outcome is None:
        config_path = run_dir / CONFIG_FILE
        if not config_path.is_file():
            raise ValueError(f"{run_dir} holds no {CONFIG_FILE}; it is not a run directory.")
        train = orjson.loads(config_path.read_bytes())["train"]
        outcome = new_outcome(train["seed"])
    try:
        marked = abandoned(outcome, reason, read_progress(run_dir))
    except ValueError as error:
        raise ValueError(f"{run_dir} {error}") from None
    write_outcome(run_dir, marked)
    return marked


def abandoned(outcome: RunOutcome, reason: str, progress: Mapping[str, Any]) -> RunOutcome:
    """The outcome `mark_abandoned` writes: the seed in flight ``killed`` with the reason and the
    ``progress`` its history answers (`history_progress`), and the run ``abandoned``.

    Raises:
        ValueError: the run is neither running nor suspended.
    """
    if outcome.status not in ("running", "suspended"):
        raise ValueError(f"is {outcome.status!r}, not running or suspended; nothing to mark.")
    stopped = stopped_outside(outcome, "killed", reason, progress)
    return stopped.model_copy(update={"status": "abandoned", "updated": make_timestamp()})


def truncate_history(path: Path, epoch: float) -> None:
    """Drop the rows a killed process wrote past the resume point.

    A tick writes its history rows before its resume point, so a kill between
    the two leaves rows of an epoch the resumed seed runs again; without this
    the file would carry that epoch twice. ``epoch`` is the resume point's
    position as the rows spell it (`epoch_position` in the link driver, the
    epoch number in the graph driver).

    Both drivers write `HISTORY_HEADER`, which is why this lives here rather
    than beside either of them: a column added for one and not the other is
    what would break it.
    """
    if not path.is_file():
        return
    lines = path.read_text().splitlines(keepends=True)
    kept = [lines[0]]
    for line in lines[1:]:
        if float(line.split("\t", 1)[0]) <= epoch:
            kept.append(line)
    atomic_write_text(path, "".join(kept))


def seed_stats(scores: list[float]) -> dict[str, float]:
    """Distribution shape of one metric cell across an arm's seeds.

    ``std`` is the *sample* standard deviation (``ddof=1``). That is the
    estimator every table this repository is read against uses: HeaRT's
    ``Logger.print_statistics`` reports ``torch.std`` over its runs, as do
    the OGB, MPLP and SEAL aggregators it descends from, and ``torch.std``
    is unbiased by default. The population estimator understates the spread
    by ``sqrt(N / (N - 1))`` -- 5% at ten seeds, 22% at three -- which lands
    directly in the ``±`` column next to published ones.

    A single seed has no sample spread, so ``std`` is 0.0 there rather than
    the ``nan`` the estimator is defined to give.

    ``scores`` carries one entry per seed that has a score for this cell, the
    caller having already dropped the holes; a ``nan`` reaching here would
    silently carry into all five statistics.
    """
    values = [float(score) for score in scores]
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "max": max(values),
        "median": statistics.median(values),
        "min": min(values),
    }


STATS: tuple[str, ...] = ("mean", "std", "max", "median", "min")
"""Order the five statistics appear in, everywhere they appear.

All five are given over an arm's seeds because mean ± std
hides tail-luck, skew and worst case. One helper computes them, so
that the log line, ``summary.txt``, ``results.tsv`` and ``results.json`` agree
-- which means the *rendering* too, not only the arithmetic: three call sites
each spelling out five ``:.4f`` fields is three chances for one to drop a
statistic or reorder them.
"""


def fmt_stats(stats: dict[str, float], places: int = 4) -> str:
    """``mean=… std=… max=… median=… min=…`` for a log line or summary row."""
    return " ".join(f"{k}={stats[k]:.{places}f}" for k in STATS)


def metric_lower_is_better(key: str) -> bool:
    """Return True for metrics where lower values are better (losses, errors).

    The one owner of the direction, so nothing can disagree about which way
    is better: the running-best curve in ``training_history.tsv``, the
    per-epoch banner, a tracker's ``best_valid`` / ``best_test`` series, the
    best-validation checkpoint, the early stopper and an arm table's
    ranking all read it. Minima for loss-style metrics, maxima for ranking
    ones (MRR, Hits@K, AUC, AP).

    Heuristic match on the key: anything containing ``"loss"`` is
    lower-is-better, as are the regression errors (``mae``, ``rmse``,
    ``mse``) matched as whole keys — a substring test there would catch
    ``"mean"``.
    """
    lowered = key.lower()
    return "loss" in lowered or lowered in ("mae", "rmse", "mse")


@final
class RunLogger:
    """Tracks (train, valid, test) results across eval checkpoints for a single run.

    Each checkpoint also records the (1-based) training epoch it was
    evaluated at. Epochs are strictly increasing across ``add`` calls
    within a run; they are the alignment key for cross-setting lookups
    (see `test_at_epoch`), since under per-setting
    ``eval_multiplier`` cadences the *tick index* of two series refers
    to different epochs.
    """

    def __init__(self, lower_is_better: bool = False) -> None:
        self.results: list[tuple[float, float, float]] = []
        self.epochs: list[int | float] = []
        self.lower_is_better = lower_is_better

    def add(self, result: tuple[float, float, float], epoch: float) -> None:
        self.results.append(result)
        self.epochs.append(epoch)

    def best_valid_idx(self) -> int:
        """Return the checkpoint index with the best validation score.

        "Best" is ``argmax`` for ranking metrics and ``argmin`` when
        ``lower_is_better`` was set (losses, regression errors).
        """
        if not self.results:
            return 0
        valid = [scores[1] for scores in self.results]
        pick = min if self.lower_is_better else max
        return pick(range(len(valid)), key=valid.__getitem__)

    def best_valid_epoch(self) -> int | float:
        """Return the training epoch of the best-validation checkpoint.

        Returns 0 when no checkpoints have been recorded (no epoch can
        be earlier than the 1-based epoch of any real checkpoint).
        """
        if not self.epochs:
            return 0
        return self.epochs[self.best_valid_idx()]

    def test_at_epoch(self, epoch: float) -> float:
        """Return the test score at the last checkpoint whose epoch is <= ``epoch``.

        Cross-setting aggregation passes the best epoch chosen on the
        *best_by* setting's validation curve; under per-setting
        ``eval_multiplier`` this series (the *test_on* setting) may be
        evaluated on a different cadence, so the lookup aligns on epoch,
        not tick index. The result is the last test_on score evaluated
        on or before the chosen best epoch — exact when the epoch is
        shared by both cadences (in particular, a same-series lookup
        returns exactly the score at that epoch's checkpoint), and the
        nearest earlier evaluation otherwise.

        Falls back to the first checkpoint when ``epoch`` precedes every
        recorded checkpoint, and returns 0.0 when nothing was recorded.
        """
        if not self.results:
            return 0.0
        # epochs is strictly increasing, so bisect finds the last tick <= epoch.
        idx = max(bisect.bisect_right(self.epochs, epoch) - 1, 0)
        return self.results[idx][2]

    def best_test_any(self) -> tuple[float, int | float]:
        """The test score at its own best checkpoint, and that epoch: the
        oracle reading.

        Not the protocol -- the protocol reads test at the best-validation
        epoch -- but the number that says how far the two disagree. On a
        split whose validation and test examples are drawn differently the
        two can move
        against each other under training, and a record carrying only the
        protocol reading cannot show it. ``(0.0, 0)`` before any checkpoint.
        """
        if not self.results:
            return 0.0, 0
        test = [scores[2] for scores in self.results]
        pick = min if self.lower_is_better else max
        idx = pick(range(len(test)), key=test.__getitem__)
        return test[idx], self.epochs[idx]

    def best_so_far(self) -> tuple[float, float]:
        """Return ``(best_valid, test_at_best_valid)`` across the checkpoints
        recorded so far in this run.

        Used to stream a running-best curve into ``training_history.tsv``,
        the per-epoch loguru log, and the tracker — callers don't have to wait
        until end-of-run for the picture of "how good have we gotten so
        far, and what was the test score at that peak?".

        Returns ``(0.0, 0.0)`` when no checkpoints have been recorded yet.
        """
        if not self.results:
            return 0.0, 0.0
        idx = self.best_valid_idx()
        _, valid_v, test_v = self.results[idx]
        return valid_v, test_v
