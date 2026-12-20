"""A driver's run directory: made or reopened, its log sink, its history file, and whether the next
epoch fits before the deadline.

A run directory is ``<output_root>/<dataset>/<run_name>/<run id>``, the run id being
``<timestamp>_<suffix>``, and trains one seed. It holds the resolved config, the provenance, the
outcome and the history from the moment it exists, so a run that dies before its seed opens still
leaves a record its exit can be written into.
"""

import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Final, TextIO, final

from loguru import logger
from pydantic import BaseModel

from vephormer_workbench.run.identity import ENTRY_POINT_GROUP, ENTRY_POINT_NAME
from vephormer_workbench.run.run_records import (
    CONFIG_FILE,
    HISTORY_FILE,
    HISTORY_HEADER,
    ResumedSegment,
    RunProvenance,
    RunRecord,
    append_resumed,
    atomic_write_json,
    atomic_write_text,
    check_commit_citable,
    draw_run_suffix,
    launch_from_environment,
    make_timestamp,
    new_outcome,
    read_run_record,
    resolve_commit,
    truncate_history,
    write_outcome,
    write_provenance,
)

LOG_FILE: Final = "log.txt"

DEADLINE_MARGIN_SEC: Final = 300.0
"""What a suspension leaves for the resume point's write and the teardown, beyond the next epoch's
estimate."""


@final
@dataclass(frozen=True, slots=True)
class RunDirectory:
    """An open run directory: where it is, the loguru sink writing its log, and what launched it."""

    path: Path
    log_sink: int
    provenance: RunProvenance


def open_run_directory(
    config: BaseModel,
    *,
    output_root: Path,
    dataset: str,
    run_name: str,
    results_root: Path | None,
    system_info: Mapping[str, Any],
    seed: int,
    run_dir_file: Path | None,
) -> RunDirectory:
    """Make a run directory and write its config, provenance and a fresh outcome into it.

    ``run_dir_file`` receives the directory's absolute path as soon as it exists, for a job that is
    started again to find the run it continues.

    The launcher that started it, where one named itself, is recorded with the provenance
    (`run.run_records.launch_from_environment`).

    Raises:
        RuntimeError: the run writes to the results tree from a commit it could not later be
            reproduced from (`run.run_records.check_commit_citable`), checked before anything is made;
            a launcher named itself in no form a launch takes;
            or the config does not reload from its own record, which a resume hours later at a
            walltime's boundary would otherwise be the first to find.
    """
    timestamp = make_timestamp()
    suffix = draw_run_suffix()
    run_dir = output_root / dataset / run_name / f"{timestamp}_{suffix}"
    commit = resolve_commit()
    check_commit_citable(commit, run_dir, results_root)
    launch = launch_from_environment(os.environ)
    config_dict = config.model_dump()
    if type(config).model_validate(config_dict) != config:
        raise RuntimeError(f"{run_dir}'s {CONFIG_FILE} would reload to a different config.")
    run_dir.mkdir(parents=True, exist_ok=True)
    sink = logger.add(run_dir / LOG_FILE, level="DEBUG")
    atomic_write_json(run_dir / CONFIG_FILE, config_dict)
    provenance = RunProvenance(
        run_name=run_name,
        timestamp=timestamp,
        commit=commit.provenance(),
        system_info=dict(system_info),
        launch=launch,
    )
    write_provenance(run_dir, provenance)
    write_outcome(run_dir, new_outcome(seed))
    _write_run_dir_file(run_dir_file, run_dir)
    logger.info(f"Run {run_dir.name}, seed {seed}: {run_dir}")
    logger.info(f"Config: {config_dict}")
    logger.info(f"Provenance: {provenance.model_dump()}")
    return RunDirectory(path=run_dir, log_sink=sink, provenance=provenance)


def reopen_run_directory(
    run_dir: Path,
    *,
    run_name: str,
    results_root: Path | None,
    closing: bool,
    run_dir_file: Path | None,
) -> RunDirectory:
    """An existing run directory, its log appended to, the continuation recorded in its
    `run.run_records.RESUMES_FILE`, and its provenance the one returned.

    ``closing`` reopens the run only to close its seed at the resume point, training nothing, which
    any commit may run (`check_resumes_here`).

    Raises:
        RuntimeError: the directory is not a ``run_name`` run, this checkout's commit is not
            citable, or it may not continue the record (`check_resumes_here`).
    """
    if not (run_dir / CONFIG_FILE).is_file():
        raise RuntimeError(f"{run_dir} holds no {CONFIG_FILE}; nothing to resume.")
    if run_dir.parent.name != run_name:
        raise RuntimeError(f"{run_dir} is not a {run_name!r} run directory.")
    record = read_run_record(run_dir)
    commit = resolve_commit()
    check_commit_citable(commit, run_dir, results_root)
    segment = check_resumes_here(record, closing=closing)
    append_resumed(run_dir, segment)
    sink = logger.add(run_dir / LOG_FILE, level="DEBUG")
    _write_run_dir_file(run_dir_file, run_dir)
    logger.info(f"Resuming {run_dir} (commit {commit.hash[:12]}): {segment.account}")
    return RunDirectory(path=run_dir, log_sink=sink, provenance=record.provenance)


def _write_run_dir_file(run_dir_file: Path | None, run_dir: Path) -> None:
    if run_dir_file is not None:
        # Absolute, since the reader is another process in another working directory.
        atomic_write_text(run_dir_file, f"{run_dir.resolve()}\n")


@final
@dataclass(frozen=True, slots=True)
class ResumeAnswer:
    """Whether a seed may continue at a commit, and what joins its record's training code to that
    commit's, or fails to (`commands.computation.resumable_at`)."""

    allowed: bool
    account: str


def check_resumes_here(record: RunRecord, *, closing: bool) -> ResumedSegment:
    """The continuation this checkout may run of ``record``: at the commit the record cites, at one
    whose training code the project's recorded findings declare equivalent for the seed's arm
    (`ask_resumable`), or at any commit where it only closes the seed.

    A seed continued under code that computes any number differently would be an experiment nobody
    ran, whereas one continued under an equivalent code computes what the recorded code would, so a
    fix that computes no number reaches a running seed.

    Raises:
        RuntimeError: this checkout is at another commit than the record cites, no finding joins
            the two codes for the arm number for number, and it does not only close the seed.
    """
    commit = resolve_commit()
    recorded = record.provenance.commit.hash
    answer = _resume_answer(record.run_dir, recorded, commit.hash, closing=closing)
    if not answer.allowed:
        raise RuntimeError(
            f"{record.run_dir} was launched at commit {recorded[:12]} and this checkout is at "
            f"{commit.hash[:12]}, whose training code no recorded finding declares equivalent for "
            f"its arm ({answer.account}); resume it from a checkout at {recorded}, or at a commit "
            "a finding joins (`vephormer_workbench code resumable`), so the record stays one experiment."
        )
    return ResumedSegment(
        timestamp=make_timestamp(),
        commit=commit.provenance(),
        closing=closing,
        launch=launch_from_environment(os.environ),
        account=answer.account,
    )


def _resume_answer(run_dir: Path, recorded: str, commit: str, *, closing: bool) -> ResumeAnswer:
    if recorded == commit:
        return ResumeAnswer(allowed=True, account=f"{commit[:12]} is the commit the record cites")
    if closing:
        return ResumeAnswer(allowed=True, account="the continuation only closes the seed")
    return ask_resumable(run_dir, commit)


@cache
def ask_resumable(run_dir: Path, commit: str) -> ResumeAnswer:
    """Whether the run may continue at ``commit``, as ``vephormer_workbench code resumable`` answers it.

    Asked of a child process, since the answer is the project's declaration's, which a training
    process does not load; a child that cannot answer, as where the
    record's config does not read, is a refusal carrying the last line it said. A project that
    registers no declaration records no finding either, so none of its codes are declared alike.
    """
    if not entry_points(group=ENTRY_POINT_GROUP, name=ENTRY_POINT_NAME):
        return ResumeAnswer(allowed=False, account="no finding declares the two codes equivalent")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "vephormer_workbench.commands",
            "code",
            "resumable",
            str(run_dir.resolve()),
            "--at",
            commit,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    said = " ".join(done.stdout.split())
    failure = done.stderr.strip().splitlines()[-1:] or [f"exit {done.returncode}"]
    return ResumeAnswer(
        allowed=done.returncode == 0,
        account=said if said else f"`vephormer_workbench code resumable` could not answer: {failure[0]}",
    )


def record_close(run_dir: Path, capped_config: BaseModel, epoch: int) -> None:
    """Write into ``config.json`` that the run's seed was closed at ``epoch``, its
    ``train.stop_epoch``, so the record reads as the capped run it is; the closing commit, which may
    differ from the recorded one, goes to the run's log."""
    atomic_write_json(run_dir / CONFIG_FILE, capped_config.model_dump())
    logger.info(f"Closed the seed at epoch {epoch} from commit {resolve_commit().hash}")


def open_history(run_dir: Path, resume_epoch: float | None) -> AbstractContextManager[TextIO]:
    """The history file opened for appending rows: begun with `run.run_records.HISTORY_HEADER` for a
    fresh run, and for a run resumed at ``resume_epoch`` cut back to that resume point first, since a
    tick writes its rows before its resume point and a kill between the two leaves rows the resumed
    seed writes again (`run.run_records.truncate_history`)."""
    path = run_dir / HISTORY_FILE
    if resume_epoch is None:
        atomic_write_text(path, HISTORY_HEADER)
    else:
        truncate_history(path, resume_epoch)
    return path.open("a")


def past_deadline(
    deadline: float | None, epoch_secs: Sequence[float], eval_secs: Sequence[float]
) -> bool:
    """Whether the next epoch and its tick, taken at the worst of the last three, would end after the
    deadline, ``None`` being no deadline.

    The worst rather than the mean, because the question is whether the epoch could overrun: a
    scheduler's kill arrives mid-epoch with seconds to spare, which is not enough to write a resume
    point, so the driver stops before the last epoch that fits. A cadence dearer than one tick in
    three is budgeted at its cheap ticks and can let an epoch start whose tick the walltime ends.
    """
    if deadline is None or not epoch_secs:
        return False
    estimate = max(epoch_secs[-3:]) + (max(eval_secs[-3:]) if eval_secs else 0.0)
    return time.time() + estimate + DEADLINE_MARGIN_SEC > deadline
