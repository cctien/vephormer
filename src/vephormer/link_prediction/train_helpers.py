"""Training-loop mechanics: early stopping and the eval tick.

This module holds the machinery the seed's training calls directly; its
neighbours hold what it only reaches through them — `.checkpointing` (atomic
writes and the background saver) and `.results` (run directory, provenance, per-run
accounting, aggregation).

`run_eval_tick` belongs here rather than in any of those: it is the hub
tying checkpointing, early stopping and results together at one eval boundary,
so moving it would relocate the coupling rather than remove it.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Literal, assert_never, final

from loguru import logger
from vephormer_workbench.run.run_records import (
    Heartbeat,
    RunLogger,
    hours_left,
    metric_lower_is_better,
    stored_number,
)
from vephormer_workbench.run.site import Tracker
from torch import nn

from vephormer.link_prediction.checkpointing import CheckpointSaver, Snapshot
from vephormer.link_prediction.config import ExperimentConfig, TrainConfig


def epoch_position(index: int, evals_per_epoch: int) -> int | float:
    """Where the loop's ``index``-th tick interval ends, in epochs, an epoch
    being one pass over the training rows: the index itself at one eval an
    epoch, kept an integer so those records read as they always have, and
    ``index / evals_per_epoch`` otherwise. The loop, the checkpoints' names,
    the sampler and the tracker's step count intervals; everything a person
    or a record reads as an epoch goes through here."""
    return index if evals_per_epoch == 1 else index / evals_per_epoch


def format_epoch(position: float) -> str:
    return f"{position:4d}" if isinstance(position, int) else f"{position:7.3f}"


def resolve_early_stop(
    train_config: TrainConfig,
    active_settings: list[str],
    epochs: int,
) -> tuple[dict[str, int], str]:
    """Compute per-setting early-stop thresholds for a training run.

    Both ``train.early_stop_evals`` (eval-tick units) and
    ``train.early_stop_epochs`` (epoch units) are independent
    constraints. For each setting, the operative threshold is the
    ``min`` of whatever each knob contributes after translation to
    eval-tick units. A setting is gated if at least one knob has a
    finite contribution for it; otherwise exempt.

    Disabling (per knob): scalar ``"disabled"`` or empty ``{}`` —
    both mean "no constraint". With both knobs disabled the run
    consumes ``train.epochs``.

    The AND policy — wait until *every* gating setting stagnates
    before stopping — lives in `_EarlyStopper`. This helper
    produces the input that drives it.

    Returns:
        thresholds: ``{setting: ticks}`` for every gating setting.
            Settings absent from this dict are exempt; empty dict
            means early stopping is globally disabled.
        log_line: human-readable description of the resolved policy.

    Args:
        train_config: ``TrainConfig`` instance.
        active_settings: ``ExperimentConfig.eval_settings`` — the
            settings actually evaluated during the run. Scalar knob
            values are broadcast across these; dict variants are
            intersected with these (extra keys are caught upstream by
            an ``ExperimentConfig`` validator).
        epochs: ``train.epochs`` — used only for the "can fire inside
            budget" annotation in the log line.
    """
    epochs_per_eval = train_config.epochs_per_eval

    def _per_setting_epochs_per_tick(setting: str) -> int:
        mult = train_config.eval_multiplier.get(setting, 1)
        return max(1, epochs_per_eval * mult)

    def _in_ticks(value: int, setting: str, unit: Literal["evals", "epochs"]) -> int:
        """One threshold in eval-tick units, the currency the caller compares in."""
        match unit:
            case "epochs":
                return math.ceil(value / _per_setting_epochs_per_tick(setting))
            case "evals":
                return value
            case unreachable:
                assert_never(unreachable)

    def _resolve_knob(
        value: int | dict[str, int] | Literal["disabled"],
        unit: Literal["evals", "epochs"],
    ) -> dict[str, int]:
        """Translate one knob's value to per-setting eval-tick thresholds.

        ``unit`` is ``"evals"`` (no translation) or ``"epochs"``
        (translate via per-setting ``epochs_per_tick``). Returns a
        dict of finite contributions; settings the knob does not
        constrain are simply absent from the dict. Value bounds are the
        schema's (``EarlyStopKnob``).
        """
        if value == "disabled":
            return {}
        if isinstance(value, int):
            return {s: _in_ticks(value, s, unit) for s in active_settings}
        # Dict form. Keys are validated upstream against config.eval_settings,
        # but a setting can still be dropped at runtime (e.g. benchmark with no
        # negatives) — a threshold for an inactive setting would never advance
        # its kill counter and the AND policy would disable early stopping
        # for the whole run, so intersect with active_settings here.
        return {s: _in_ticks(v, s, unit) for s, v in value.items() if s in active_settings}

    evals_t = _resolve_knob(train_config.early_stop_evals, "evals")
    epochs_t = _resolve_knob(train_config.early_stop_epochs, "epochs")

    # Min-wins per key: a setting is gated if at least one knob contributes a
    # threshold for it, and the operative one is the smaller (fires sooner).
    # Settings missing from both knobs are absent here, hence exempt.
    thresholds: dict[str, int] = {
        setting: min(t for t in (evals_t.get(setting), epochs_t.get(setting)) if t is not None)
        for setting in evals_t.keys() | epochs_t.keys()
    }

    # --- Log line ---
    knob_parts = [
        f"{name}={resolved}" if resolved else f"{name}={raw!r} (disabled)"
        for name, raw, resolved in (
            ("early_stop_evals", train_config.early_stop_evals, evals_t),
            ("early_stop_epochs", train_config.early_stop_epochs, epochs_t),
        )
    ]
    knob_descr = "; ".join(knob_parts)

    if not thresholds:
        log_line = f"Early stopping: globally disabled — {knob_descr}"
        return {}, log_line

    # AND across gating settings: the earliest-possible stop epoch is
    # the MAX over per-setting fire-at epochs. The first eval always
    # improves over the -inf init, so the earliest fire is the tick
    # after `threshold + 1` evaluations: (ticks + 2) ticks in.
    fire_ats: dict[str, int] = {
        s: (ticks + 2) * _per_setting_epochs_per_tick(s) for s, ticks in thresholds.items()
    }
    earliest = max(fire_ats.values())
    if earliest > epochs:
        budget_note = f"budget={epochs} epochs — threshold cannot fire (budget caps first)"
    else:
        budget_note = (
            f"budget={epochs} epochs — fires earliest at epoch ~{earliest} "
            f"(per-setting fire-at: {fire_ats})"
        )

    gating = sorted(thresholds.keys())
    exempt = sorted(set(active_settings) - set(gating))
    exempt_note = f", exempt={exempt}" if exempt else ""
    log_line = (
        f"Early stopping (AND across {gating}{exempt_note}, ticks={thresholds}): "
        f"{knob_descr}, epochs_per_eval={epochs_per_eval}; {budget_note}"
    )
    return thresholds, log_line


@final
class _EarlyStopper:
    """AND-policy early stopping across one or more eval settings.

    Training stops only once *every* configured setting has stagnated
    for its own ``patience_ticks`` threshold.

    A "configured" setting is one whose key appears in ``thresholds``
    (built by `resolve_early_stop`). Other active settings that
    are evaluated but absent from ``thresholds`` are exempt — their
    stagnation neither triggers nor blocks early-stop. Empty
    ``thresholds`` means globally disabled.

    Best-checkpoint saving (one ``best_<setting>.pt`` per active
    setting) is independent of early-stop and lives at the call site —
    callers maintain a separate ``best_valids_per_setting`` dict.

    Usage::

        thresholds, log = resolve_early_stop(cfg.train, eval_settings, cfg.train.epochs)
        logger.info(log)
        stopper = _EarlyStopper(thresholds)
        for epoch in ...:
            ...
            for s in settings_this_tick:
                stopper.update(s, results[s][metric_for(s)][1])
            if stopper.should_stop():
                break
    """

    def __init__(self, thresholds: dict[str, int]) -> None:
        self.thresholds = dict(thresholds)
        # -inf so the very first eval always registers as an improvement.
        # Initializing to 0.0 silently fails the "improvement" check on
        # metrics that can dip below 0 early (AUC near 0.5, MRR transients
        # under fp32 noise) and inflates the kill counter spuriously.
        self.best_valids: dict[str, float] = {s: float("-inf") for s in thresholds}
        self.kill_counts: dict[str, int] = {s: 0 for s in thresholds}

    def update(self, setting: str, current_valid: float) -> None:
        """Record a new validation score for one setting.

        No-op for settings not in ``thresholds`` (exempt or globally
        disabled). Resets the setting's kill count on improvement,
        increments otherwise. Call only on ticks where ``setting`` was
        actually evaluated; otherwise its counter races ahead of the
        signal.
        """
        if setting not in self.thresholds:
            return
        if current_valid > self.best_valids[setting]:
            self.best_valids[setting] = current_valid
            self.kill_counts[setting] = 0
        else:
            self.kill_counts[setting] += 1

    def should_stop(self) -> bool:
        """``True`` once every configured setting has stagnated past its
        threshold (``kill_cnt > patience_ticks``).

        Always ``False`` when ``thresholds`` is empty (globally disabled).
        A setting with ``patience_ticks=N`` fires after ``N+1`` consecutive
        stagnant ticks of that setting.
        """
        if not self.thresholds:
            return False
        return all(self.kill_counts[s] > self.thresholds[s] for s in self.thresholds)


def tick_settings(epoch: int, active_settings: list[str], config: ExperimentConfig) -> list[str]:
    """The settings an epoch evaluates: those whose cadence divides it, where
    a setting ``s`` runs when ``epoch % (epochs_per_eval × multiplier[s]) == 0``;
    empty on an epoch that is no tick at all.

    Named apart from `run_eval_tick` so a process that scores its share of
    the tick and records nothing asks the same question.
    """
    epochs_per_eval = config.train.epochs_per_eval
    if epoch % epochs_per_eval != 0:
        return []
    return [
        s
        for s in active_settings
        if epoch % (epochs_per_eval * config.train.eval_multiplier.get(s, 1)) == 0
    ]


@final
@dataclass(slots=True, frozen=True)
class EvalTickOutcome:
    """What one eval tick reports back to the seed's training.

    ``ran`` separates a tick that evaluated from one the per-setting
    schedule skipped: a skipped tick has no ``eval_sec`` to record, and a
    zero folded into the distribution would understate every eval.
    """

    ran: bool
    stop: bool
    """Early stopping fired; the caller should break out of its epoch loop."""
    eval_sec: float
    """Wall time inside the evaluator, 0.0 on a tick that did not run."""
    snapshot: Snapshot | None = None
    """The tick's CPU snapshot of the model and optimizer, for the caller to
    fold its own state into a resume point; ``None`` where checkpointing is
    off or the tick did not run."""


def run_eval_tick(
    *,
    epoch: int,
    loss: float,
    seed: int,
    active_settings: list[str],
    config: ExperimentConfig,
    evaluator: Callable[[list[str]], dict[str, dict[str, tuple[float, float, float]]]],
    run_loggers: dict[str, dict[str, RunLogger]],
    best_valids_per_setting: dict[str, float],
    stopper: _EarlyStopper,
    ckpt_saver: CheckpointSaver,
    ckpt_modules: dict[str, nn.Module | None],
    history_file: IO[str],
    tracker: Tracker | None,
    epoch_sec: float,
    seed_start: float,
    heartbeat: Heartbeat,
    lr: float | None = None,
) -> EvalTickOutcome:
    """One eval tick: evaluate, log, write history, checkpoint, advance stopper.

    The driver-specific scoring code is the ``evaluator`` callback;
    everything else — eval-tick filtering by ``eval_multiplier``,
    ``run_loggers`` accumulation, history-TSV row format, banner log line,
    The tracker's metric names, per-setting best-checkpoint save, stopper
    advance — lives here.

    Returns ``True`` when early stopping fires; the caller should
    ``break`` out of its epoch loop. Returns ``False`` otherwise,
    including the case where no setting was scheduled this tick.

    Args:
        epoch: 1-based index of the tick interval that just closed, the
            epoch itself at one eval an epoch (`epoch_position`).
        loss: training loss for this epoch (logged + recorded only).
        seed: surfaced to checkpoint metadata.
        active_settings: settings the run evaluates against (subset of
            ``ExperimentConfig.eval_settings``, possibly filtered by
            data availability).
        config: read for ``epochs_per_eval``, ``eval_multiplier``,
            ``metric_for(s)``.
        evaluator: ``settings -> {setting: {metric: (train, valid, test)}}``.
            Called once per tick with the settings actually scheduled
            this tick.
        run_loggers: ``{setting: {metric: RunLogger}}`` — per-tick scores
            accumulate here; this helper inserts new ``RunLogger`` keys
            as needed.
        best_valids_per_setting: tracks per-setting best-valid for
            ``maybe_save_best`` saves.
        stopper: gets per-setting ``update`` calls; ``should_stop`` is
            checked at the end.
        ckpt_saver, ckpt_modules: passed to
            `CheckpointSaver.snapshot` / ``maybe_save_recent`` /
            ``maybe_save_best``.
        history_file: opened TSV file (``run\\tepoch\\tloss\\tsetting\\t…``).
        tracker: the seed's tracker or ``None``.
        epoch_sec: wall time of the epoch that just finished, recorded in
            the history row and reported to the tracker. Measured by the caller,
            which is the only scope that sees the whole epoch.
        seed_start: ``time.monotonic()`` at the start of this seed, so the
            row can carry elapsed-since-seed-start without the caller
            subtracting it at every call.
    """
    settings_this_tick = tick_settings(epoch, active_settings, config)
    position = epoch_position(epoch, config.train.evals_per_epoch)
    if not settings_this_tick:
        return EvalTickOutcome(ran=False, stop=False, eval_sec=0.0)

    eval_started = time.monotonic()
    all_results = evaluator(settings_this_tick)
    # The evaluator reduces to Python floats, so the device is synchronized
    # by the time it returns and this is the eval's own wall time.
    eval_sec = time.monotonic() - eval_started

    # A setting's primary metric drives its early stopper and its best
    # checkpoint, so a setting that does not emit it has no signal for either.
    # Which metrics a setting emits is a property of its negative layout, not
    # of the metric name: the per-positive-bank layout (HeaRT, citation2)
    # ranks within each bank and so emits neither AUC, AP, nor the
    # shared-pool Hits@K_global. Reading a default here instead would hand the
    # stopper a constant, which stagnates on its own and stops the run for a
    # reason that never happened.
    for setting in settings_this_tick:
        primary = config.metric_for(setting)
        if primary not in all_results.get(setting, {}):
            raise ValueError(
                f"eval setting {setting!r} does not emit metric {primary!r}, so it has no "
                f"early-stop or best-checkpoint signal. Emitted: "
                f"{sorted(all_results.get(setting, {}))}. Set metric: auto, or a metric this "
                f"setting emits."
            )

    # --- History TSV: one row per (setting, metric) ---
    # Time columns ride on every row of the tick, denormalized on purpose:
    # a row is then self-contained, and "where did the run's time go" is a
    # question the structured record answers on its own -- which is the
    # point of reading progress from the records rather than from the log's
    # prose.
    elapsed_sec = time.monotonic() - seed_start
    for setting, metric_dict in all_results.items():
        for key, (train, valid, test) in metric_dict.items():
            if key not in run_loggers[setting]:
                run_loggers[setting][key] = RunLogger(lower_is_better=metric_lower_is_better(key))
            run_loggers[setting][key].add((train, valid, test), position)
            best_valid, best_test = run_loggers[setting][key].best_so_far()
            history_file.write(
                "\t".join(
                    [
                        str(position),
                        stored_number(loss),
                        setting,
                        key,
                        *map(
                            stored_number,
                            (train, valid, test, best_valid, best_test),
                        ),
                        *map(stored_number, (epoch_sec, eval_sec, elapsed_sec)),
                    ]
                )
                + "\n"
            )
    history_file.flush()

    # Advanced before the banner rather than with the checkpoint saves, so
    # the count the banner prints includes this tick: a counter reported one
    # tick behind reads as a run with more patience left than it has.
    for setting in settings_this_tick:
        stopper.update(setting, all_results[setting][config.metric_for(setting)][1])

    # --- Banner log line ---
    log_parts = [f"Epoch {format_epoch(position)} | Loss {loss:.4f}"]
    if lr is not None:
        log_parts.append(f"LR {lr:.2e}")
    log_parts.append(f"{epoch_sec:.1f}s +{eval_sec:.1f}s eval")
    for setting in settings_this_tick:
        primary = config.metric_for(setting)
        _, valid, test = all_results[setting][primary]
        best_valid, best_test = run_loggers[setting][primary].best_so_far()
        part = (
            f"{setting} {primary} v={valid:.4f} t={test:.4f} bv={best_valid:.4f} bt={best_test:.4f}"
        )
        # How close this setting is to ending the run, which is otherwise
        # readable only by eyeballing v against bv tick after tick -- and a
        # run that peaked long ago is spending its remaining hours on a
        # model that is no longer improving.
        if setting in stopper.thresholds:
            part += f" stag={stopper.kill_counts[setting]}/{stopper.thresholds[setting]}"
        log_parts.append(part)
    left = hours_left(
        position=position,
        last_epoch=config.train.last_epoch(),
        epoch_sec=epoch_sec,
        eval_sec=eval_sec,
        evals_per_epoch=config.train.evals_per_epoch,
        epochs_per_eval=config.train.epochs_per_eval,
    )
    log_parts.append(f"left={left:.1f}h")
    logger.info("  " + " | ".join(log_parts))
    if settings_this_tick:
        setting = settings_this_tick[0]
        primary = config.metric_for(setting)
        best_valid, best_test = run_loggers[setting][primary].best_so_far()
        heartbeat.tick(
            epoch=position,
            last_epoch=config.train.last_epoch(),
            epoch_sec=epoch_sec,
            eval_sec=eval_sec,
            setting=setting,
            metric=primary,
            valid=all_results[setting][primary][1],
            best_valid=best_valid,
            best_test=best_test,
            stagnant=stopper.kill_counts[setting] if setting in stopper.thresholds else None,
            patience=stopper.thresholds.get(setting),
            left_hours=left,
        )

    # --- The tracker's metrics ---
    # The time series ride the same step as the metric curves, so a slowdown is read against
    # what the model was doing when it slowed down.
    if tracker is not None:
        named: dict[str, float | None] = {
            "train/loss": loss,
            "train/lr": lr,
            "time/epoch_sec": epoch_sec,
            "time/eval_sec": eval_sec,
        }
        for setting, metric_dict in all_results.items():
            for key, (_, valid, test) in metric_dict.items():
                best_valid, best_test = run_loggers[setting][key].best_so_far()
                named |= {
                    f"{setting}/{key}/valid": valid,
                    f"{setting}/{key}/test": test,
                    f"{setting}/{key}/best_valid": best_valid,
                    f"{setting}/{key}/best_test": best_test,
                }
        tracker.log(
            {name: float(value) for name, value in named.items() if value is not None},
            epoch,
        )

    # --- Checkpointing + per-setting best save ---
    base_meta = {"epoch": epoch, "seed": seed}
    ckpt_snap = ckpt_saver.snapshot(ckpt_modules)
    ckpt_saver.maybe_save_recent(ckpt_snap, epoch, metadata=base_meta)
    for setting in settings_this_tick:
        primary = config.metric_for(setting)
        valid = all_results[setting][primary][1]
        if valid > best_valids_per_setting[setting]:
            best_valids_per_setting[setting] = valid
            ckpt_saver.maybe_save_best(
                ckpt_snap,
                setting,
                metadata={
                    **base_meta,
                    "setting": setting,
                    "metric": primary,
                    "valid_score": valid,
                },
            )

    if stopper.should_stop():
        logger.info(f"  Early stopping at epoch {epoch}")
        return EvalTickOutcome(ran=True, stop=True, eval_sec=eval_sec, snapshot=ckpt_snap)
    return EvalTickOutcome(ran=True, stop=False, eval_sec=eval_sec, snapshot=ckpt_snap)
