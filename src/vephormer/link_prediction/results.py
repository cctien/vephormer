"""The run's record on disk: run directory, provenance, and results.

Split out of ``train_helpers``. Everything here is about what a finished run,
one seed, leaves behind — the timestamped directory, the resolved config and the
provenance that makes it self-describing, and the seed's results grid written
into ``results.json`` / ``results.tsv`` / ``summary.txt``, each cell a series of
one, the record's shape for every reader; a statistic over an arm's
seeds is computed from their records.

``config.json`` is directly re-runnable. The rules this implements: save the resolved config with the results, and launch from a
described commit and record it.
"""

import math
from pathlib import Path
from typing import Final

from loguru import logger
from vephormer_workbench.run.device_info import read_system_info
from vephormer_workbench.run.run_directory import RunDirectory, open_run_directory, reopen_run_directory
from vephormer_workbench.run.run_records import (
    STATS,
    RunLogger,
    atomic_write_text,
    fmt_stats,
    format_timing_lines,
    resolve_commit,
    seed_stats,
)
from vephormer_workbench.run.run_results import Oracle, Primary, Results, write_results

from vephormer.link_prediction.config import ExperimentConfig
from vephormer.site import current_site

_MODEL_LABEL: Final = "Vephormer"
"""The model class this pipeline builds, for the run record's header.

Hard-coded per driver as the graph pipeline's is, rather than read from a
config field: which model runs is what the driver does, not something a
config chooses, and a single-valued field naming it was a value no reader
could act on and no config could vary.
"""


def _setup_experiment_dir(
    config: ExperimentConfig,
    run_name: str,
    resume_dir: Path | None,
    *,
    closing: bool,
    run_dir_file: Path | None,
) -> RunDirectory:
    """The run directory under ``config.output_dir``, made with its record
    (`vephormer_workbench.run.run_directory.open_run_directory`), or ``resume_dir`` reopened
    (`vephormer_workbench.run.run_directory.reopen_run_directory`; ``closing`` reopens it
    to close its seed at the resume point, the one continuation another commit
    may run). The machine the run is on goes to its log."""
    opened = (
        open_run_directory(
            config,
            output_root=Path(config.output_dir),
            dataset=config.data.dataset_name,
            run_name=run_name,
            results_root=current_site().results,
            system_info=read_system_info(),
            seed=config.train.seed,
            run_dir_file=run_dir_file,
        )
        if resume_dir is None
        else reopen_run_directory(
            resume_dir,
            run_name=run_name,
            results_root=current_site().results,
            closing=closing,
            run_dir_file=run_dir_file,
        )
    )
    system_info = opened.provenance.system_info
    _gpu = system_info.get("gpu")
    _gpu_desc = (
        f"{_gpu['count']}x {_gpu['name']} ({_gpu['capability']}, {_gpu['total_memory_gib']} GiB)"
        if _gpu
        else "no CUDA GPU"
    )
    logger.info(
        f"System: host={system_info.get('hostname')} | {_gpu_desc} | "
        f"torch={system_info.get('torch')} cuda={system_info.get('cuda')}"
    )
    return opened


def _save_results(
    seed_loggers: dict[str, dict[str, RunLogger]],
    active_settings: list[str],
    config: ExperimentConfig,
    output_dir: Path,
    timing: dict,
) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Build the seed's best_by × test_on results grid and write results.{json,tsv}
    plus summary.txt, as the seed closes. All three output files are written atomically.

    Expects ``seed_loggers`` shaped as ``{setting: {metric: RunLogger}}``. The "best epoch"
    for a given ``best_by`` setting is chosen using ``config.metric_for(best_by)`` on that
    setting's validation curve, and each cell is the test score at it, a series of one.

    Output files (all atomic — ``*.tmp`` then rename):

    - ``results.json``: ``{"primary": ..., "metrics": {...}, "timing": {...}}``
      where ``primary`` captures the headline ``(setting, metric)`` and its score, so
      tools can read "what's the main number" without traversing the full grid.
    - ``results.tsv``: flat long-format table, one row per
      ``(best_by, test_on, metric)``.
    - ``summary.txt``: human-readable, with a header identifying the model,
      dataset, seed, commit, primary metric value, and timing, followed by the
      full grid breakdown.
    """
    final_results: dict[str, dict[str, dict[str, list[float]]]] = {
        f"best-{best_by}": {test_on: {} for test_on in active_settings}
        for best_by in active_settings
    }
    tsv_rows: list[list[str]] = [["best_by", "test_on", "metric", *STATS, "run_0"]]
    grid_summaries: dict[tuple[str, str], list[tuple[str, dict[str, float]]]] = {}

    for best_by in active_settings:
        # The "best epoch" is selected against the best_by setting's own
        # primary metric (resolved via config.metric_for, possibly differing
        # across settings — e.g. ppa picks Hits@100_global for benchmark and
        # MRR for heart).
        best_by_metric = config.metric_for(best_by)
        best_by_logger = seed_loggers.get(best_by, {}).get(best_by_metric)
        if best_by_logger is None or not best_by_logger.epochs:
            # A gated setting can finish training without a single eval
            # tick (eval_multiplier x epochs_per_eval > epochs). Its
            # best-epoch rows are undefined; skip them rather than
            # KeyError at the seed's close and lose the whole run's results.
            logger.warning(
                f"Skipping best-{best_by} rows: setting {best_by!r} logged no eval ticks "
                f"(check eval_multiplier x epochs_per_eval against train.epochs)."
            )
            continue
        for test_on in active_settings:
            cell_metrics: list[tuple[str, dict[str, float]]] = []
            for key, test_on_logger in seed_loggers[test_on].items():
                if not test_on_logger.epochs:
                    continue
                # Align on EPOCH, not tick index: under per-setting
                # eval_multiplier cadences the same tick index means
                # different epochs in different series.
                score = test_on_logger.test_at_epoch(best_by_logger.best_valid_epoch())
                if math.isnan(score):
                    continue
                final_results[f"best-{best_by}"][test_on][key] = [score]
                stats = seed_stats([score])
                cell_metrics.append((key, stats))
                logger.info(f"[best-{best_by}, test_on={test_on}] {key}: {score:.4f}")
                tsv_rows.append(
                    [f"best-{best_by}", test_on, key]
                    + [f"{stats[k]:.6f}" for k in STATS]
                    + [f"{score:.6f}"]
                )
            grid_summaries[(best_by, test_on)] = cell_metrics

    # "Primary" headline: prefer the "heart" diagonal cell if present, else
    # the last aggregated setting's diagonal. Restricted to settings that
    # actually produced grid cells — a setting skipped above (no eval
    # ticks) must not be consulted here, or the headline lookup would
    # re-raise the KeyError the skip exists to prevent.
    aggregated = [s for s in active_settings if (s, s) in grid_summaries]
    primary_dict: dict | None = None
    if aggregated:
        primary_setting = "heart" if "heart" in aggregated else aggregated[-1]
        primary_metric = config.metric_for(primary_setting)
        primary_cell = grid_summaries[(primary_setting, primary_setting)]
        primary_entry = next((m for m in primary_cell if m[0] == primary_metric), None)
        if primary_entry is not None:
            # A sampled setting's ticks scored a fixed draw of its positives
            # rather than the split (`config.DataConfig.tick_positives`), so
            # the headline says which pool it is: a reader comparing it with a
            # published number otherwise cannot tell, and the two differ.
            sampled = config.data.tick_positives.get(primary_setting)
            primary_dict = {
                "setting": primary_setting,
                "metric": primary_entry[0],
                **primary_entry[1],
                **({} if sampled is None else {"pool": "sample", "tick_positives": sampled}),
            }

    # The oracle reading beside the protocol's: the primary metric's test at
    # its own best epoch (``RunLogger.best_test_any``). A split whose
    # validation and test disagree is visible only in the gap between the
    # two, so both are kept and the summary names which is which.
    oracle_dict: dict | None = None
    if primary_dict is not None:
        primary_logger = seed_loggers[primary_dict["setting"]][primary_dict["metric"]]
        if primary_logger.epochs:
            oracle_score, oracle_epoch = primary_logger.best_test_any()
            oracle_dict = {
                "setting": primary_dict["setting"],
                "metric": primary_dict["metric"],
                **seed_stats([oracle_score]),
                "per_run": [oracle_score],
                "epochs": [oracle_epoch],
            }

    write_results(
        output_dir,
        Results(
            primary=None if primary_dict is None else Primary.model_validate(primary_dict),
            oracle=None if oracle_dict is None else Oracle.model_validate(oracle_dict),
            metrics=final_results,
            timing=timing,
            system=read_system_info(),
        ),
    )

    atomic_write_text(
        output_dir / "results.tsv",
        "".join("\t".join(row) + "\n" for row in tsv_rows),
    )

    timestamp_str = output_dir.name
    commit = resolve_commit()
    header_lines = [
        f"Model:     {_MODEL_LABEL}",
        f"Dataset:   {config.data.dataset_name}",
        f"Seed:      {config.train.seed}",
        f"Settings:  {', '.join(active_settings)}",
        f"Commit:    {commit.hash}" + (f" ({commit.caveat})" if commit.caveat else ""),
        f"Timestamp: {timestamp_str}",
    ]
    if primary_dict is not None:
        header_lines.append(
            f"Primary:   {primary_dict['metric']} @ {primary_dict['setting']} = "
            f"{fmt_stats(primary_dict)}"
        )
    if oracle_dict is not None:
        header_lines.append(
            f"Oracle:    {oracle_dict['metric']} @ {oracle_dict['setting']} = "
            f"{fmt_stats(oracle_dict)} (test at its own best epoch "
            f"{oracle_dict['epochs']}; a diagnostic, not the protocol)"
        )
    header_lines.extend(format_timing_lines(timing))

    body_lines: list[str] = []
    for best_by in active_settings:
        for test_on in active_settings:
            body_lines.append(f"\n=== best-{best_by}, test_on={test_on} ===")
            cell = grid_summaries.get((best_by, test_on))
            if cell is None:
                body_lines.append("(no cell: best-by setting logged no eval ticks)")
                continue
            for key, stats in cell:
                body_lines.append(f"{key}: {fmt_stats(stats)}")

    atomic_write_text(
        output_dir / "summary.txt",
        "\n".join(header_lines) + "\n" + "\n".join(body_lines) + "\n",
    )

    return final_results
