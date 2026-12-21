"""CLI for Vephormer link-prediction experiments.

Vephormer is the only model in this project, so this entrypoint builds an
`ExperimentConfig` from a YAML file (plus OmegaConf-style dot
overrides) and calls `run_vephormer` directly — there is no
multi-model dispatcher.

Usage::

    train-link --config configs/lp/vephormer/vephormer_pubmed.yaml
    train-link --config configs/lp/vephormer/vephormer_pubmed.yaml model.dropout=0.2
    train-link --config recipes/planetoid.yaml --config arms/walk_only.yaml train.lr=0.01
    train-link --config configs/lp/vephormer/vephormer_ogbl_ppa.yaml --gpus 4
"""

import faulthandler
import signal
import sys
from collections.abc import Sequence
from itertools import chain
from pathlib import Path

import cyclopts
from loguru import logger
from vephormer_workbench.run.cli_common import (
    bounded_exit,
    bounded_teardown,
    resolve_config_dict,
)
from vephormer_workbench.run.cluster import Cluster, relaunch, world_size_from_env

from vephormer.link_prediction.config import ExperimentConfig, read_config
from vephormer.link_prediction.feature_cache import FeatureCache, feature_cache_directory
from vephormer.link_prediction.score import parse_shard, score_run
from vephormer.link_prediction.train import run_vephormer
from vephormer.site import Site, current_site
from vephormer.two_hop import TwoHopPlacement

app = cyclopts.App(name="train-link", help="Vephormer link prediction training and evaluation")


@app.default
def main(
    config: Sequence[Path] = (),
    *overrides: str,
    publish: bool = True,
    score_pool: bool = True,
    feature_cache: bool = True,
    feature_remote: bool = True,
    gpus: int = 1,
    resume: Path | None = None,
    deadline: float | None = None,
    run_dir_file: Path | None = None,
    score: Path | None = None,
    score_shard: str | None = None,
    prepare_seeds: str | None = None,
    close: bool = False,
    two_hop_placement: TwoHopPlacement = "exact",
) -> None:
    """Run a Vephormer link prediction experiment.

    Args:
        config: Path to a YAML configuration file. Repeatable: layers merge left to
            right, so a shared recipe can carry what a group of arms have in
            common and each arm's own file only what makes it that arm.
        overrides: OmegaConf-style overrides, e.g. ``model.dropout=0.3`` or
            ``train.lr=0.01``.
        publish: Hand each finished seed's record to the checkout's site as the seed closes
            (`site.Site.publish`). On by default, so a result is durable without anyone
            remembering to make it so; ``--no-publish`` keeps a run local. A no-op
            where the checkout defines no site.
        score_pool: Score each sampled setting's whole pool at the seed's selected
            checkpoints once training closes, so the record carries the number a paper
            cites rather than the tick's sample. On by default, for the reason
            ``publish`` is: a step remembered after a run of days is a step a record
            goes without. A no-op where no setting is sampled, where the run suspended,
            and under ``--no-score-pool``; it never fails the run, and the log names
            ``train-link --score <run_dir>`` where it did not finish.
        feature_cache: Memoize every feature pass under ``<data_dir>/feature_cache/<dataset>``
            and read it back on the next run of the same graph and inventory. On
            by default: a hit is bitwise the value a miss computes, and on a large
            graph the passes are hours, ogbl-ppa's four of them a working day.
            ``--no-feature-cache`` computes and stores nothing.
        feature_remote: Ask the site's store behind the feature cache on a local miss and
            push to it what this run computes (`site.Site.feature_tier`), so a
            pass paid on one machine is not paid again on another. On by default
            and a no-op where the site has none;
            ``--no-feature-remote`` keeps the cache to this machine's disk.
        gpus: Train on this many GPUs of this host at once, one process each, data-parallel
            over the queries: every process takes an equal share of a step's
            ``train.batch_size`` rows, so the count changes how the run executes and not
            what it computes (``vephormer_workbench.run.cluster`` carries the rest). The
            command re-executes itself under ``accelerate launch``; the record is the
            first process's.
        resume: Continue a suspended or killed run in its own directory, from the
            resume point its seed in flight last wrote (``checkpoints/resume.pt``)
            and under its own ``config.json``, so no config layer or override is taken
            beside it. The checkout must be at the commit the record cites.
        deadline: Unix time in seconds by which this process must be gone. After every
            eval tick the driver estimates the next epoch from the last ones and, where
            that would run past the deadline, writes the resume point, marks the seed
            ``suspended`` in ``outcome.json`` and returns; a scheduler's walltime is
            what this is for, with the caller leaving a margin for the teardown.
        run_dir_file: Write the run directory's path into this file as soon as it
            exists, so a job script that is started again for the same job can find
            what to ``--resume``.
        score: Score a finished run's whole HeaRT pool at its seed's selected
            checkpoint and write the pool's numbers into its record
            (`score.score_run`), instead of training; takes the run's own
            config.json, so no ``--config`` or override, and honours
            ``--deadline`` between parts.
        prepare_seeds: ``0,1,2``: fill the feature cache and train nothing -- the bundle,
            the tables, the rows of ``M^2`` and each named seed's training negatives,
            computed, stored and pushed to the remote tier -- for a machine that
            computes what other machines will train on. Point ``output_dir`` at scratch:
            the run directory it leaves holds a config and a log and no record.
        close: With ``--resume``, close the run's last seed at its resume point instead of
            continuing it: the seed is capped at that epoch (``train.stop_epoch``), trains
            nothing, and finishes at its best checkpoint, its pool scored and the record
            published as any finished seed's. The one continuation that may run at a
            commit other than the record's, since it trains no step; ``config.json`` names
            the closing commit under ``closed``.
        two_hop_placement: Where the rows of ``M^2`` live (`two_hop.TwoHopPlacement`):
            ``exact``, the default, moves rows built or read into the host file onto the
            device once their exact size fits there, which an upper bound decided before
            the build can deny several times over; ``bound`` decides by that bound alone;
            ``device`` moves them wherever their exact size leaves a fixed reserve free.
            How the run executes rather than what it computes, so not part of the config.
        score_shard: ``i/n``: this process group's share of the run's parts
            under ``--score``, where ``n`` groups score one run at once on
            separate machines; shard 0 writes the record.
    """
    if score is not None and (config or overrides or resume is not None):
        raise ValueError(
            "--score takes the run's own config.json; pass no --config, override or --resume."
        )
    if score_shard is not None and score is None:
        raise ValueError("--score-shard goes with --score <run_dir>.")
    shard = (0, 1) if score_shard is None else parse_shard(score_shard)
    if prepare_seeds is not None and (score is not None or resume is not None):
        raise ValueError("--prepare-seeds goes with --config, not with --score or --resume.")
    seeds = None if prepare_seeds is None else tuple(int(seed) for seed in prepare_seeds.split(","))
    if close and resume is None:
        raise ValueError("--close goes with --resume <run_dir>.")
    if resume is not None and (config or overrides):
        raise ValueError("--resume takes the run's own config.json; pass no --config or override.")
    if resume is None and score is None and not config:
        raise ValueError("pass at least one --config, --resume <run_dir> or --score <run_dir>.")
    launched = world_size_from_env()
    if gpus > 1 and launched == 1:
        relaunch(
            gpus,
            __spec__.name,
            _process_args(
                config,
                overrides,
                publish,
                score_pool,
                feature_cache,
                feature_remote,
                resume=resume,
                deadline=deadline,
                run_dir_file=run_dir_file,
                score=score,
                shard=shard,
                prepare_seeds=prepare_seeds,
                close=close,
                two_hop_placement=two_hop_placement,
            ),
        )
    if gpus > 1 and launched != gpus:
        raise ValueError(f"--gpus {gpus} inside a launch of {launched} processes.")
    cluster = Cluster.detect()
    # Every Python thread's stack to stderr on SIGUSR1, so a process that has
    # stopped moving can be asked where it is -- a process in a
    # container without ptrace cannot be attached to.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # And on a fatal signal -- a segfault, an abort -- where the process can say
    # nothing else before it dies.
    faulthandler.enable(all_threads=True)
    # The sink belongs to the entry point: a library function that reset it
    # would take the log format out of whatever called it. One process
    # narrates; the others report only what went wrong, under their number.
    logger.remove()
    if cluster.is_main:
        logger.add(sys.stderr, level="INFO")
    else:
        logger.add(sys.stderr, level="WARNING", format=f"process {cluster.rank} | {{message}}")
    try:
        _run(
            config,
            overrides,
            site=current_site(),
            publish=publish,
            score_pool=score_pool,
            feature_cache=feature_cache,
            feature_remote=feature_remote,
            cluster=cluster,
            resume=resume,
            deadline=deadline,
            run_dir_file=run_dir_file,
            score=score,
            shard=shard,
            prepare_seeds=seeds,
            close=close,
            two_hop_placement=two_hop_placement,
        )
    except BaseException:
        # Say what went wrong here, before anything else: the process group is
        # left alone on the way out, since a shutdown waits on collectives the
        # other processes are still inside, and would hang this process with
        # its traceback unprinted. The launcher tears the rest down.
        logger.exception(f"process {cluster.rank} failed")
        raise
    # The record is complete and published here; a process group's destroy that waits on a
    # gone or wedged peer must not hold the GPUs after it (`bounded_teardown`).
    bounded_teardown(cluster.close)


def _process_args(
    config: Sequence[Path],
    overrides: Sequence[str],
    publish: bool,
    score_pool: bool,
    feature_cache: bool,
    feature_remote: bool,
    *,
    resume: Path | None,
    deadline: float | None,
    run_dir_file: Path | None,
    score: Path | None,
    shard: tuple[int, int],
    prepare_seeds: str | None,
    close: bool,
    two_hop_placement: TwoHopPlacement,
) -> list[str]:
    """The command line each launched process runs: this one without ``--gpus``."""
    return [
        *chain.from_iterable(("--config", str(layer)) for layer in config),
        *(() if publish else ("--no-publish",)),
        *(() if score_pool else ("--no-score-pool",)),
        *(() if feature_cache else ("--no-feature-cache",)),
        *(() if feature_remote else ("--no-feature-remote",)),
        *(() if resume is None else ("--resume", str(resume))),
        *(() if deadline is None else ("--deadline", repr(deadline))),
        *(() if run_dir_file is None else ("--run-dir-file", str(run_dir_file))),
        *(() if score is None else ("--score", str(score))),
        *(() if shard == (0, 1) else ("--score-shard", f"{shard[0]}/{shard[1]}")),
        *(() if prepare_seeds is None else ("--prepare-seeds", prepare_seeds)),
        *(("--close",) if close else ()),
        "--two-hop-placement",
        two_hop_placement,
        *overrides,
    ]


def _run(
    config: Sequence[Path],
    overrides: Sequence[str],
    *,
    site: Site,
    publish: bool,
    score_pool: bool,
    feature_cache: bool,
    feature_remote: bool,
    cluster: Cluster,
    resume: Path | None,
    deadline: float | None,
    run_dir_file: Path | None,
    score: Path | None,
    shard: tuple[int, int],
    prepare_seeds: tuple[int, ...] | None,
    close: bool,
    two_hop_placement: TwoHopPlacement,
) -> None:
    if score is not None:
        scored = ExperimentConfig(**resolve_config_dict([score / "config.json"], []))
        score_run(
            score,
            site=site,
            publish=publish,
            feature_cache=_feature_cache(
                scored, enabled=feature_cache, remote=feature_remote, site=site, cluster=cluster
            ),
            cluster=cluster,
            deadline=deadline,
            shard=shard,
            two_hop_placement=two_hop_placement,
        )
        return
    # A resumed run's config is its own record, read as for any reloaded
    # config.json (`resolve_config_dict`).
    layers = [resume / "config.json"] if resume is not None else list(config)
    experiment_config = read_config(layers, overrides, output_root=site.output_root)
    logger.info(f"Config: {experiment_config.model_dump()}")
    run_vephormer(
        experiment_config,
        site=site,
        publish=publish,
        score_pool=score_pool,
        feature_cache=_feature_cache(
            experiment_config,
            enabled=feature_cache,
            remote=feature_remote,
            site=site,
            cluster=cluster,
        ),
        cluster=cluster,
        resume_dir=resume,
        deadline=deadline,
        run_dir_file=run_dir_file,
        prepare_seeds=prepare_seeds,
        close=close,
        two_hop_placement=two_hop_placement,
    )
    if prepare_seeds is not None:
        return
    # A backstop, not the main path: the driver publishes per seed, and this
    # picks up a seed whose own push failed.
    if publish and cluster.is_main:
        site.publish(Path(experiment_config.output_dir))


def _feature_cache(
    config: ExperimentConfig, *, enabled: bool, remote: bool, site: Site, cluster: Cluster
) -> FeatureCache | None:
    """Under the data directory rather than the run directory: a memo of the
    graph and the inventory serves every run. The remote tier is the
    main process's alone, which computes and fetches first while the rest
    read what it left on disk."""
    if not enabled:
        return None
    return FeatureCache(
        directory=feature_cache_directory(config.data.data_dir, config.data.dataset_name),
        namespace=config.data.dataset_name,
        remote=site.feature_tier() if remote and cluster.is_main else None,
    )


def entry() -> None:
    """The console script: `app`, with the process's exit bounded (`bounded_exit`)."""
    bounded_exit(app)


if __name__ == "__main__":
    entry()
