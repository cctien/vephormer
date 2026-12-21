"""Score a finished run's whole pools at its seed's selected checkpoints.

A per-epoch tick may score a sample of a setting's positives
(`config.DataConfig.tick_positives`), enough to rank the epochs where the
whole pool is sixty training epochs of ball queries. This is where each
sampled setting's own number comes from: every setting the record samples is
scored on its whole pool, at the checkpoint that setting's own validation
selected (``best_<setting>.pt``), and a run that samples nothing has its
HeaRT pool scored where it evaluates one.

The record's config is reloaded, the model
rebuilt as the driver built it -- phases 1 to 4 of `train.run_vephormer`,
which this mirrors, so a phase added there is added here -- and the seed's
selected checkpoint loaded, then the pool scored in parts of `_PART_EDGES`
edges each. A part's logits are persisted under ``<run_dir>/scoring/`` as
soon as it is gathered, so a walltime that
ends the process between parts costs at most one part and a later call
continues from the parts on disk; under a deadline the call returns before a
part that would not fit, saying so. ``plan.json`` beside the parts says how
many each set has, so a watcher reads the pool's progress off the files.

The parts are also how one run is spread over several machines: a call
taking ``shard = (i, n)`` computes the parts at positions ``i mod n`` of the
run's flat part list and leaves the rest to the other shards, which run the
same call concurrently on the same run directory. Shard 0 alone assembles
the sets and writes the record, waiting for the parts it does not own; the
others return ``partial`` once theirs are on disk. A shard that falls out
leaves its parts to a later call of the same shard, as a deadline does.

When the seed is scored the record gains the pools' numbers:
``results.json`` a block per setting under ``pools``, the primary setting's
also as ``full``, and a ``primary`` that is its pool's, tagged
``pool: "full"`` with the tick's primary kept as ``primary_tick``, so the
status tools and the literature table read the number a paper cites and
never the sample's; ``results.tsv`` and ``summary.txt`` the same rows, under
``<setting>_full``; and the run publishes. A run scored on one setting and
sampling another is scored again for the setting it lacks, its earlier
setting kept.
"""

import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Final, Literal

import orjson
import torch
from loguru import logger
from vephormer_workbench.run.cli_common import resolve_config_dict
from vephormer_workbench.run.cluster import Cluster, unwrap_model
from vephormer_workbench.run.run_records import (
    STATS,
    atomic_write_json,
    atomic_write_text,
    fmt_stats,
    pool_skip_requested,
    read_outcome,
    resolve_commit,
    seed_stats,
)
from vephormer_workbench.run.run_results import (
    PoolBlock,
    PoolMetric,
    Primary,
    Results,
    read_results,
    write_results,
)
from torch import Tensor, nn

from vephormer.link_prediction.checkpointing import CHECKPOINT_DIR
from vephormer.link_prediction.config import (
    EvalSettingName,
    ExperimentConfig,
    sampled_settings,
)
from vephormer.link_prediction.data import (
    load_dataset,
    load_heart_negatives,
    move_valid_into_training,
    prepare_graph,
    recent_positives,
    slice_training,
)
from vephormer.link_prediction.evaluate import metrics_from_scores
from vephormer.link_prediction.feature_cache import FeatureCache
from vephormer.link_prediction.features.precompute import FeaturePrecompute
from vephormer.link_prediction.tokenize import TokenFeatures
from vephormer.link_prediction.train import (
    _ball_model,
    _build_adj_csr,
    _build_model,
    _chunked_forward,
    _compute_feature_bundle,
    _context_plans,
    _context_tables,
    _eval_graph_state,
    _EvalGraphs,
    _make_feature_fn,
    _make_neg_sampler,
    _place_features,
    _release_compute_workspace,
    _resolve_active_settings,
    _resolve_device,
    _resolve_eval_edges,
    _SharedDraws,
    _test_precompute,
    _valid_precompute,
)
from vephormer.site import Site
from vephormer.train_common import init_seed
from vephormer.two_hop import TwoHopPlacement

_PART_EDGES: Final = 2_000_000
"""Edges scored between two persisted parts: a few minutes of forward on a
node at ogbl-ddi's token count, the most a walltime's end can cost."""

_DEADLINE_MARGIN_SEC: Final = 120.0
"""What a part's estimate is padded by against the deadline, for the gather
and the write after the forward."""

_SCORE_QUERY_CHUNK: Final = 10_000_000
"""Queries per call of the feature pass over the pool, where the record sets
no smaller ``model.max_query_chunk``. The pool is hundreds of millions of
edges and the pass's per-edge intermediates scale with the call -- 135M at
once died of OOM on a 40 GB card in the endpoint-power corrections -- while
a graph whose tick is sampled is a dense small one, where the propagation
each call repeats costs seconds; on a large graph the same chunking would
multiply a pass of hours (`config.VephormerConfig.max_query_chunk`)."""

_SCORING_DIR: Final = "scoring"
_WAIT_POLL_SEC: Final = 30.0
"""How often shard 0 looks for a part another shard is computing."""


def _pool_name(setting: str) -> str:
    """The ``test_on`` name of a setting's pool rows in ``results.tsv``, the
    setting at the whole pool beside the tick's sampled rows."""
    return f"{setting}_full"


def _set_name(setting: str, part: str) -> str:
    """A part file's stem: HeaRT's four sets keep their bare names, which the
    records before a second setting was scored carry."""
    return part if setting == "heart" else f"{setting}_{part}"


def _metrics_file(setting: str) -> str:
    return "metrics.json" if setting == "heart" else f"metrics_{setting}.json"


def _settings_to_score(config: ExperimentConfig) -> list[EvalSettingName]:
    """Every setting the record ticks on a sample, in the record's order, and
    HeaRT alone where nothing is sampled and it is evaluated.

    Raises:
        ValueError: the run samples nothing and evaluates no HeaRT setting.
    """
    sampled = sampled_settings(config)
    if sampled:
        return sampled
    if "heart" in config.eval_settings:
        return ["heart"]
    raise ValueError("the run samples no setting and evaluates no HeaRT pool; nothing to score.")


ScoreOutcome = Literal["done", "suspended", "partial"]

_SetMiss = Literal["deadline", "missing", "skipped"]


def parse_shard(text: str) -> tuple[int, int]:
    """``"i/n"`` as ``(i, n)`` with ``0 <= i < n``.

    Raises:
        ValueError: any other spelling.
    """
    index_text, sep, count_text = text.partition("/")
    if sep != "/" or not index_text.isdigit() or not count_text.isdigit():
        raise ValueError(f"a shard is spelled i/n with 0 <= i < n, got {text!r}.")
    index, count = int(index_text), int(count_text)
    if not 0 <= index < count:
        raise ValueError(f"a shard is spelled i/n with 0 <= i < n, got {text!r}.")
    return index, count


def _scored_settings(scoring_dir: Path) -> set[str]:
    """The settings the run's marker names as already scored, empty where no
    marker sits there.

    A record scored before a second setting was sampled names no settings and
    holds HeaRT's, so an absent list reads as ``["heart"]`` rather than as
    nothing scored. The one reader of the marker, so what a chain is told is
    owed and what the scorer then does cannot disagree.
    """
    done_path = scoring_dir / "done.json"
    if not done_path.is_file():
        return set()
    return set(orjson.loads(done_path.read_bytes()).get("settings", ["heart"]))


def settings_owed(run_dir: Path) -> list[EvalSettingName]:
    """Every sampled setting whose whole pool this run has not scored yet, in
    the record's order; empty where the run owes nothing.

    This is the question a chain asks of a run it did not just train: a job
    that finds a setting here continues the pool with ``--score``, and one
    that finds none exits at once. `score_run` reads the same marker through
    the same helper, so what a link is told is owed and what the scorer then
    does cannot disagree.

    Sampled settings alone, never the HeaRT fallback `_settings_to_score`
    keeps for an explicit ``--score``: a run that samples nothing had its
    pools read by its own ticks, so queueing a job to score them would
    spend a walltime recomputing what the record holds. Asking for that pass
    stays something a person spells out.

    A run a person asked to leave its pool (`run_records.request_skip_pool`)
    owes nothing either, to the automatic paths.

    A run with no finished seed owes nothing, there being no selected
    checkpoint to score, and neither does one that kept no best checkpoint --
    the two cases `train._score_pools` skips, answered the same way here so a
    chain cannot queue work the scorer would refuse.

    Raises:
        ValueError: ``run_dir`` holds no ``config.json``, so it names no run.
        pydantic.ValidationError: the record's config is not the current
            schema, as an older record's is not. A chain never meets
            this, its links running the commit the record cites, but a caller
            sweeping arbitrary records does, and it decides what an
            unreadable record means rather than being handed an empty list
            that reads as "owes nothing".
    """
    record = run_dir / "config.json"
    if not record.is_file():
        raise ValueError(f"{run_dir} holds no config.json; it names no run.")
    config = ExperimentConfig(**resolve_config_dict([record], []))
    checkpoint = config.train.checkpoint
    if not checkpoint.enabled or not checkpoint.save_best:
        return []
    outcome = read_outcome(run_dir)
    if outcome is None or outcome.seed.status != "finished":
        return []
    if pool_skip_requested(run_dir):
        return []
    scored = _scored_settings(run_dir / _SCORING_DIR)
    return [setting for setting in sampled_settings(config) if setting not in scored]


def score_run(
    run_dir: Path,
    *,
    site: Site,
    publish: bool,
    feature_cache: FeatureCache | None,
    cluster: Cluster,
    deadline: float | None = None,
    shard: tuple[int, int] = (0, 1),
    honour_skip: bool = False,
    two_hop_placement: TwoHopPlacement = "exact",
) -> ScoreOutcome:
    """Score the run at ``run_dir``; ``suspended`` where the deadline ended the
    call between parts, ``partial`` where this shard's parts are on disk and
    shard 0 assembles the record, and ``done`` once the record carries the
    pool's numbers, at once on a run already scored.

    ``site``, ``publish`` and ``feature_cache`` are as `train.run_vephormer` takes
    them, required for the same reasons; ``deadline`` is the Unix time this
    process must be gone by; ``shard`` is this call's ``(index, count)`` of
    the concurrent calls sharing the run; ``honour_skip`` ends the call between
    parts, as a deadline does, once a person asks the run to leave its pool
    (`run_records.request_skip_pool`), which the automatic pool phase asks and
    an explicit ``--score`` does not. ``two_hop_placement`` places the rows of ``M^2``
    as `two_hop.TwoHopPlacement` says, changing no value.

    Every process of ``cluster`` makes the call, and every branch it takes on
    the files under ``run_dir`` is the main process's reading of them,
    broadcast, so the processes meet the same collectives in the same order.

    Raises:
        ValueError: the run samples no setting and evaluates no HeaRT pool,
            its seed did not finish, or the shard is out of range.
        FileNotFoundError: the seed's selected checkpoint is missing.
    """
    shard_index, shard_count = shard
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard {shard_index} of {shard_count} is out of range.")
    config = ExperimentConfig(**resolve_config_dict([run_dir / "config.json"], []))
    scoring_dir = run_dir / _SCORING_DIR
    done_path = scoring_dir / "done.json"
    scored_before, settings = cluster.from_main_call(lambda: _pending(run_dir, config))
    if not settings:
        logger.info(f"{run_dir} is scored already; nothing to do.")
        return "done"

    log_id = logger.add(run_dir / "log.txt", level="DEBUG") if cluster.is_main else None
    shard_note = f" as shard {shard_index}/{shard_count}" if shard_count > 1 else ""
    try:
        logger.info(
            f"Scoring {run_dir}{shard_note}: the whole {', '.join(settings)} pool(s) at the "
            f"seed's own best checkpoint"
        )
        # Eager, every HeaRT positive, and the pool's pass in bounded calls: the
        # three fields the scorer overrides in the record's own config.
        query_chunk = min(config.model.max_query_chunk or _SCORE_QUERY_CHUNK, _SCORE_QUERY_CHUNK)
        config = config.model_copy(
            update={
                "compile": False,
                "model": config.model.model_copy(update={"max_query_chunk": query_chunk}),
                "data": config.data.model_copy(update={"tick_positives": {}}),
            }
        )
        vephormer_cfg = config.model.ball_view()
        device = _resolve_device(config, cluster)
        init_seed(config.train.seed)
        with cluster.main_first():
            data = load_dataset(
                config.data.dataset_name,
                data_dir=config.data.data_dir,
                edge_year_min=config.data.edge_year_min,
                artifacts=site.artifacts,
                heterophilic_protocol=config.data.heterophilic_protocol,
                heterophilic_split_seed=config.data.heterophilic_split_seed,
                seed=config.train.seed,
            )
        active = _resolve_active_settings(config, data)
        if any(setting not in active for setting in settings):
            raise ValueError(
                f"{config.data.dataset_name} has no negatives for {settings}; active: {active}."
            )
        heart_valid_neg, heart_test_neg = (
            load_heart_negatives(
                config.data.dataset_name, data_dir=config.data.data_dir, artifacts=site.artifacts
            )
            if "heart" in settings
            else (None, None)
        )
        fraction = config.data.valid_train_fraction
        data, heart_valid_neg = (
            (data, heart_valid_neg)
            if fraction is None
            else move_valid_into_training(data, heart_valid_neg, fraction)
        )
        data = (
            data
            if config.data.train_slice is None
            else slice_training(data, config.data.train_slice)
        )
        data = (
            data
            if config.data.train_positives_from is None
            else recent_positives(data, config.data.train_positives_from)
        )
        train_edge_index_ud = prepare_graph(data)
        eval_edges = _resolve_eval_edges(data, settings, heart_valid_neg, heart_test_neg, {})
        adj_csr = _build_adj_csr(train_edge_index_ud, data.num_nodes)
        pre = FeaturePrecompute(
            adj_csr,
            data.num_nodes,
            densify_adj=vephormer_cfg.densify_adj,
            dense_threshold_bytes=vephormer_cfg.dense_threshold_bytes,
        )
        # The test sets read the test graph (``data.test_graph``) as the
        # driver's tick does: their features from its precompute, and the
        # ball swapped onto it while they are scored.
        test_pre = _test_precompute(config, vephormer_cfg, data, train_edge_index_ud, pre)
        valid_pre = _valid_precompute(vephormer_cfg, data, pre)
        context_plans = _context_plans(vephormer_cfg)
        n_train_pos = data.train_pos.size(0)
        feat_fn = _make_feature_fn(pre, vephormer_cfg, feature_cache, cluster)
        test_feat_fn = (
            feat_fn
            if test_pre is pre
            else _make_feature_fn(test_pre, vephormer_cfg, feature_cache, cluster)
        )
        valid_feat_fn = (
            feat_fn
            if valid_pre is pre
            else _make_feature_fn(valid_pre, vephormer_cfg, feature_cache, cluster)
        )
        sample_neg = _make_neg_sampler(
            train_edge_index_ud, data.num_nodes, cluster, config.train.train_neg_walk_fraction
        )
        bundle = _compute_feature_bundle(
            config=config,
            vephormer_cfg=vephormer_cfg,
            data=data,
            eval_edges=eval_edges,
            feat_fn=feat_fn,
            valid_feat_fn=valid_feat_fn,
            test_feat_fn=test_feat_fn,
            sample_neg=sample_neg,
            draws=_SharedDraws(feature_cache, pre, cluster),
            n_train_pos=n_train_pos,
        )
        free_post = _release_compute_workspace(device)
        _place_features(
            bundle=bundle,
            vephormer_cfg=vephormer_cfg,
            config=config,
            device=device,
            eval_edges=eval_edges,
            n_train_pos=n_train_pos,
            free_post=free_post,
        )
        with cluster.main_first() if feature_cache is not None else nullcontext():
            context_tables = _context_tables(
                vephormer_cfg, pre, data.num_nodes, context_plans, feature_cache
            )
            test_graph_state = _eval_graph_state(
                vephormer_cfg, data, pre, test_pre, data.test_rows, context_plans, feature_cache
            )
            valid_graph_state = _eval_graph_state(
                vephormer_cfg, data, pre, valid_pre, data.valid_rows, context_plans, feature_cache
            )
        model = _build_model(
            context_tables=context_tables,
            vephormer_cfg=vephormer_cfg,
            config=config,
            data=data,
            bundle=bundle,
            pre=pre,
            device=device,
            cluster=cluster,
            feature_cache=feature_cache,
            two_hop_placement=two_hop_placement,
        )
        ball = _ball_model(model)
        graphs = (
            _EvalGraphs.on_device(ball, valid_graph_state, test_graph_state, device)
            if ball is not None and (test_graph_state is not None or valid_graph_state is not None)
            else None
        )
        autocast_dtype = torch.bfloat16 if config.train.eval_autocast_bf16 else None
        # Every setting's four sets, the pools' rows: HeaRT's under the bare
        # names its earlier records carry, another setting's under its own.
        sets: list[tuple[str, str, TokenFeatures]] = []
        for setting in settings:
            pack = bundle.eval_features[setting]
            sets.extend(
                (setting, _set_name(setting, part), feats)
                for part, feats in (
                    ("valid_pos", pack.valid_pos_feats),
                    ("valid_neg", pack.valid_neg_feats),
                    ("test_pos", pack.test_pos_feats),
                    ("test_neg", pack.test_neg_feats),
                )
            )

        # The run's parts as one flat list, dealt round-robin to the shards so
        # every shard carries the same load whatever the sets' sizes.
        parts = [
            (name, index)
            for _, name, feats in sets
            for index in range(_part_count(feats.batch_size))
        ]
        owned = {
            part for position, part in enumerate(parts) if position % shard_count == shard_index
        }
        assembles = shard_index == 0
        # Per setting, the seed's pool metrics.
        pooled: dict[str, dict] = {}
        run_scoring = scoring_dir
        todo = cluster.from_main_object(
            [
                setting
                for setting in settings
                if not (run_scoring / _metrics_file(setting)).is_file()
            ]
        )
        for setting in settings:
            if cluster.is_main and setting not in todo:
                pooled[setting] = orjson.loads((run_scoring / _metrics_file(setting)).read_bytes())
        if cluster.is_main and todo:
            run_scoring.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                run_scoring / "plan.json",
                {
                    "parts": {
                        name: _part_count(feats.batch_size)
                        for setting, name, feats in sets
                        if setting in todo
                    }
                },
            )
        for setting in todo:
            pack = bundle.eval_features[setting]
            epoch = _load_selected_checkpoint(model, run_dir, setting)
            logger.info(f"  Seed {config.train.seed}: best-{setting} checkpoint of epoch {epoch}")
            own_sets = [(name, feats) for s, name, feats in sets if s == setting]
            logits: dict[str, Tensor] = {}
            for name, feats in own_sets:
                if graphs is not None:
                    graphs.ball.set_graph(
                        graphs.test if name.endswith(("test_pos", "test_neg")) else graphs.valid
                    )
                scored = _score_set(
                    model,
                    feats,
                    run_scoring,
                    name,
                    device=device,
                    chunk_size=config.train.eval_batch_size,
                    autocast_dtype=autocast_dtype,
                    cluster=cluster,
                    deadline=deadline,
                    owned={index for set_name, index in owned if set_name == name},
                    wait=assembles,
                    skip_requested=(lambda: pool_skip_requested(run_dir))
                    if honour_skip
                    else (lambda: False),
                )
                if scored in ("deadline", "skipped"):
                    return "suspended"
                if scored == "missing":
                    # Owed by another shard; this shard's parts of the
                    # later sets are still its to compute.
                    continue
                logits[name] = scored
            if not assembles or len(logits) < len(own_sets):
                # This shard's parts of the run are on disk; shard 0
                # assembles the run, and only shard 0, so no two writers
                # meet on it.
                del logits
                continue
            n_valid, n_test = pack.valid_pos_edges.size(0), pack.test_pos_edges.size(0)
            valid_neg = logits[_set_name(setting, "valid_neg")]
            test_neg = logits[_set_name(setting, "test_neg")]
            metrics = metrics_from_scores(
                logits[_set_name(setting, "valid_pos")],
                logits[_set_name(setting, "test_pos")],
                valid_neg.view(n_valid, -1) if pack.neg_3d else valid_neg.flatten(),
                test_neg.view(n_test, -1) if pack.neg_3d else test_neg.flatten(),
                neg_3d=pack.neg_3d,
            )
            del logits
            pooled[setting] = {
                "selected_by": setting,
                "epoch": epoch,
                "metrics": {key: list(value) for key, value in metrics.items()},
            }
            # Every process has read the parts back before they go.
            cluster.barrier()
            if cluster.is_main:
                atomic_write_json(run_scoring / _metrics_file(setting), pooled[setting])
                for name, _ in own_sets:
                    for part in run_scoring.glob(f"{name}.part*.pt"):
                        part.unlink()
            primary = config.metric_for(setting)
            logger.info(
                f"  Seed {config.train.seed}: {setting} pool {primary} "
                f"valid={metrics[primary][1]:.4f} test={metrics[primary][2]:.4f} at epoch {epoch}"
            )
        if graphs is not None:
            graphs.ball.set_graph(graphs.train)
        cluster.barrier()
        if not assembles:
            logger.info(
                f"  Shard {shard_index}/{shard_count} has its parts on disk; shard 0 assembles."
            )
            return "partial"
        if cluster.is_main:
            for setting in settings:
                _update_record(run_dir, config, pooled[setting], setting)
            atomic_write_json(
                done_path,
                {
                    "settings": sorted(scored_before | set(settings)),
                    "commit_hash": resolve_commit().hash,
                },
            )
            if publish:
                try:
                    site.publish(Path(config.output_dir))
                except Exception as error:  # noqa: BLE001 -- the record is on disk; say how to finish
                    logger.warning(f"publishing failed ({error}); the record is on disk.")
        return "done"
    finally:
        if log_id is not None:
            logger.remove(log_id)


def _pending(run_dir: Path, config: ExperimentConfig) -> tuple[set[str], list[EvalSettingName]]:
    """The settings the marker names as scored, and the settings still to score, empty where
    nothing is owed.

    Raises:
        ValueError: settings are owed and the run has no outcome record, or its seed did not
            finish.
    """
    scored_before = _scored_settings(run_dir / _SCORING_DIR)
    settings = [setting for setting in _settings_to_score(config) if setting not in scored_before]
    if not settings:
        return scored_before, []
    outcome = read_outcome(run_dir)
    if outcome is None:
        raise ValueError(f"{run_dir} holds no outcome.json; whether its seed finished is unknown.")
    if outcome.seed.status != "finished":
        raise ValueError(f"{run_dir}'s seed is {outcome.seed.status}; there is nothing to score.")
    return scored_before, settings


def _load_selected_checkpoint(model: nn.Module, run_dir: Path, setting: str) -> int:
    """Load the seed's ``best_<setting>.pt`` into the model on every process, and return the
    epoch it was saved at.

    Raises:
        FileNotFoundError: the checkpoint is missing.
    """
    path = run_dir / CHECKPOINT_DIR / f"best_{setting}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; the seed has no selected checkpoint to score.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    incompatible = unwrap_model(model).load_state_dict(payload["states"]["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"{path} does not fit the rebuilt model: {incompatible}")
    return int(payload["metadata"]["epoch"])


def _part_count(n_edges: int) -> int:
    return max(1, -(-n_edges // _PART_EDGES))


def _score_set(
    model: nn.Module,
    feats: TokenFeatures,
    out_dir: Path,
    name: str,
    *,
    device: torch.device,
    chunk_size: int,
    autocast_dtype: torch.dtype | None,
    cluster: Cluster,
    deadline: float | None,
    owned: set[int],
    wait: bool,
    skip_requested: Callable[[], bool],
) -> Tensor | _SetMiss:
    """The logits of one edge set, in the order of its rows and on ``device``:
    the parts in ``owned`` computed and persisted where they are not on disk
    yet, then every part read back. ``deadline`` where the deadline leaves no
    room for the next owned part, or ends a wait; ``missing`` where a part
    another shard owns is not on disk and ``wait`` is off. With ``wait`` on
    the call polls for such a part, since the shard computing it runs beside
    this one. ``skipped`` where ``skip_requested`` answers yes before a part.

    Every process holds the whole result: a part is sharded across the
    processes and gathered, as the eval tick's sets are, and a persisted
    part is read by each. The main process alone writes.
    """
    n = feats.batch_size
    bounds = [(lo, min(lo + _PART_EDGES, n)) for lo in range(0, n, _PART_EDGES)]
    paths = [out_dir / f"{name}.part{index:04d}.pt" for index in range(len(bounds))]
    last_part_sec = 0.0
    model.eval()
    for index, (lo, hi) in enumerate(bounds):
        path = paths[index]
        if index not in owned or cluster.from_main_object(path.is_file()):
            continue
        if cluster.from_main_object(skip_requested()):
            logger.info(
                f"  Ending the scoring before {name} part {index + 1}/{len(bounds)}: asked to."
            )
            return "skipped"
        if deadline is not None:
            no_room = time.time() + last_part_sec + _DEADLINE_MARGIN_SEC > deadline
            if cluster.from_main_object(no_room):
                logger.info(
                    f"  Suspending the scoring before {name} part {index + 1}/{len(bounds)}: "
                    f"the last part took {last_part_sec:.0f} s and the deadline is closer. "
                    "Run `train-link --score` again to continue."
                )
                return "deadline"
        started = time.monotonic()
        part = feats[lo:hi]
        shard_lo, shard_hi = cluster.shard(hi - lo)
        with torch.no_grad():
            local = (
                _chunked_forward(model, part[shard_lo:shard_hi], device, chunk_size, autocast_dtype)
                if shard_hi > shard_lo
                else torch.empty(0, device=device)
            )
        gathered = cluster.all_gather_rows(local, hi - lo)
        last_part_sec = time.monotonic() - started
        if cluster.is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".pt.tmp")
            torch.save(gathered.cpu(), tmp)
            tmp.rename(path)
        logger.info(
            f"  {name}: part {index + 1}/{len(bounds)} ({hi - lo:,} edges) in {last_part_sec:.0f} s"
        )
        del gathered
    while True:
        missing = cluster.from_main_object([p.name for p in paths if not p.is_file()])
        if not missing:
            break
        if not wait:
            return "missing"
        if deadline is not None and cluster.from_main_object(
            time.time() + _WAIT_POLL_SEC + _DEADLINE_MARGIN_SEC > deadline
        ):
            logger.info(
                f"  Suspending: {len(missing)} part(s) of {name} still owed by another shard."
            )
            return "deadline"
        logger.info(f"  Waiting for {len(missing)} part(s) of {name} from the other shards.")
        time.sleep(_WAIT_POLL_SEC)
    return torch.cat([torch.load(path, map_location=device) for path in paths])


def _update_record(run_dir: Path, config: ExperimentConfig, scored: dict, setting: str) -> None:
    """Write one setting's pool numbers into ``results.json``, ``results.tsv``
    and ``summary.txt``, replacing what an earlier scoring of that setting
    wrote and leaving another setting's. The block sits under
    ``pools[setting]``; where the setting is the record's primary one it is
    also ``full``, and ``primary`` becomes the pool's."""
    selected_by = setting
    pool = _pool_name(setting)
    results = read_results(run_dir)
    if results is None:
        raise RuntimeError(f"{run_dir} holds no results.json for the pool's numbers to join.")
    metrics = {
        metric: {
            "valid": [float(values[1])],
            "test": [float(values[2])],
            **seed_stats([float(values[2])]),
        }
        for metric, values in sorted(scored["metrics"].items())
    }
    epochs = [int(scored["epoch"])]
    primary_metric = config.metric_for(setting)
    block = PoolBlock(
        setting=setting,
        pool="full",
        selected_by=selected_by,
        epochs=epochs,
        commit_hash=resolve_commit().hash,
        metrics={metric: PoolMetric.model_validate(values) for metric, values in metrics.items()},
    )
    update: dict = {"pools": {**(results.pools or {}), setting: block}}
    tick_primary = results.primary_tick or results.primary
    if tick_primary is not None and tick_primary.setting == setting:
        update |= {
            "full": block,
            "primary_tick": tick_primary,
            "primary": Primary(
                setting=setting,
                metric=primary_metric,
                pool="full",
                **{stat: metrics[primary_metric][stat] for stat in STATS},
            ),
        }
    write_results(run_dir, Results(**{**dict(results), **update}))

    tsv_path = run_dir / "results.tsv"
    rows = [line for line in tsv_path.read_text().splitlines() if line.split("\t")[1:2] != [pool]]
    for metric, stats in metrics.items():
        rows.append(
            "\t".join(
                [f"best-{selected_by}", pool, metric]
                + [f"{stats[stat]:.6f}" for stat in STATS]
                + [f"{value:.6f}" for value in stats["test"]]
            )
        )
    atomic_write_text(tsv_path, "\n".join(rows) + "\n")

    summary_path = run_dir / "summary.txt"
    header = f"=== best-{selected_by}, test_on={pool} ==="
    text = summary_path.read_text()
    if header in text:
        # Replace this setting's section and keep whatever follows it.
        start = text.index(header)
        rest = text[start + len(header) :]
        following = rest.find("\n=== ")
        text = text[:start].rstrip("\n") + "\n" + (rest[following + 1 :] if following >= 0 else "")
    note = (
        f"the whole {setting} pool at the seed's best-{selected_by} epoch, {epochs[0]}; "
        f"the {selected_by} rows above are the tick's"
    )
    lines = ["", header, note]
    lines.extend(f"{metric}: {fmt_stats(metrics[metric])}" for metric in metrics)
    atomic_write_text(summary_path, text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    logger.info(
        f"{setting} pool {primary_metric}: {metrics[primary_metric]['test'][0]:.4f}, written "
        f"into {run_dir}"
    )
