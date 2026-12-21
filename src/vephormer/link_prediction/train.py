"""Vephormer training and evaluation.

Per-batch features are three tensors (phi_u, phi_v, phi_e) rather than one
concatenated phi(u, v), and standardization runs per token class, with
separate buffers for the V- and E-token feature vectors.
"""

import atexit
import gc
import hashlib
import math
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO, Final, Protocol, assert_never, final

import numpy as np
import psutil
import torch
import torch.nn.attention.varlen
import torch.nn.functional as F
from vephormer_layers.guards.allocator import choose_allocator_segments
from vephormer_layers.guards.launcher import choose_kernel_launcher
from jaxtyping import Float
from loguru import logger
from vephormer_workbench.run.cluster import Cluster, unwrap_model
from vephormer_workbench.run.run_directory import open_history, past_deadline, record_close
from vephormer_workbench.run.run_records import (
    OUTCOME_FILE,
    Heartbeat,
    PhaseTimer,
    RunLogger,
    RunOutcome,
    RunProvenance,
    format_timing_lines,
    make_timing,
    new_outcome,
    read_outcome,
    read_stop_request,
    record_setup_failure,
    record_stop,
    write_outcome,
)
from vephormer_workbench.run.site import Tracker
from torch import Tensor, nn
from torch.utils.data import DataLoader, Sampler, TensorDataset
from torch_geometric.utils import add_self_loops, negative_sampling, to_undirected

from vephormer.endpoint_pass import plan_query_cells
from vephormer.link_prediction.adjacency_loss import (
    CELL_CHUNK,
    adjacency_bce_backward,
    query_edge_cells,
)
from vephormer.link_prediction.checkpointing import (
    CHECKPOINT_DIR,
    CheckpointSaver,
    Snapshot,
    load_resume_state,
    snapshot_states_cpu,
)
from vephormer.link_prediction.config import (
    BallExtent,
    ContextTokenSetName,
    ExperimentConfig,
    TrainConfig,
    TrainLossName,
    TrainNegResampleName,
    VephormerConfig,
)
from vephormer.link_prediction.context_tables import (
    TablePlan,
    plan_table_corrections,
    undirected_edge_index,
)
from vephormer.link_prediction.data import (
    LinkPredictionData,
    RecordRows,
    load_dataset,
    load_heart_negatives,
    move_valid_into_training,
    prepare_graph,
    recent_positives,
    slice_training,
    train_and_valid_edges,
)
from vephormer.link_prediction.evaluate import bce_losses_from_logits, metrics_from_scores
from vephormer.link_prediction.feature_cache import (
    FeatureCache,
    FeatureSet,
    PoolRows,
    cached_draw,
    cached_feature_sets,
    cached_query_rows,
    cached_token_features,
    query_rows_key,
)
from vephormer.link_prediction.features import (
    Canonical,
    FeaturePrecompute,
    collect_kernel_timings,
    compute_propagated_attributes,
)
from vephormer.link_prediction.features.spec import TOKEN_CLASSES, FeaturesConfig, TokenClass
from vephormer.link_prediction.results import (
    _save_results,
    _setup_experiment_dir,
)
from vephormer.link_prediction.tokenize import (
    TokenFeatures,
    check_katz_radius,
    compute_token_features,
)
from vephormer.link_prediction.train_helpers import (
    EvalTickOutcome,
    _EarlyStopper,
    epoch_position,
    format_epoch,
    resolve_early_stop,
    run_eval_tick,
    tick_settings,
)
from vephormer.model import VephormerTransformer
from vephormer.pair_head import InnerProductPairHead
from vephormer.probe_factors import plan_sketch_cells
from vephormer.schema import EdgeLiftTerm
from vephormer.site import Site
from vephormer.subgraph_cells import plan_local_cells
from vephormer.subgraph_transformer import (
    HeldQueryRows,
    SubgraphVephormer,
    edge_history_state,
    queries_of_keys,
    query_keys,
    record_state,
)
from vephormer.train_common import _autocast_ctx, init_seed, make_lr_lambda
from vephormer.two_hop import RemoteStores, TwoHopPlacement

_PHASE_FEATURE_BUNDLE: Final = "feature_bundle"
_PHASE_TRAIN_NEG: Final = "train_neg_features"
_PHASE_CONTEXT_TABLE: Final = "context_table"
"""The V-cell table's own phase.

Its own rather than folded into ``model_build``, because it runs the chunked
endpoint kernels a third time -- once for the bundle, once here, once for the
seeds' negative draw -- and those passes cost what the vertex count they
propagate over costs. Inside ``model_build`` that time reads as construction
and compilation, which on ogbl-ppa understates the kernels by 110 minutes.
"""
"""The two phases that call propagation kernels, named once.

A kernel total is a breakdown of the phase it was spent in, so the prefix
under ``timing.feature_kernels`` and the key under ``timing.phases`` have to
be the same string: named apart, the two measurements read as unrelated and
a reader adding one to the other is adding the same seconds twice.
"""

_CPU = torch.device("cpu")


def loader_rows_per_positive(train: TrainConfig) -> int:
    """One epoch's loader rows a training positive: itself and its
    ``train.negatives_per_positive`` negatives."""
    return 1 + train.negatives_per_positive


@final
@dataclass(slots=True, frozen=True)
class _EvalEdges:
    """The edge tensors one eval setting scores against.

    Built once by `_resolve_eval_edges` and consumed three times —
    to enter the feature bundle, to key the bundle's output back into an
    `_EvalPack`, and to size the ``feature_storage="auto"``
    estimate. Keeping the negatives in both layouts is deliberate:
    ``*_neg_flat`` is the ``(N, 2)`` form the feature kernels take, while
    ``*_neg_raw`` retains the original shape, whose ``numel() // 2`` is
    what the byte estimate must count (a ``(num_pos, K, 2)`` per-positive
    bank would be undercounted ~K-fold by ``size(0)``).
    """

    valid_pos: Tensor
    test_pos: Tensor
    valid_neg_flat: Tensor
    test_neg_flat: Tensor
    valid_neg_raw: Tensor
    test_neg_raw: Tensor
    neg_3d: bool
    pools: dict[str, PoolRows]
    """The whole set each sampled one is rows of, by the field's name; a set
    taken whole has no entry."""


@final
@dataclass(slots=True)
class _EvalPack:
    """Precomputed features plus edge references for one eval setting."""

    valid_pos_feats: TokenFeatures
    test_pos_feats: TokenFeatures
    valid_neg_feats: TokenFeatures
    test_neg_feats: TokenFeatures
    valid_pos_edges: Tensor
    test_pos_edges: Tensor
    neg_3d: bool

    def to(self, device: torch.device) -> _EvalPack:
        """Move the four feature tensors; edge references stay put."""
        return _EvalPack(
            self.valid_pos_feats.to(device),
            self.test_pos_feats.to(device),
            self.valid_neg_feats.to(device),
            self.test_neg_feats.to(device),
            self.valid_pos_edges,
            self.test_pos_edges,
            self.neg_3d,
        )


@final
@dataclass(slots=True)
class _FeatureBundle:
    """Everything the seed reads that was computed before it opens.

    Mutable on purpose: `_place_features` rebinds the feature fields
    to device-resident copies, and dropping the old bindings is what
    releases the Phase-1 CPU storage.
    """

    eval_features: dict[str, _EvalPack]
    train_pos_feats: TokenFeatures
    train_pos_labels: Tensor
    neg_pool_feats: TokenFeatures | None
    v_buffers: tuple[Tensor, Tensor, Tensor]
    e_buffers: tuple[Tensor, Tensor, Tensor]
    standardize_edges: Tensor | None
    """The standardization sample's queries and whether each is a training
    edge, for the cells the model evaluates per batch rather than from a
    table; ``None`` where standardization is off."""
    standardize_is_edge: Tensor | None


@final
@dataclass(slots=True, frozen=True)
class _SeedOutcome:
    """What the seed hands back to the driver."""

    run_loggers: dict[str, dict[str, RunLogger]]
    epochs_run: int
    diverged_at: int | None
    """The epoch whose training loss was not finite, where the seed stopped
    on one; ``None`` for a seed that ran to its stop."""
    suspended_at: int | None
    """The epoch after which the seed stopped for the deadline, its resume
    point written; ``None`` for a seed that ran to its stop."""
    stopped_on_request: tuple[int, int] | None
    """``(epoch, requested)`` where a `StopRequest` closed the seed: the epoch it
    stopped at, a finished seed capped there, and the epoch the request named."""
    last_loss: float | None
    """The last finite mean training loss, ``None`` before the first epoch."""
    ckpt_snapshot_sec: float
    ckpt_async_sec: float
    neg_feature_sec: float
    """Wall time this seed spent computing training-negative features, over
    every draw it made: one before the epoch loop under ``per_seed``, one
    per epoch under ``per_epoch``, one per refresh under ``per_epoch_pool``.
    Paid inside the seed and so inside ``wall_total_sec``, which is why an
    epoch average that does not subtract it is not an epoch."""
    epoch_secs: tuple[float, ...]
    """Per-epoch wall time, negative draw included."""
    eval_secs: tuple[float, ...]
    """Per-tick wall time inside the evaluator."""
    draw_kernel_secs: dict[str, float]
    """Propagation-kernel wall time of this seed's negative draws, keyed as
    the driver's own collection is; summed into the run's totals rather
    than replacing them."""


def _log_seed_memory(tag: str, device: torch.device) -> None:
    """Log host RSS (and GPU peak-allocated) at a seed boundary.

    RSS is the process's resident physical RAM — the figure the kernel
    OOM-killer acts on. One ``/proc`` read plus a counter query, called only
    at seed start/end, so the cost is unmeasurable next to a seed of
    training. A climb from the seed's start to its end is the signature of a
    host-memory leak; a flat trace rules one out.
    """
    rss = psutil.Process().memory_info().rss / 1024**3
    if device.type == "cuda":
        gpu = torch.cuda.max_memory_allocated(device) / 1024**3
        logger.info(f"[mem] {tag}: host RSS {rss:.2f} GiB | GPU peak {gpu:.2f} GiB")
    else:
        logger.info(f"[mem] {tag}: host RSS {rss:.2f} GiB")


def _build_adj_csr(
    train_edge_index_ud: Tensor,
    num_nodes: int,
) -> Tensor:
    values = torch.ones(train_edge_index_ud.size(1), dtype=torch.float32)
    adj = torch.sparse_coo_tensor(
        train_edge_index_ud,
        values,
        (num_nodes, num_nodes),
    ).coalesce()
    return adj.to_sparse_csr()


def _chunked_forward(
    model: nn.Module,
    feats: TokenFeatures,
    device: torch.device,
    chunk_size: int,
    autocast_dtype: torch.dtype | None = None,
) -> Tensor:
    """Chunked Vephormer forward pass; logits stay on ``device``.

    Eval-time inference may be called on many edges (e.g., HeaRT's 500
    negatives per positive); chunking caps peak GPU memory at
    ``chunk_size`` edges per forward.

    ``autocast_dtype`` (typically ``torch.bfloat16``) opts the model
    forward into mixed precision. Logits are cast back to fp32 so the
    metric computation in ``evaluate.py`` sees the same dtype regardless
    of the autocast setting.

    Left on ``device`` so the ranking metrics run there too. The sort and
    searchsorted behind them are the eval tick's second cost after the
    forward itself, and they are far cheaper on GPU: at ogbl-ppa's
    ``benchmark`` scale (3.24M positives against a 3.0M shared pool) one
    ``metrics_from_scores`` call measured 1404 ms on CPU against 8.9 ms on
    a 4090. What it costs is one fp32 scalar per scored edge resident at
    once -- 38 MB across a ``benchmark`` tick, 400 MB across a HeaRT one,
    against a forward pass that already holds far more.
    """

    def forward(start: int, end: int) -> Tensor:
        with _autocast_ctx(autocast_dtype):
            logits = model(
                feats.phi_u[start:end].to(device),
                feats.phi_v[start:end].to(device),
                feats.phi_e[start:end].to(device),
                feats.edges[start:end].to(device),
                feats.is_edge[start:end].to(device),
            )
        return logits.float()

    # A chunk's memory goes with its queries' balls, not with their count, so
    # one chunk of hubs can exceed what thousands before it fit in. The chunk
    # is halved for the rest of the call rather than the pass lost: a query's
    # logit does not depend on what it is batched with.
    n_edges = feats.batch_size
    parts: list[Tensor] = []
    start, size = 0, chunk_size
    while start < n_edges:
        end = min(start + size, n_edges)
        try:
            parts.append(forward(start, end))
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            size = max(size // 2, 1)
            torch.cuda.empty_cache()
            logger.warning(
                f"Out of memory scoring {end - start:,} edges at once; chunks of {size:,}"
            )
            continue
        start = end
    return torch.cat(parts) if parts else torch.empty(0, device=device)


class _HoldsGraph(Protocol):
    """What `_EvalGraphs` swaps: the ball model's graph buffers, as
    ``SubgraphVephormer.graph_state`` and ``set_graph`` spell them."""

    def graph_state(self) -> dict[str, Tensor | None]: ...
    def set_graph(self, state: dict[str, Tensor | None]) -> None: ...


@final
@dataclass(frozen=True)
class _EvalGraphs:
    """The graphs an eval tick reads besides the one training reads: under
    ``data.test_graph: train+valid`` the test sets read the training rows
    with the validation edges added, and under ``data.train_slice`` the
    validation sets read every training row where training reads the rows
    before the slice. The ball is put back on ``train`` afterwards.
    """

    ball: _HoldsGraph
    train: dict[str, Tensor | None]
    valid: dict[str, Tensor | None]
    test: dict[str, Tensor | None]

    @staticmethod
    def on_device(
        ball: SubgraphVephormer,
        valid: dict[str, Tensor | None] | None,
        test: dict[str, Tensor | None] | None,
        device: torch.device,
    ) -> _EvalGraphs:
        """The graphs moved to the device once, ``None`` standing for the
        training graph: the ball keeps what it built for a graph while the
        same tensors come back, so a state moved anew at every swap would
        rebuild the rows of ``M^2`` twice a setting, every tick."""
        train = ball.graph_state()

        def placed(state: dict[str, Tensor | None] | None) -> dict[str, Tensor | None]:
            if state is None:
                return train
            return {
                name: None if value is None else value.to(device) for name, value in state.items()
            }

        return _EvalGraphs(ball, train, placed(valid), placed(test))


def _evaluate(
    model: nn.Module,
    eval_features: dict[str, _EvalPack],
    settings: list[str],
    device: torch.device,
    chunk_size: int,
    autocast_dtype: torch.dtype | None,
    cluster: Cluster,
    graphs: _EvalGraphs | None,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Run the model on every active eval setting and return the metrics
    dict in the shape that ``run_eval_tick`` expects.

    ``autocast_dtype`` propagates into every ``_chunked_forward`` call;
    typically ``torch.bfloat16`` when ``eval_autocast_bf16=True``.

    Each process scores its shard of every edge set and the logits are
    gathered, so every process holds the whole set and computes the same
    metrics; a collective per edge set, which is what makes the call one
    every process must make together.

    ``graphs`` is the ball model's pair of graphs where the test sets read a
    different one from the validation sets, and ``None`` where every set
    reads the graph the model holds -- the three-token model, whose graph
    enters through the features alone, or a run whose test graph is the
    training graph.
    """
    model.eval()
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    with torch.no_grad():

        def score(feats: TokenFeatures) -> Tensor:
            lo, hi = cluster.shard(feats.batch_size)
            local = (
                _chunked_forward(model, feats[lo:hi], device, chunk_size, autocast_dtype)
                if hi > lo
                else torch.empty(0, device=device)
            )
            logits = cluster.all_gather_rows(local, feats.batch_size)
            # A ranking metric computed over a non-finite logit still prints,
            # and lands in the record as a score.
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError(
                    f"{int((~torch.isfinite(logits)).sum()):,} of {logits.numel():,} evaluation "
                    "logits are non-finite: the model's inputs on this graph are inconsistent, "
                    "or its parameters have diverged."
                )
            return logits

        for setting in settings:
            pack = eval_features[setting]
            if graphs is not None:
                graphs.ball.set_graph(graphs.valid)
            valid_pos_logits = score(pack.valid_pos_feats)
            valid_neg_logits = score(pack.valid_neg_feats)
            if graphs is not None:
                graphs.ball.set_graph(graphs.test)
            test_pos_logits = score(pack.test_pos_feats)
            test_neg_logits = score(pack.test_neg_feats)
            if pack.neg_3d:
                neg_val_pred = valid_neg_logits.view(pack.valid_pos_edges.size(0), -1)
                neg_test_pred = test_neg_logits.view(pack.test_pos_edges.size(0), -1)
            else:
                neg_val_pred = valid_neg_logits.flatten()
                neg_test_pred = test_neg_logits.flatten()
            out[setting] = metrics_from_scores(
                valid_pos_logits,
                test_pos_logits,
                neg_val_pred,
                neg_test_pred,
                neg_3d=pack.neg_3d,
            )
            # BCE on the held-out logits. Piggybacks on the forward
            # passes already done above — no extra model invocations.
            out[setting]["loss"] = bce_losses_from_logits(
                valid_pos_logits, valid_neg_logits, test_pos_logits, test_neg_logits
            )
    if graphs is not None:
        graphs.ball.set_graph(graphs.train)
    return out


def _compute_class_buffers(
    stat_feats: Tensor, blocks: list[tuple[str, int, str]]
) -> tuple[Tensor, Tensor, Tensor, list[str]]:
    """Per-block standardization stats for one token class.

    ``blocks`` is the ordered layout ``(label, width, standardize)`` with
    ``standardize`` in {"identity", "zscore", "signed_log1p_zscore"}:
    identity blocks pass through untouched; signed_log1p_zscore blocks
    get signed-log1p (recorded in ``log1p_mask``) before the z-score;
    zscore blocks are z-scored only (their compute path applies log1p
    internally). Layout comes from ``FeaturesConfig.layout``.
    """
    token_width = sum(width for _, width, _ in blocks)
    mean = torch.zeros(token_width)
    std = torch.ones(token_width)
    log1p_mask = torch.zeros(token_width, dtype=torch.float32)
    offset = 0
    summaries: list[str] = []
    for label, width, standardize in blocks:
        cols = slice(offset, offset + width)
        offset += width
        if width == 0:
            summaries.append(f"{label}=empty(0 dim)")
            continue
        block = stat_feats[:, cols]
        if standardize == "identity":
            summaries.append(f"{label}=identity")
            continue
        if standardize == "signed_log1p_zscore":
            block = torch.sign(block) * torch.log1p(block.abs())
            log1p_mask[cols] = 1.0
        mu = block.mean(dim=0)
        sigma = block.std(dim=0).clamp_min(1e-6)
        mean[cols] = mu
        std[cols] = sigma
        summaries.append(
            f"{label}={standardize}[mu=[{mu.min().item():.2f}, {mu.max().item():.2f}], "
            f"sigma=[{sigma.min().item():.2f}, {sigma.max().item():.2f}]]"
        )
    return mean, std, log1p_mask, summaries


def build_standardization_buffers_from_specs(
    feats: TokenFeatures,
    features: FeaturesConfig,
) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """Per-group standardization buffers for the V- and E-class tokens;
    block layout and standardization classes come from the resolved
    `FeaturesConfig`. V-class stats are pooled across both
    endpoints (phi_u and phi_v concatenated)."""
    v_pool = torch.cat([feats.phi_u, feats.phi_v], dim=0)
    v_mean, v_std, v_log1p_mask, v_summary = _compute_class_buffers(v_pool, features.layout("v"))
    e_mean, e_std, e_log1p_mask, e_summary = _compute_class_buffers(
        feats.phi_e, features.layout("e")
    )
    logger.info("V-token per-group standardization: " + "; ".join(v_summary))
    logger.info("E-token per-group standardization: " + "; ".join(e_summary))
    return (v_mean, v_std, v_log1p_mask), (e_mean, e_std, e_log1p_mask)


def _estimate_total_feature_bytes(
    n_train_pos: int,
    n_eval_pos_edges: int,
    eval_neg_tensors: list[Tensor],
    v_token_width: int,
    e_token_width: int,
    *,
    train_neg_resample: TrainNegResampleName,
    train_neg_pool_factor: int,
    negatives_per_positive: int,
) -> int:
    """Conservative upper bound on ``final_storage``-resident tensor bytes.

    Used by ``feature_storage="auto"`` in Phase 3 to decide GPU vs CPU
    placement against the *post-cleanup* free VRAM. Counts everything
    the training loop later allocates on ``final_storage`` — not just
    the Phase-3 bundle: the per-seed/per-epoch training negatives and
    the train loader's concatenated pos+neg dataset ((1 + k) × n_train_pos)
    land there too, with no OOM fallback of their own, so an estimate
    that omitted them could pick "gpu" and then die at seed start.

    ``n_eval_pos_edges`` is the summed positive-edge count across active
    eval settings; ``eval_neg_tensors`` are the corresponding negative
    tensors, counted here (not at the call site) because the edge count
    depends on the layout — see the ``numel() // 2`` comment below.
    """
    total_edges = n_eval_pos_edges
    for neg in eval_neg_tensors:
        # numel() // 2 counts edges for both layouts: (num_pos, K, 2)
        # per-positive negatives (ogbl-citation2: K = 1000, where
        # size(0) would undercount ~1000x) and (num_neg, 2) shared
        # pools alike.
        total_edges += neg.numel() // 2
    # train_pos features are always cached for the run.
    total_edges += n_train_pos
    # train_neg pool features (when ``per_epoch_pool``) are also long-lived;
    # a refresh drops the outgoing pool before drawing the next, so one is
    # resident at a time.
    if train_neg_resample == "per_epoch_pool":
        total_edges += train_neg_pool_factor * n_train_pos
    # Training-loop allocations: the fresh/gathered negatives
    # (k × n_train_pos, freed after the loader is built but resident while
    # the concatenation is assembled) + the loader's cat dataset
    # ((1 + k) × n_train_pos, resident for the epoch).
    loader_rows = (1 + negatives_per_positive) * n_train_pos
    total_edges += negatives_per_positive * n_train_pos + loader_rows
    # Per edge: fp32 features + int64 (B, 2) edges.
    per_edge_bytes = (2 * v_token_width + e_token_width) * 4 + 16
    # fp32 labels on the loader dataset.
    label_bytes = loader_rows * 4
    return total_edges * per_edge_bytes + label_bytes


def _resolve_device(config: ExperimentConfig, cluster: Cluster) -> torch.device:
    """Pick the run device and pin the process-wide CUDA default.

    Under a launch the device is the one the launcher assigned this process
    and the config's index is set aside; its kind still has to agree, since
    a CPU config launched onto GPUs is a mistake rather than a placement.

    Pinning matters beyond tidiness: every bare ``torch.device("cuda")``
    in the feature kernels (``_compute_device`` and friends) resolves to
    the *current* device, so without this a ``device: cuda:1`` config
    would train the model on GPU 1 while computing features on GPU 0.
    Called before ``_setup_experiment_dir`` so ``provenance.json``'s
    system-info block reports the configured GPU too.

    An index-less ``device: cuda`` is resolved to the current device
    first. ``torch.cuda.set_device`` rejects one without an index, so the
    unqualified spelling -- the one anybody writes who does not care which
    GPU -- would otherwise raise here, before the run had done anything.
    `FeaturePrecompute._ensure_cache_device` normalizes for the same
    reason on its own side.

    The allocator's segments are `choose_allocator_segments`'s, read at its
    first allocation, and the launcher of its compiled kernels is
    `choose_kernel_launcher`'s, read when a kernel is first compiled, so
    both are chosen here, before either happens.

    A CUDA config on a box where CUDA is unavailable raises rather than
    falling back to CPU: the silent downgrade turns an unattended
    OGB-scale queue into a days-long CPU run whose only trace is one INFO
    line, and leaves ``config.json`` naming a device the run never used.
    """
    host_accelerator = torch.accelerator.current_accelerator()
    host_type = None if host_accelerator is None else host_accelerator.type
    choose_allocator_segments(host_type)
    choose_kernel_launcher(host_type)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={config.device!r} but CUDA is unavailable on this host. "
            "Set device: cpu to run on CPU deliberately."
        )
    device = torch.device(config.device)
    assigned = cluster.device
    if assigned is not None:
        if assigned.type != device.type:
            raise RuntimeError(
                f"device={config.device!r} but this process was launched onto {assigned}."
            )
        if device != assigned:
            logger.info(f"device: {config.device} superseded by the launcher's {assigned}")
        device = assigned
    # TF32 on matmul/conv: virtually-lossless ~2x speedup on Ampere+. Safe
    # for transformer training; see the torch.set_float32_matmul_precision
    # docs. Set on CPU runs too, so the recorded config states the
    # numerical path that was actually in force.
    torch.set_float32_matmul_precision(config.matmul_precision)
    # ``varlen_attn`` hands a Hopper or Blackwell card to cuDNN's fused
    # attention whenever a segment exceeds 128 tokens, consulting no flag:
    # its private capability predicate is the one seam. cuDNN's attention
    # compiles a plan per problem shape, and the ball's variable-length
    # batches present a new one every step; on an H100 the compilations
    # failed twice in the first epoch at the shipped micro-batch, once for
    # device memory and once with an invalid launch. The flash kernels
    # compile nothing at run time and are what every other card runs.
    torch.nn.attention.varlen._should_use_cudnn = lambda device_index: False  # type: ignore[attr-defined]
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device


def _resolve_active_settings(config: ExperimentConfig, data: LinkPredictionData) -> list[str]:
    """Filter the configured eval settings down to the ones this dataset
    can actually serve."""
    active: list[str] = []
    for setting in config.eval_settings:
        if setting == "benchmark" and data.valid_neg.numel() == 0:
            logger.warning(
                "Skipping 'benchmark' for Vephormer: dataset publishes no evaluation negatives."
            )
            continue
        active.append(setting)
    if not active:
        raise ValueError(f"No valid eval setting (config.eval_settings={config.eval_settings!r}).")
    logger.info(f"Eval settings: {active}")
    return active


_STANDARDIZE_SAMPLE_SEED: Final = 0
"""The seed of the standardization sample's draw: one constant, as the tick
sample's is, so every seed of an arm standardizes by the same statistics
and reads one file for them."""

_TICK_SAMPLE_SEED: Final = 0
"""The seed of a tick sample's draw: one constant, so every seed of an
arm and every process of a run scores the same sample."""


def _tick_sample(n_positives: int, count: int | None) -> Tensor | None:
    """The sorted indices of the positives a tick scores, ``None``
    where the tick scores them all -- no count, or a count the split does
    not reach."""
    if count is None or count >= n_positives:
        return None
    generator = torch.Generator().manual_seed(_TICK_SAMPLE_SEED)
    return torch.randperm(n_positives, generator=generator)[:count].sort().values


def _sampled_split(
    positives: Tensor,
    negatives: Tensor,
    count: int | None,
    *,
    neg_3d: bool,
    setting: str,
    split: str,
) -> tuple[Tensor, Tensor, dict[str, PoolRows]]:
    """One split's positives and negatives as a tick scores them: the sample
    with its own rows of negatives where the negatives are per-positive, the
    sample against the whole shared pool where they are one, and both whole
    where the setting is not sampled; and the pools the sampled sets are rows
    of, keyed ``<split>_pos`` and ``<split>_neg_flat``."""
    sample = _tick_sample(positives.size(0), count)
    if sample is None:
        return positives, negatives, {}
    against = (
        f"each with its {negatives.size(1):,} negatives"
        if neg_3d
        else "ranked against the whole shared pool"
    )
    logger.info(
        f"{setting} tick sample: {sample.numel():,} of {positives.size(0):,} {split} "
        f"positives, {against}"
    )
    pools = {f"{split}_pos": PoolRows(positives, sample)}
    if not neg_3d:
        return positives[sample], negatives, pools
    per_positive = negatives.size(1)
    rows = (sample.unsqueeze(1) * per_positive + torch.arange(per_positive)).flatten()
    pools[f"{split}_neg_flat"] = PoolRows(negatives.reshape(-1, 2), rows)
    return positives[sample], negatives[sample], pools


def _resolve_eval_edges(
    data: LinkPredictionData,
    active_settings: list[str],
    heart_valid_neg: Tensor | None,
    heart_test_neg: Tensor | None,
    tick_positives: dict[str, int],
) -> dict[str, _EvalEdges]:
    """Per-setting positive / negative edge tensors in both layouts.

    ogbl-ppa is the reason ``heart`` and ``benchmark`` can disagree on
    their positives: HeaRT published negatives for a 100K subset, while
    the existing setting scores the full OGB split. ``heart_*_pos_indices``
    carries that subset when the loader found one.

    ``tick_positives`` samples the positives of the settings it names, on top
    of that subset (`config.DataConfig.tick_positives`); a setting it leaves
    out scores every one. A sampled positive keeps its own row of negatives
    where the negatives are per-positive, and the shared pool stays whole
    where they are one pool, since that pool is what a positive is ranked
    against.
    """
    out: dict[str, _EvalEdges] = {}
    if "heart" in active_settings:
        assert heart_valid_neg is not None and heart_test_neg is not None
        if data.heart_valid_pos_indices is not None:
            valid_pos = data.valid_pos[data.heart_valid_pos_indices]
            test_pos = data.test_pos[data.heart_test_pos_indices]
        else:
            valid_pos, test_pos = data.valid_pos, data.test_pos
        if heart_valid_neg.size(0) != valid_pos.size(0) or heart_test_neg.size(0) != test_pos.size(
            0
        ):
            raise ValueError(
                "HeaRT negatives and positives disagree on the count: "
                f"valid {heart_valid_neg.size(0)} against {valid_pos.size(0)}, "
                f"test {heart_test_neg.size(0)} against {test_pos.size(0)}."
            )
        count = tick_positives.get("heart")
        valid_pos, heart_valid_neg, valid_pools = _sampled_split(
            valid_pos, heart_valid_neg, count, neg_3d=True, setting="heart", split="valid"
        )
        test_pos, heart_test_neg, test_pools = _sampled_split(
            test_pos, heart_test_neg, count, neg_3d=True, setting="heart", split="test"
        )
        out["heart"] = _EvalEdges(
            valid_pos=valid_pos,
            test_pos=test_pos,
            valid_neg_flat=heart_valid_neg.reshape(-1, 2),
            test_neg_flat=heart_test_neg.reshape(-1, 2),
            valid_neg_raw=heart_valid_neg,
            test_neg_raw=heart_test_neg,
            neg_3d=True,
            pools=valid_pools | test_pools,
        )
    if "benchmark" in active_settings:
        # ogbl-citation2 ships per-source negative banks, (num_pos, K, 2);
        # every other dataset ships one flat shared pool.
        neg_3d = data.valid_neg.dim() == 3
        count = tick_positives.get("benchmark")
        valid_pos, valid_neg, valid_pools = _sampled_split(
            data.valid_pos, data.valid_neg, count, neg_3d=neg_3d, setting="benchmark", split="valid"
        )
        test_pos, test_neg, test_pools = _sampled_split(
            data.test_pos, data.test_neg, count, neg_3d=neg_3d, setting="benchmark", split="test"
        )
        out["benchmark"] = _EvalEdges(
            valid_pos=valid_pos,
            test_pos=test_pos,
            valid_neg_flat=valid_neg.reshape(-1, 2) if neg_3d else valid_neg,
            test_neg_flat=test_neg.reshape(-1, 2) if neg_3d else test_neg,
            valid_neg_raw=valid_neg,
            test_neg_raw=test_neg,
            neg_3d=neg_3d,
            pools=valid_pools | test_pools,
        )
    return out


class _FeatureFn(Protocol):
    def __call__(self, edges: Tensor, label: str, *, memo: bool) -> TokenFeatures: ...

    def sets(self, sets: Sequence[FeatureSet]) -> list[TokenFeatures]:
        """Every set's features from one pass over those no file holds, memoized a set a file."""
        ...


class _NegSampler(Protocol):
    def __call__(self, n: int, *, broadcast: bool = True, uniform: bool = False) -> Tensor: ...

    def kind(self, base: str) -> str:
        """The memo kind of a draw of ``base``, naming the walk fraction where
        there is one, so a mixed draw never reads a uniform one's file."""
        ...


@final
@dataclass(frozen=True)
class _SharedDraws:
    """The draws every process, every run and every machine must agree on --
    a seed's training negatives, the standardization sample, the candidate
    pool: made on the main process under `cached_draw`, so each is a function
    of its kind, seed and count on this graph, and broadcast."""

    cache: FeatureCache | None
    pre: FeaturePrecompute
    cluster: Cluster

    def edges(self, *, kind: str, seed: int, count: int, draw: Callable[[], Tensor]) -> Tensor:
        return self.cluster.from_main(
            lambda: cached_draw(
                self.cache,
                pre=self.pre,
                provenance={"kind": kind, "seed": seed, "count": count},
                label=f"{kind} (seed {seed}, {count:,})",
                draw=draw,
            )
        )


def _make_feature_fn(
    pre: FeaturePrecompute,
    vephormer_cfg: VephormerConfig,
    cache: FeatureCache | None,
    cluster: Cluster,
) -> _FeatureFn:
    """Bind the per-config feature-compute knobs into one callable.

    Always returns CPU-resident ``TokenFeatures`` — Phase 1 of the
    two-phase placement split. Every call site (the bundle, the per-seed
    negatives, the pool refresh, the standardization sample) goes through
    this so the knobs cannot drift between them, and each names what it is
    computing, which is what the cache logs. Memoized on disk under
    ``cache`` where one is given (`.feature_cache`) and the caller
    says ``memo=True``: the bundle and a per-seed draw repeat across runs of
    one config, where a per-epoch draw and a pool refresh are one-off by
    design and a memo of them is a file nothing reads. ``None`` is the test
    suite's and a notebook's choice.

    A memoized call runs on the main process first, so one process computes
    and writes and the rest read; an unmemoized one runs on every process at
    once, each on its own device.
    """
    return _Featurer(pre, vephormer_cfg, cache, cluster)


@final
@dataclass(frozen=True)
class _Featurer:
    pre: FeaturePrecompute
    vephormer_cfg: VephormerConfig
    cache: FeatureCache | None
    cluster: Cluster

    def _compute(self, edges: Tensor) -> TokenFeatures:
        return compute_token_features(
            edges,
            self.pre,
            self.vephormer_cfg.features,
            feature_compute_path=self.vephormer_cfg.feature_compute_path,
            storage_device=_CPU,
            max_query_chunk=self.vephormer_cfg.max_query_chunk,
            kernel_chunk_size=self.vephormer_cfg.kernel_chunk_size,
            canonical=Canonical(self.vephormer_cfg.canonical),
        )

    def _memoized(
        self, sets: Sequence[FeatureSet], cache: FeatureCache | None
    ) -> list[TokenFeatures]:
        with self.cluster.main_first() if cache is not None else nullcontext():
            return cached_feature_sets(
                cache,
                pre=self.pre,
                sets=sets,
                features=self.vephormer_cfg.features,
                token_classes=TOKEN_CLASSES,
                canonical=Canonical(self.vephormer_cfg.canonical),
                compute=self._compute,
            )

    def __call__(self, edges: Tensor, label: str, *, memo: bool) -> TokenFeatures:
        (only,) = self._memoized([FeatureSet(label, edges, None)], self.cache if memo else None)
        return only

    def sets(self, sets: Sequence[FeatureSet]) -> list[TokenFeatures]:
        return self._memoized(sets, self.cache)


def _random_prefix(n: int, k: int) -> Tensor:
    """``k`` of ``n`` indices drawn without replacement from the global stream."""
    return torch.randperm(n)[:k]


@final
@dataclass(frozen=True)
class _MixedSampler:
    """`_make_neg_sampler`'s draw with the memo kind its walk fraction implies."""

    sample: Callable[..., Tensor]
    walk_fraction: float

    def __call__(self, n: int, *, broadcast: bool = True, uniform: bool = False) -> Tensor:
        return self.sample(n, broadcast=broadcast, uniform=uniform)

    def kind(self, base: str) -> str:
        return base if self.walk_fraction == 0 else f"{base}_walk3_{self.walk_fraction:g}"


@final
class _DistanceThreeWalks:
    """Pairs at distance exactly 3 on a graph: the far ends of three-step
    walks from a uniform non-isolated start, kept where the end shares no
    neighbour with the start and is neither it nor a neighbour of it. Walks
    reach a pair in proportion to its paths of length 3, so the draw leans
    to the pairs a path count scores highest, the hard ones."""

    def __init__(self, edge_index_ud: Tensor, num_nodes: int) -> None:
        import scipy.sparse as sp

        row, col = edge_index_ud.cpu().numpy()
        self.adjacency = sp.csr_matrix(
            (np.ones(row.size, dtype=np.float32), (row, col)), shape=(num_nodes, num_nodes)
        )
        self.adjacency.sum_duplicates()
        self.adjacency.data[:] = 1.0
        self.crow = torch.from_numpy(self.adjacency.indptr.astype(np.int64))
        self.col = torch.from_numpy(self.adjacency.indices.astype(np.int64))
        self.degree = self.crow[1:] - self.crow[:-1]
        self.starts = torch.nonzero(self.degree > 0).flatten()

    def _step(self, at: Tensor) -> Tensor:
        offset = (torch.rand(at.numel()) * self.degree[at]).long()
        return self.col[self.crow[at] + offset]

    def draw(self, n: int) -> Tensor:
        """``n`` pairs, from the global stream."""
        found: list[Tensor] = []
        total = 0
        while total < n:
            start = self.starts[torch.randint(self.starts.numel(), (4 * (n - total) + 64,))]
            end = self._step(self._step(self._step(start)))
            u, w = start.numpy().copy(), end.numpy().copy()
            adjacent = np.asarray(self.adjacency[u, w]).ravel() > 0
            common = np.asarray(self.adjacency[u].multiply(self.adjacency[w]).sum(1)).ravel()
            keep = torch.from_numpy((u != w) & ~adjacent & (common == 0))
            pairs = torch.stack([start[keep], end[keep]], dim=1)
            found.append(pairs)
            total += pairs.size(0)
        return torch.cat(found)[:n]


def _make_neg_sampler(
    train_edge_index_ud: Tensor,
    num_nodes: int,
    cluster: Cluster,
    walk_fraction: float,
) -> _NegSampler:
    """Sampler for training negatives, filtered against the *training* positives.

    Unfiltered sampling would leak labels under the once-per-seed
    feature-cache pipeline.

    Drawn on the main process and broadcast, so every process trains against
    one draw and the feature memo is keyed by one edge set; ``broadcast=False``
    is the draw alone, for a caller already on the main process inside a
    broadcast of its own (`_SharedDraws`).

    Determinism follows the surrounding `init_seed` calls, but *not*
    from ``torch.manual_seed`` alone: PyG's sparse sampler draws its candidate
    indices with Python's ``random.sample`` (``_negative_sampling.py::sample``),
    so seeding only torch leaves this reproducible-looking and is not.
    ``init_seed`` seeds ``random``, ``numpy`` and ``torch`` together, which is
    what makes a run repeat.

    Only training edges are excluded, and repeats are allowed. Both differ from
    the evaluation-negative convention deliberately, each matching the
    reference implementations.

    **Rejects a request it cannot satisfy, up front.** ``negative_sampling``
    is a bounded-retry rejection sampler that returns *fewer* rows than asked
    for once the graph is dense enough — and callers pair the result with an
    ``n``-sized label tensor, so a short draw would otherwise surface as a
    ``TensorDataset`` size-mismatch assertion *after* the per-edge feature
    compute, which at OGB scale is hours in. Checking ``n`` against the number
    of non-edges that exist turns that into an immediate, actionable error.

    Measured: the sampler only falls short when ``n`` exceeds the available
    non-edges, i.e. exactly the case this guard rejects. Across 120
    graph/density/seed combinations at 97–99.5% density, a request of at most
    ``max_non_edges`` was satisfied in full every time (it is allowed to repeat
    a pair, which is what keeps it from running out). So there is deliberately
    no retry loop here — it would be unreachable code. The warning below is
    kept as a cheap tripwire in case a future PyG changes that behaviour.

    Deliberately does **not** de-duplicate, unlike
    `_sample_unrelated_negatives`. That
    asymmetry mirrors the reference implementations: PyG/MPLP draw *evaluation*
    negatives without replacement (a repeat there double-counts in a ranking
    metric) but use plain ``negative_sampling`` for *training* negatives, where
    a repeat is only a mild reweighting of the training signal. Changing it
    would put us out of step with every baseline.
    """
    ei_sl, _ = add_self_loops(train_edge_index_ud, num_nodes=num_nodes)
    n_train_edges = train_edge_index_ud.size(1) // 2
    max_non_edges = num_nodes * (num_nodes - 1) // 2 - n_train_edges

    walks = _DistanceThreeWalks(train_edge_index_ud, num_nodes) if walk_fraction > 0 else None

    def _sample(n: int, *, broadcast: bool = True, uniform: bool = False) -> Tensor:
        if n > max_non_edges:
            raise ValueError(
                f"cannot draw {n} training negatives: {num_nodes} nodes give "
                f"{num_nodes * (num_nodes - 1) // 2} pairs, {n_train_edges} of which are "
                f"training edges, leaving {max_non_edges} non-edges. Lower the negative "
                "count (e.g. train.train_neg_pool_factor) or use a sparser graph."
            )

        def draw() -> Tensor:
            n_walk = 0 if uniform or walks is None else round(walk_fraction * n)
            flat = negative_sampling(ei_sl, num_nodes=num_nodes, num_neg_samples=n - n_walk).t()
            return flat if walks is None or n_walk == 0 else torch.cat([flat, walks.draw(n_walk)])

        out = cluster.from_main(draw) if broadcast else draw()
        if out.size(0) < n:
            # Unreachable with the guard above on today's PyG; see the docstring.
            logger.warning(
                f"training-negative sampler returned {out.size(0)} of {n} requested "
                f"({max_non_edges} non-edges available). Training continues on the short "
                "set, so the positive-to-negative ratio is not what the config specifies."
            )
        return out

    return _MixedSampler(_sample, walk_fraction)


def _compute_feature_bundle(
    *,
    config: ExperimentConfig,
    vephormer_cfg: VephormerConfig,
    data: LinkPredictionData,
    eval_edges: dict[str, _EvalEdges],
    feat_fn: _FeatureFn,
    valid_feat_fn: _FeatureFn,
    test_feat_fn: _FeatureFn,
    sample_neg: _NegSampler,
    draws: _SharedDraws,
    n_train_pos: int,
) -> _FeatureBundle:
    """Phase 1: one deduplicated propagation pass over every edge set.

    Collects every edge set needing initial features (the active eval
    sets, ``train_pos`` always, the standardization sample when enabled,
    and the candidate-negative pool under ``per_epoch_pool``), computes
    features for their concatenation in a single ``feat_fn`` call, then
    slices the result back apart.

    ``test_feat_fn`` reads the test graph (``data.test_graph``) and
    ``valid_feat_fn`` the validation graph (``data.train_slice``): the test
    and validation sets go through them, everything else through ``feat_fn``. Where the two
    are one function there is one pass; where they differ, one pass per
    graph, since the propagation underneath is the graph's.

    Why bundle: the propagation kernels deduplicate over the union's
    unique endpoints. Called per edge set, each call would re-deduplicate
    within its own set and redo identical work, because on a connected
    graph every set covers ~all nodes. Bundling collapses 5-9 redundant
    source-propagation passes into one — roughly 5x on the initial
    ogbl-ppa precompute (~80 min to ~16 min). The math is unchanged:
    per-edge feature assembly is a pure function of the edge and its M
    slice, so slicing the bundled output equals per-set compute up to
    fp32 reduction-order drift.

    Each set is memoized under its own key and the pass runs over the ones
    no file holds (`feature_cache.cached_feature_sets`), so a run that changes
    one set pays for that set. The pool and the standardization sample are
    `_SharedDraws`, functions of their kind, seed and count, so neither
    depends on what was drawn before it.
    """
    bundle_specs: list[tuple[FeatureSet, _FeatureFn]] = []
    for setting, edges in eval_edges.items():
        bundle_specs.extend(
            (FeatureSet(f"{setting}/{name}", of_set, edges.pools.get(field)), fn)
            for name, field, of_set, fn in (
                ("valid_pos", "valid_pos", edges.valid_pos, valid_feat_fn),
                ("test_pos", "test_pos", edges.test_pos, test_feat_fn),
                ("valid_neg", "valid_neg_flat", edges.valid_neg_flat, valid_feat_fn),
                ("test_neg", "test_neg_flat", edges.test_neg_flat, test_feat_fn),
            )
        )

    bundle_specs.append((FeatureSet("train_pos", data.train_pos, None), feat_fn))

    # Candidate-negative pool for ``per_epoch_pool``. Computed once here so
    # per-epoch resampling becomes an index gather instead of a fresh
    # propagation pass. Drawn before the seed's ``init_seed``; refresh, if
    # any, happens inside the seed.
    if config.train.train_neg_resample == "per_epoch_pool":
        pool_size = config.train.train_neg_pool_factor * n_train_pos
        logger.info(
            f"Building train-neg pool: factor={config.train.train_neg_pool_factor}, "
            f"size={pool_size:,} edges "
            f"(= {config.train.train_neg_pool_factor} × {n_train_pos:,} train_pos)"
        )
        pool_edges = draws.edges(
            kind=sample_neg.kind("train_neg_pool"),
            seed=config.train.seed,
            count=pool_size,
            draw=lambda: sample_neg(pool_size, broadcast=False),
        )
        bundle_specs.append((FeatureSet("train_neg_pool", pool_edges, None), feat_fn))

    n_stat = 0
    standardize_edges: Tensor | None = None
    standardize_is_edge: Tensor | None = None
    if vephormer_cfg.feature_standardize:
        n_stat = min(vephormer_cfg.standardize_sample_size, n_train_pos)
        # Negatives come from ``sample_neg`` rather than two independent node
        # draws: it excludes self-pairs, which would violate the feature
        # pipeline's u != v invariant and read an ill-defined "G u {(u,u)}",
        # and it matches the training-negative distribution the stats
        # normalize.
        standardize_edges = draws.edges(
            kind="standardize_sample",
            seed=_STANDARDIZE_SAMPLE_SEED,
            count=n_stat,
            draw=lambda: torch.cat(
                [
                    data.train_pos[_random_prefix(n_train_pos, n_stat)],
                    sample_neg(n_stat, broadcast=False, uniform=True),
                ],
                dim=0,
            ),
        )
        standardize_is_edge = torch.arange(standardize_edges.size(0)) < n_stat
        bundle_specs.append((FeatureSet("standardize_sample", standardize_edges, None), feat_fn))

    # One union per graph: the training graph's, then the test graph's where
    # that is a second graph.
    passes: list[tuple[_FeatureFn, str]] = [(feat_fn, "feature bundle")]
    if valid_feat_fn is not feat_fn:
        passes.append((valid_feat_fn, "validation-graph bundle"))
    if test_feat_fn is not feat_fn:
        passes.append((test_feat_fn, "test-graph bundle"))
    by_label: dict[str, TokenFeatures] = {}
    for graph_fn, graph_label in passes:
        group = [one for one, fn in bundle_specs if fn is graph_fn]
        logger.info(
            f"Bundled feature compute ({graph_label}): "
            f"{sum(one.edges.size(0) for one in group):,} edges across {len(group)} subset(s) — "
            + ", ".join(f"{one.label}={one.edges.size(0):,}" for one in group)
        )
        by_label.update(
            {one.label: feats for one, feats in zip(group, graph_fn.sets(group), strict=True)}
        )
    # ``bundle_specs`` still pins every pre-cat edge tensor -- including the
    # sampled pool, GBs of int64 at OGB scale -- with no consumer left.
    del bundle_specs

    eval_features = {
        setting: _EvalPack(
            valid_pos_feats=by_label[f"{setting}/valid_pos"],
            test_pos_feats=by_label[f"{setting}/test_pos"],
            valid_neg_feats=by_label[f"{setting}/valid_neg"],
            test_neg_feats=by_label[f"{setting}/test_neg"],
            valid_pos_edges=edges.valid_pos,
            test_pos_edges=edges.test_pos,
            neg_3d=edges.neg_3d,
        )
        for setting, edges in eval_edges.items()
    }
    logger.info("Eval features precomputed.")

    # Training-positive features are seed-independent (train_pos is fixed
    # and feat_fn is deterministic), so they are computed once for the whole
    # run. Under ``plus`` no correction fires for them, under ``minus`` every
    # one does; either way the set is fixed and so is its pass.
    v_token_width = vephormer_cfg.features.token_width("v")
    e_token_width = vephormer_cfg.features.token_width("e")
    v_buffers = (torch.zeros(v_token_width), torch.ones(v_token_width), torch.zeros(v_token_width))
    e_buffers = (torch.zeros(e_token_width), torch.ones(e_token_width), torch.zeros(e_token_width))
    if vephormer_cfg.feature_standardize:
        logger.info(
            f"Building per-group standardization stats from {n_stat} pos + {n_stat} neg "
            "(bundled stat-sample slice)..."
        )
        v_buffers, e_buffers = build_standardization_buffers_from_specs(
            by_label["standardize_sample"], vephormer_cfg.features
        )
        del by_label["standardize_sample"]

    return _FeatureBundle(
        eval_features=eval_features,
        train_pos_feats=by_label["train_pos"],
        train_pos_labels=torch.ones(n_train_pos),
        neg_pool_feats=(
            by_label["train_neg_pool"]
            if config.train.train_neg_resample == "per_epoch_pool"
            else None
        ),
        v_buffers=v_buffers,
        e_buffers=e_buffers,
        standardize_edges=standardize_edges,
        standardize_is_edge=standardize_is_edge,
    )


def _release_compute_workspace(device: torch.device) -> float:
    """Phase 2: hand the allocator's reserved blocks back.

    All Phase-1 output is CPU-resident by now, so post-cleanup free VRAM
    reflects what training will actually see. Returns that figure, which
    Phase 3's ``auto`` decision is measured against.
    """
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_post, total_vram = torch.cuda.mem_get_info(device)
    logger.info(
        f"Phase 2 (compute cleanup): free VRAM "
        f"{free_post / 1024**3:.2f} / {total_vram / 1024**3:.2f} GiB"
    )
    return float(free_post)


def _place_features(
    *,
    bundle: _FeatureBundle,
    vephormer_cfg: VephormerConfig,
    config: ExperimentConfig,
    device: torch.device,
    eval_edges: dict[str, _EvalEdges],
    n_train_pos: int,
    free_post: float,
) -> torch.device:
    """Phase 3: decide where the long-lived feature tensors live, move them.

    ``"auto"`` measures the estimate against post-cleanup free VRAM;
    ``"gpu"`` and ``"cpu"`` force the choice. The GPU path has an OOM
    fallback: an underestimate degrades to CPU storage rather than
    killing the run. Mutates ``bundle`` in place — rebinding its fields is
    what releases the Phase-1 CPU views on the GPU path.
    """
    v_token_width = vephormer_cfg.features.token_width("v")
    e_token_width = vephormer_cfg.features.token_width("e")

    if vephormer_cfg.feature_storage == "cpu" or device.type != "cuda":
        reason = "explicit cpu" if vephormer_cfg.feature_storage == "cpu" else "no CUDA"
        logger.info(f"feature_storage final placement: cpu — {reason}")
        return _CPU

    match vephormer_cfg.feature_storage:
        case "cpu":
            raise AssertionError("returned above")
        case "gpu":
            final_storage = device
            reason = "explicit gpu"
        case "auto":
            est_bytes = _estimate_total_feature_bytes(
                n_train_pos=n_train_pos,
                n_eval_pos_edges=sum(
                    pack.valid_pos.size(0) + pack.test_pos.size(0) for pack in eval_edges.values()
                ),
                eval_neg_tensors=[
                    neg
                    for pack in eval_edges.values()
                    for neg in (pack.valid_neg_raw, pack.test_neg_raw)
                ],
                v_token_width=v_token_width,
                e_token_width=e_token_width,
                train_neg_resample=config.train.train_neg_resample,
                train_neg_pool_factor=config.train.train_neg_pool_factor,
                negatives_per_positive=config.train.negatives_per_positive,
            )
            model_headroom = 4 * 1024**3  # trunk + activations + optimizer
            fits = est_bytes + model_headroom < int(free_post * 0.7)
            final_storage = device if fits else _CPU
            reason = (
                f"auto (est {est_bytes / 1024**3:.2f} GiB + 4 GiB model headroom "
                f"{'<' if fits else '>='} 70% of free {free_post / 1024**3:.2f} GiB)"
            )
        case unreachable:
            assert_never(unreachable)
    logger.info(f"feature_storage final placement: {final_storage.type} — {reason}")

    if final_storage.type != "cuda":
        return final_storage

    def move(target: torch.device) -> None:
        bundle.eval_features = {s: p.to(target) for s, p in bundle.eval_features.items()}
        bundle.train_pos_feats = bundle.train_pos_feats.to(target)
        bundle.train_pos_labels = bundle.train_pos_labels.to(target)
        if bundle.neg_pool_feats is not None:
            bundle.neg_pool_feats = bundle.neg_pool_feats.to(target)

    try:
        move(final_storage)
        free_after, _ = torch.cuda.mem_get_info(device)
        logger.info(
            f"Eval + train-positive features moved to GPU; free VRAM after move "
            f"{free_after / 1024**3:.2f} GiB"
        )
        return final_storage
    except torch.cuda.OutOfMemoryError:
        logger.warning(
            "OOM moving features to GPU; falling back to CPU storage. "
            "Estimate underrepresented actual peak; consider feature_storage=cpu explicitly."
        )
        # The move above may have landed anywhere from nothing to all but the
        # last field, so the unwind runs over every field. ``Tensor.to`` of a
        # tensor already on the target returns it unchanged, so the ones that
        # never left are untouched and no per-field device guard is needed.
        move(_CPU)
        torch.cuda.empty_cache()
        return _CPU


def _build_model(
    *,
    context_tables: _ContextTables | None,
    vephormer_cfg: VephormerConfig,
    config: ExperimentConfig,
    data: LinkPredictionData,
    bundle: _FeatureBundle,
    pre: FeaturePrecompute,
    device: torch.device,
    cluster: Cluster,
    feature_cache: FeatureCache | None,
    two_hop_placement: TwoHopPlacement = "exact",
) -> nn.Module:
    """Construct the configured sampling scheme's model, wrapped for the
    process count, then compiled.

    Dispatches on ``extent``: the query alone at 2 is `VephormerTransformer`
    over a padded three-token batch, and every rung with a ball is
    `SubgraphVephormer` over one flat token list, so a new `Extent` member
    fails the static check here until its builder exists. ``vephormer_cfg``
    is the run's `VephormerConfig.ball_view`, so an extent-2 config the ball
    model computes arrives here as extent 8 under a cap of 0.

    The compile wraps the whole module, draw included, although the draw
    splits the forward into dozens of graphs: fusing the embed stage is worth
    more than the breaks cost, measured at 264 ms against 282 ms a step for
    the trunk compiled alone on ogbl-ppa. Default mode: eval's
    ``_chunked_forward`` has a variable last-chunk shape that would thrash
    CUDA-graph capture under ``mode="reduce-overhead"``. The DDP wrap goes
    inside the compile, the order dynamo's DDP optimizer reads.
    """
    match vephormer_cfg.extent:
        case 2:
            if vephormer_cfg.ball_model:
                raise ValueError(
                    "an extent-2 config the ball model computes is built from its "
                    "VephormerConfig.ball_view(), extent 8 under context_cap 0; the three-token "
                    "model evaluates neither its query-frame cells nor its pair scorer."
                )
            model = _build_query_model(
                vephormer_cfg=vephormer_cfg,
                config=config,
                data=data,
                bundle=bundle,
                pre=pre,
                device=device,
            )
        case 4 | 6 | 8 | 10 as extent:
            model = _build_subgraph_model(
                vephormer_cfg=vephormer_cfg,
                extent=extent,
                config=config,
                data=data,
                bundle=bundle,
                pre=pre,
                device=device,
                context_tables=context_tables,
                two_hop_dir=_two_hop_dir(feature_cache, config.data.data_dir),
                two_hop_remote=_two_hop_remote(feature_cache),
                two_hop_placement=two_hop_placement,
            )
            # The probe arm's rows of M^2, before the compile's warmup forward
            # would build them on every process at once: the main process
            # writes the store and the rest read it.
            assert isinstance(model, SubgraphVephormer)
            with cluster.main_first() if feature_cache is not None else nullcontext():
                model.prepare_two_hop()
            # The query-frame cells have no table and so no train-split
            # statistics; the standardization sample goes through the pass
            # once, at evaluation's deterministic draw, so every process
            # fits the same buffers.
            per_batch = (
                model.query_cells is not None
                or model.sketch_cells is not None
                or model.local_cells is not None
            )
            if model.local_cells is not None and bundle.standardize_edges is None:
                raise ValueError(
                    "model.feature_graph='subgraph' fits every cell's standardization on its "
                    "subgraphs, which needs model.feature_standardize."
                )
            if per_batch and bundle.standardize_edges is not None:
                assert bundle.standardize_is_edge is not None
                summaries = model.fit_standardization(
                    bundle.standardize_edges.to(device), bundle.standardize_is_edge.to(device)
                )
                logger.info("Per-batch cell standardization: " + "; ".join(summaries))
        case unreachable:
            assert_never(unreachable)
    if cluster.world_size > 1 and any(
        isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()
    ):
        raise ValueError(
            "a batch norm reads its own share's moments, so this model runs on one process, "
            f"and the run has {cluster.world_size}."
        )
    model = cluster.wrap_model(model)
    if not config.compile:
        return model
    logger.info("Compiling model with torch.compile")
    compiled: nn.Module = torch.compile(model)
    return compiled


@final
@dataclass(frozen=True)
class _ContextPlans:
    """How each kind of gathered row is carried onto the query's canonical:
    the vertex plan at extent 6 and up, the incident-edge plan under
    ``v+e``, the context-edge plan from extent 8 with edge tokens; at extent
    10 the ring's vertices and edges read the first and the last."""

    vertex: TablePlan | None
    incident: TablePlan | None
    context_edge: TablePlan | None

    def describe(self) -> list[str]:
        return [
            plan.describe()
            for plan in (self.vertex, self.incident, self.context_edge)
            if plan is not None
        ]


def _context_plans(vephormer_cfg: VephormerConfig) -> _ContextPlans | None:
    """The plans, or ``None`` where nothing samples a context.

    A plan exists only where some context token reads its table, since each
    table it calls for costs a full propagation pass (`_context_tables`).
    A cap of 0 keeps no ball vertex, and so no context token of either
    class and no ring, whatever the extent: it plans no table, as does
    ``feature_graph: subgraph``, whose every cell is evaluated on the
    query's subgraph.

    Built before anything expensive: a plan is refused for a Chebyshev cell
    and for a cell without a closed form at ``k <= 1``
    (``context_tables.plan_table_corrections``), and the refusal belongs at
    run start rather than after the feature bundle.
    """
    extent = vephormer_cfg.extent
    if extent == 2:
        return None
    if vephormer_cfg.feature_graph == "subgraph" or vephormer_cfg.context_cap == 0:
        return _ContextPlans(None, None, None)
    token_set = _require_context_token_set(vephormer_cfg)
    features = vephormer_cfg.features
    canonical = Canonical(vephormer_cfg.canonical)
    vertex = plan_table_corrections(features, "vertex", canonical) if extent >= 6 else None
    match token_set:
        case "v":
            return _ContextPlans(vertex, None, None)
        case "v+e":
            incident = plan_table_corrections(features, "incident_edge", canonical)
            context_edge = (
                plan_table_corrections(features, "context_edge", canonical) if extent >= 8 else None
            )
            return _ContextPlans(vertex, incident, context_edge)
        case unreachable:
            assert_never(unreachable)


@final
@dataclass(frozen=True)
class _ContextTables:
    """The V inventory at every vertex where the ball's vertices are tokens,
    and the E inventory at every undirected edge with the CSR position's
    row in it where its edges are."""

    vertex: Tensor | None
    edge: Tensor | None
    edge_row: Tensor | None


def _context_tables(
    vephormer_cfg: VephormerConfig,
    pre: FeaturePrecompute,
    num_nodes: int,
    plans: _ContextPlans | None,
    cache: FeatureCache | None,
) -> _ContextTables | None:
    """The tables the context tokens gather from, or ``None`` where nothing
    would read them.

    A context token is a token of its class, so it reads what the query's
    token of that class reads: the V cells at the self-pair ``(w, w)`` for a
    vertex, the E cells at ``(a, b)`` for an edge. Both are properties of the
    graph rather than of the query, so one pass over the vertices and one
    over the edges serve every batch, and the model gathers per query and
    corrects the row onto the query's canonical at the token
    (``context_tables``). Evaluated on ``G`` itself, uncorrected, whatever
    canonical the run's query features use; the correction is the token's.

    Each pass costs a full propagation pass, not a small fraction of one.
    The chunked endpoint kernels cost what the vertex count they propagate
    over costs rather than what the queries riding along cost
    (``features.propagation.collect_kernel_timings``), so a pass over ``n``
    self-pairs and a pass over millions of queries are the same work on a
    graph large enough for propagation to dominate: on ogbl-ppa, the vertex
    table cost 110.6 minutes against the bundle's 110.7 (2026-09-03,
    ``dUDs``), and the edge table is that again. It is cheap only where the
    per-query readout dominates instead, which is the small graphs. So both
    are timed under one phase of their own (`_PHASE_CONTEXT_TABLE`)
    rather than inside the model build, and each is built only where a plan
    reads it.

    The edge table holds one row per undirected edge, the E inventory being
    swap-symmetric, at the E width times the edge count in float32 -- about
    1.8 GB on ogbl-ppa at 21 dims -- and rides into the model as a buffer.

    Both are functions of the graph and the inventory alone, so both are
    memoized under ``cache`` (`.feature_cache`) and a second run
    of any config over the same inventory reads them back.
    """
    if plans is None:
        return None

    def table(edges: Tensor, token_class: TokenClass, label: str) -> TokenFeatures:
        return cached_token_features(
            cache,
            pre=pre,
            edges=edges,
            features=vephormer_cfg.features,
            token_classes=(token_class,),
            canonical=Canonical.NONE,
            label=label,
            compute=lambda: compute_token_features(
                edges,
                pre,
                vephormer_cfg.features,
                feature_compute_path=vephormer_cfg.feature_compute_path,
                storage_device=_CPU,
                max_query_chunk=vephormer_cfg.max_query_chunk,
                kernel_chunk_size=vephormer_cfg.kernel_chunk_size,
                canonical=Canonical.NONE,
                token_classes=(token_class,),
            ),
        )

    vertex: Tensor | None = None
    if plans.vertex is not None:
        self_pairs = torch.arange(num_nodes, dtype=torch.long).unsqueeze(1).repeat(1, 2)
        vertex = table(self_pairs, "v", "vertex table").phi_u
    if plans.incident is None:
        return _ContextTables(vertex, None, None)
    edges, edge_row = undirected_edge_index(
        pre.adj_csr.crow_indices().cpu(), pre.adj_csr.col_indices().cpu()
    )
    edge = table(edges, "e", "edge table").phi_e
    return _ContextTables(vertex, edge, edge_row)


def _require_context_token_set(cfg: VephormerConfig) -> ContextTokenSetName:
    """Narrow the schema's optional to the value this scheme guarantees.

    ``context_token_set`` is ``None`` exactly at extent 2, which does not
    reach this model, so the narrowing happens once here rather than as a
    guard the model repeats. Raising rather than defaulting keeps the schema's
    validator the only place the pairing is decided.
    """
    if cfg.context_token_set is None:
        raise ValueError(
            "model.context_token_set is None while building the subgraph model; "
            "the schema admits that only at extent 2."
        )
    return cfg.context_token_set


def _two_hop_dir(feature_cache: FeatureCache | None, data_dir: str | Path) -> Path:
    """Where the probe arm's rows of ``M^2`` are stored: memoized under the
    feature cache where there is one, and otherwise in a directory under the
    data directory removed at exit -- the data directory rather than the
    system's temporary one, since on a large graph the rows are tens of
    gigabytes and a tmpfs of that size is not to be assumed."""
    if feature_cache is not None:
        return feature_cache.directory / "two_hop"
    scratch = Path(tempfile.mkdtemp(prefix="two_hop_", dir=Path(data_dir)))
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    return scratch


def _two_hop_remote(feature_cache: FeatureCache | None) -> RemoteStores | None:
    if feature_cache is None or feature_cache.remote is None:
        return None
    return RemoteStores(feature_cache.remote, f"{feature_cache.namespace}/two_hop")


def _build_subgraph_model(
    *,
    context_tables: _ContextTables | None,
    vephormer_cfg: VephormerConfig,
    extent: BallExtent,
    config: ExperimentConfig,
    data: LinkPredictionData,
    bundle: _FeatureBundle,
    pre: FeaturePrecompute,
    device: torch.device,
    two_hop_dir: Path | None,
    two_hop_remote: RemoteStores | None,
    two_hop_placement: TwoHopPlacement,
) -> nn.Module:
    """The ball model, every rung from extent 4: the query's three tokens
    plus a sampled context, and optionally a propagation over the token set.

    The graph rides into the model as CSR buffers rather than the sample riding
    in as a per-query tensor: a budget of 16 stored for ogbl-ppa's negative
    bundle is gigabytes, where the draw is a row expansion over the batch's
    degrees and costs nothing beside the forward it feeds.
    """
    vertex_attributes_buf: Tensor | None = None
    attribute_degrees: Tensor | None = None
    attribute_depth_width = 0
    if "v" in vephormer_cfg.attributes:
        if data.vertex_attributes is None:
            raise ValueError(
                f"model.attributes names 'v', but dataset "
                f"{config.data.dataset_name!r} provides no vertex attributes."
            )
        vertex_attributes_buf = data.vertex_attributes.to(torch.float32)
        propagation = vephormer_cfg.attribute_propagation
        if propagation is not None:
            # Two independent stages: the smoothing is a whole-graph readout
            # made train-eval invariant by the closed-form correction, and the
            # token set is invariant by construction. Each is measured alone
            # before this pairing, so a combined arm reads against both.
            raw_dim = vertex_attributes_buf.size(1)
            vertex_attributes_buf = compute_propagated_attributes(
                vertex_attributes_buf,
                pre,
                propagation.operator,
                k_min=propagation.exponents.k_min,
                k_max=propagation.exponents.k_max,
            )
            if propagation.canonical == "plus":
                if propagation.exponents.stop > 2:
                    raise ValueError(
                        "model.attribute_propagation.canonical: 'plus' from "
                        "extent 4 corrects the two "
                        "endpoint rows, which is exact only while the window "
                        "stops at 2. Deeper, a context vertex's own row moves "
                        f"too and this would silently leave it uncorrected; got "
                        f"[{propagation.exponents.start}, {propagation.exponents.stop})."
                    )
                attribute_degrees = pre.deg.reshape(-1).to(torch.float32).cpu()
                attribute_depth_width = raw_dim
            logger.info(
                f"Attribute propagation: operator={propagation.operator}, "
                f"canonical={propagation.canonical}, "
                f"{raw_dim} -> {vertex_attributes_buf.size(1)} dims"
            )
    v_mean, v_std, v_log1p_mask = bundle.v_buffers
    e_mean, e_std, e_log1p_mask = bundle.e_buffers
    if context_tables is None:
        raise ValueError("the subgraph model needs its context tables; none were built.")
    plans = _context_plans(vephormer_cfg)
    if plans is None:
        raise ValueError("the subgraph model needs its context plans; none were built.")

    def _mib(t: Tensor | None) -> str:
        return (
            "absent"
            if t is None
            else f"{tuple(t.shape)}, {t.numel() * t.element_size() / 2**20:.1f} MiB"
        )

    cap = vephormer_cfg.context_cap
    if cap is None:
        raise ValueError("model.context_cap is None while building the subgraph model.")
    ring_cap = vephormer_cfg.context_ring_cap
    logger.info(
        f"Vertex table: {_mib(context_tables.vertex)}; edge table: {_mib(context_tables.edge)}"
    )
    logger.info(
        f"Token set: the Levi ball at extent {extent}, cap {cap} vertices, "
        f"readout={vephormer_cfg.readout}, token_budget={vephormer_cfg.token_budget!r}, "
        f"feature_graph={vephormer_cfg.feature_graph}"
        + (f", ring cap {ring_cap} vertices" if ring_cap is not None else "")
        + f", edge tokens={vephormer_cfg.context_token_set == 'v+e'}, "
        f"signals={vephormer_cfg.context_signals!r}, "
        f"layer_stack={vephormer_cfg.layer_stack}, blocks="
        f"{[block.model_dump() for block in vephormer_cfg.blocks]}, "
        f"pair_mlp={vephormer_cfg.pair_mlp!r}, attribute_gcn={vephormer_cfg.attribute_gcn!r}"
    )
    model: nn.Module = SubgraphVephormer(
        v_dim=vephormer_cfg.features.token_width("v"),
        e_dim=vephormer_cfg.features.token_width("e"),
        vertex_table=context_tables.vertex,
        vertex_plan=plans.vertex,
        edge_table=context_tables.edge,
        edge_row=context_tables.edge_row,
        incident_plan=plans.incident,
        context_edge_plan=plans.context_edge,
        hidden_dim=vephormer_cfg.hidden_dim,
        num_heads=vephormer_cfg.num_heads,
        layer_stack=vephormer_cfg.layer_stack,
        blocks=vephormer_cfg.blocks,
        dropout=vephormer_cfg.dropout,
        activation=vephormer_cfg.mlp_activation,
        block_norm=vephormer_cfg.block_norm,
        ffn_type=vephormer_cfg.ffn_type,
        ffn_dim_mult=vephormer_cfg.ffn_dim_mult,
        use_residual=vephormer_cfg.use_residual,
        head_norm=vephormer_cfg.head_norm,
        context_token_set=_require_context_token_set(vephormer_cfg),
        extent=extent,
        cap=cap,
        signals=tuple(vephormer_cfg.context_signals),
        adj_crow=pre.adj_csr.crow_indices().cpu(),
        adj_col=pre.adj_csr.col_indices().cpu().to(torch.long),
        degree=pre.deg.reshape(-1).to(torch.float32).cpu(),
        canonical=Canonical(vephormer_cfg.canonical),
        v_mean=v_mean,
        v_std=v_std,
        v_log1p_mask=v_log1p_mask,
        e_mean=e_mean,
        e_std=e_std,
        e_log1p_mask=e_log1p_mask,
        vertex_attributes=vertex_attributes_buf,
        attribute_projection=vephormer_cfg.attribute_projection,
        attribute_pre_norm=vephormer_cfg.attribute_pre_norm,
        attribute_degrees=attribute_degrees,
        attribute_depth_width=attribute_depth_width,
        edge_lift_terms=_edge_lift_terms(vephormer_cfg),
        vertex_identity_count=data.num_nodes if vephormer_cfg.learned_vertex_identity else None,
        probes=vephormer_cfg.probes,
        two_hop_dir=two_hop_dir,
        two_hop_remote=two_hop_remote,
        two_hop_placement=two_hop_placement,
        query_cells=plan_query_cells(vephormer_cfg.features),
        sketch_cells=plan_sketch_cells(vephormer_cfg.features),
        ring_cap=ring_cap,
        records=_record_state(vephormer_cfg, data.graph_rows, data.num_nodes, pre),
        withhold_own_rows=data.positives_in_graph,
        read_edge_history=vephormer_cfg.edge_history,
        cosine_attributes=_unit_attributes(data) if vephormer_cfg.pair_cosine else None,
        read_pair_count=vephormer_cfg.pair_records,
        read_recency=vephormer_cfg.vertex_recency,
        read_context_recency=vephormer_cfg.context_recency,
        pair_records_encoding=vephormer_cfg.pair_records_encoding,
        recency_encoding=vephormer_cfg.recency_encoding,
        readout=vephormer_cfg.readout,
        token_budget=vephormer_cfg.token_budget,
        feature_graph=vephormer_cfg.feature_graph,
        pair_mlp=vephormer_cfg.pair_mlp,
        attribute_gcn=vephormer_cfg.attribute_gcn,
        local_cells=(
            None
            if vephormer_cfg.feature_graph == "graph"
            else {
                token_class: plan_local_cells(vephormer_cfg.features, token_class)
                for token_class in ("v", "e")
            }
        ),
    )
    model = model.to(device)
    logger.info(f"SubgraphVephormer: {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


def _unit_attributes(data: LinkPredictionData) -> Tensor:
    """The vertex attribute rows scaled to unit length, a zero row left zero."""
    if data.vertex_attributes is None:
        raise ValueError("model.pair_cosine on a dataset that loaded no vertex attributes.")
    rows = data.vertex_attributes.to(torch.float32)
    return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _edge_lift_terms(vephormer_cfg: VephormerConfig) -> tuple[EdgeLiftTerm, ...] | None:
    """The lift's terms for the model, or ``None`` where the stage is absent."""
    lift = vephormer_cfg.attribute_edge_lift
    return None if lift is None else lift.terms


def _build_query_model(
    *,
    vephormer_cfg: VephormerConfig,
    config: ExperimentConfig,
    data: LinkPredictionData,
    bundle: _FeatureBundle,
    pre: FeaturePrecompute,
    device: torch.device,
) -> nn.Module:
    """The extent-2 model: the fixed three-token set (u, v, e_uv), no
    sampled context — `VephormerTransformer` — with the optional
    node-feature pathway wired in.

    The node-feature buffer is kept on CPU here and carried to ``device``
    by ``model.to``; it is registered non-persistent inside the model, so
    checkpoints do not repeat static dataset content.
    """
    vertex_attributes_buf: Tensor | None = None
    attribute_degrees: Tensor | None = None
    attribute_depth_width = 0
    if "v" in vephormer_cfg.attributes:
        if data.vertex_attributes is None:
            raise ValueError(
                f"model.attributes names 'v', but dataset "
                f"{config.data.dataset_name!r} provides no vertex attributes; drop 'v' "
                f"for an attribute-free graph, since leaving it would train a model the "
                f"config does not describe."
            )
        vertex_attributes_buf = data.vertex_attributes.to(torch.float32)
        propagation = vephormer_cfg.attribute_propagation
        if propagation is not None:
            raw_dim = vertex_attributes_buf.size(1)
            vertex_attributes_buf = compute_propagated_attributes(
                vertex_attributes_buf,
                pre,
                propagation.operator,
                k_min=propagation.exponents.k_min,
                k_max=propagation.exponents.k_max,
            )
            logger.info(
                f"Attribute propagation: operator={propagation.operator}, "
                f"exponents=[{propagation.exponents.start}, {propagation.exponents.stop}), "
                f"canonical={propagation.canonical}, "
                f"{raw_dim} -> {vertex_attributes_buf.size(1)} dims"
            )
            if propagation.canonical == "plus":
                # Degrees of the *training* graph, the one the smoothing ran
                # on; the correction edits a single edge into it per query.
                attribute_degrees = pre.deg.reshape(-1).to(torch.float32).cpu()
                attribute_depth_width = raw_dim
        logger.info(
            f"Attribute pathway: input_dim={vertex_attributes_buf.size(1)}, "
            f"projection={vephormer_cfg.attribute_projection}, "
            f"pre_norm={vephormer_cfg.attribute_pre_norm}"
        )
    else:
        logger.info("Node-feature pathway: disabled.")

    v_mean, v_std, v_log1p_mask = bundle.v_buffers
    e_mean, e_std, e_log1p_mask = bundle.e_buffers
    model: nn.Module = VephormerTransformer(
        v_dim=vephormer_cfg.features.token_width("v"),
        e_dim=vephormer_cfg.features.token_width("e"),
        hidden_dim=vephormer_cfg.hidden_dim,
        num_heads=vephormer_cfg.num_heads,
        num_blocks=len(vephormer_cfg.layers),
        dropout=vephormer_cfg.dropout,
        activation=vephormer_cfg.mlp_activation,
        block_norm=vephormer_cfg.block_norm,
        ffn_type=vephormer_cfg.ffn_type,
        ffn_dim_mult=vephormer_cfg.ffn_dim_mult,
        use_residual=vephormer_cfg.use_residual,
        head_norm=vephormer_cfg.head_norm,
        attention_impl=vephormer_cfg.attention_impl,
        v_mean=v_mean,
        v_std=v_std,
        v_log1p_mask=v_log1p_mask,
        e_mean=e_mean,
        e_std=e_std,
        e_log1p_mask=e_log1p_mask,
        vertex_attributes=vertex_attributes_buf,
        attribute_projection=vephormer_cfg.attribute_projection,
        attribute_pre_norm=vephormer_cfg.attribute_pre_norm,
        attribute_degrees=attribute_degrees,
        attribute_depth_width=attribute_depth_width,
        edge_lift_terms=_edge_lift_terms(vephormer_cfg),
        vertex_identity_count=data.num_nodes if vephormer_cfg.learned_vertex_identity else None,
    ).to(device)
    logger.info(f"Vephormer: {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


def _force_compile(
    model: nn.Module,
    train_pos_feats: TokenFeatures,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> None:
    """Trigger inductor lowering now, and fail with an actionable message.

    ``torch.compile`` is lazy, so a try/except around the wrap itself
    catches nothing. A tiny warmup forward+backward under the training
    autocast policy forces compilation here instead of mid-run. The
    seq_len=3 packed-QKV SDPA *backward* is where a known TorchInductor
    stride assert fired on older stacks (fixed in torch >= 2.12). Such a
    failure is a toolchain incompatibility, not a model/data bug, so it
    should not surface as an opaque trace at step 1 — nor degrade silently
    to eager.
    """
    n_warm = min(8, train_pos_feats.phi_u.size(0))
    try:
        with _autocast_ctx(autocast_dtype):
            out = model(
                train_pos_feats.phi_u[:n_warm].to(device),
                train_pos_feats.phi_v[:n_warm].to(device),
                train_pos_feats.phi_e[:n_warm].to(device),
                train_pos_feats.edges[:n_warm].to(device),
                train_pos_feats.is_edge[:n_warm].to(device),
            )
        out.sum().backward()
        model.zero_grad(set_to_none=True)
        logger.info("torch.compile warmup succeeded (forward+backward compiled).")
    except Exception as e:
        raise RuntimeError(
            "torch.compile failed during warmup compilation — a toolchain "
            "incompatibility, not a model/data bug. Known trigger on older "
            "torch/CUDA stacks: the seq_len=3 packed-QKV SDPA backward "
            "tripped a TorchInductor stride assertion (fixed in torch >= "
            "2.12). Re-run with `compile: false` for eager mode, or "
            "resolve the torch/CUDA incompatibility.\n"
            f"Original error: {type(e).__name__}: {e}"
        ) from e


@final
class _StepBatches(Sampler[list[int]]):
    """Each step's rows of an epoch's one permutation, as this process's share.

    The epoch is planned as one process would plan it and each batch is cut
    into the processes' shares, so every process takes every step: a process
    with a batch more would wait in its gradient reduction for a step the
    others never take. On one process it consumes the global stream as
    ``RandomSampler`` does.

    Under ``parts`` above 1 a loop epoch is one of that many parts of a pass
    over the rows, whose permutation is a function of the seed and the pass
    alone, so a resumed run continues its pass with no state of the sampler's
    to restore, and no process consults another. Rows are padded from the front
    of the permutation until the parts are equal.

    Raises:
        ValueError: the last batch holds fewer rows than there are processes.
    """

    def __init__(
        self, num_rows: int, cluster: Cluster, *, batch_size: int, parts: int, seed: int
    ) -> None:
        self.num_rows = num_rows
        self.cluster = cluster
        self.batch_size = batch_size
        self.parts = parts
        self.seed = seed
        self.epoch = 1
        self.rows_per_part = -(-num_rows // parts)
        partial = self.rows_per_part % batch_size
        if 0 < partial < cluster.world_size:
            raise ValueError(
                f"the last batch holds {partial} row(s), fewer than the "
                f"{cluster.world_size} processes sharing it; launch it with fewer --gpus."
            )

    def set_epoch(self, epoch: int) -> None:
        """The tick interval the next iteration is, from 1."""
        self.epoch = epoch

    def __len__(self) -> int:
        return (self.rows_per_part + self.batch_size - 1) // self.batch_size

    def _pass_seed(self) -> int:
        if self.parts == 1:
            drawn = self.cluster.from_main(lambda: torch.empty((), dtype=torch.int64).random_())
            return int(drawn.item())
        digest = hashlib.blake2b(
            f"{self.seed}/{(self.epoch - 1) // self.parts}".encode(), digest_size=8
        )
        return int.from_bytes(digest.digest(), "big") >> 1

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self._pass_seed())
        permutation = torch.randperm(self.num_rows, generator=generator)
        padding = self.rows_per_part * self.parts - self.num_rows
        if padding > 0:
            permutation = torch.cat([permutation, permutation[:padding]])
        part = (self.epoch - 1) % self.parts
        rows = permutation[part * self.rows_per_part : (part + 1) * self.rows_per_part]
        for start in range(0, rows.numel(), self.batch_size):
            yield self.cluster.share(rows[start : start + self.batch_size]).tolist()


def _set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    if not isinstance(loader.sampler, _StepBatches):
        raise TypeError("the training loader is not batched over _StepBatches.")
    loader.sampler.set_epoch(epoch)


def check_step_shares(train: TrainConfig, world_size: int) -> None:
    """Refuse a process count the step cannot be cut into.

    Raises:
        ValueError: the count does not divide the batch, a pair group does not
            fit a process's share, or the loss holds a statistic of the whole
            batch that no reduction here computes.
    """
    if world_size == 1:
        return
    if train.loss is TrainLossName.NEO_GNN:
        raise ValueError(
            f"train.loss 'neo_gnn' takes each class's mean over the batch, on one process, "
            f"and the run has {world_size}."
        )
    if train.batch_size % world_size != 0:
        raise ValueError(
            f"--gpus {world_size} does not divide train.batch_size={train.batch_size}."
        )
    share = train.batch_size // world_size
    if train.pair_group_rows is not None and share % train.pair_group_rows != 0:
        raise ValueError(
            f"train.pair_group_rows={train.pair_group_rows} does not fit a process's share of "
            f"{share} rows under --gpus {world_size}."
        )


def _build_train_loader(
    *,
    train_pos_feats: TokenFeatures,
    train_pos_labels: Tensor,
    neg_feats: TokenFeatures,
    neg_labels: Tensor,
    batch_size: int,
    final_storage: torch.device,
    device: torch.device,
    cluster: Cluster,
    evals_per_epoch: int,
    seed: int,
) -> DataLoader:
    """Concatenate cached positive features with this epoch's negatives.

    When features are CPU-resident (typical at OGB scale) the loader uses
    worker processes plus pinned memory, so the next batch's host->GPU copy
    overlaps the current batch's forward/backward. Benchmarked best on that
    path (~2x epoch time vs 0 workers; 4 workers gave no further gain).
    When features already live on GPU neither knob applies — pinned memory
    is for host tensors and workers cannot share CUDA tensors across a fork
    — so the default 0 workers is used and small-scale runs pay nothing.

    Batching is done by a batch sampler with ``batch_size=None`` rather
    than by ``DataLoader(batch_size=...)``. The latter takes torch's
    auto-collation path, which fetches **one sample at a time** —
    ``TensorDataset`` has no ``__getitems__`` — and then ``torch.stack``\\ s
    the results: at ``batch_size=65536`` that is ~330k Python-level tensor
    ops per batch, on the main thread whenever features are GPU-resident.
    Handing the sampler a list of indices instead makes the fetcher call
    ``dataset[indices]`` once, so each of the five tensors is fancy-indexed
    in a single op. Measured on a 4090 with GPU-resident features at 524k
    rows: 3.89 s/epoch -> 0.22 s/epoch. `_StepBatches` shuffles as
    ``RandomSampler`` does and hands each process its share of a batch.
    """
    dataset = TensorDataset(
        torch.cat([train_pos_feats.phi_u, neg_feats.phi_u], dim=0),
        torch.cat([train_pos_feats.phi_v, neg_feats.phi_v], dim=0),
        torch.cat([train_pos_feats.phi_e, neg_feats.phi_e], dim=0),
        torch.cat([train_pos_feats.edges, neg_feats.edges], dim=0),
        torch.cat([train_pos_feats.is_edge, neg_feats.is_edge], dim=0),
        torch.cat([train_pos_labels, neg_labels], dim=0),
    )
    loader_kwargs: dict = {
        "sampler": _StepBatches(
            len(dataset), cluster, batch_size=batch_size, parts=evals_per_epoch, seed=seed
        ),
        "batch_size": None,
    }
    if final_storage.type == "cpu" and device.type == "cuda":
        loader_kwargs |= {"num_workers": 2, "pin_memory": True, "persistent_workers": True}
    return DataLoader(dataset, **loader_kwargs)


def _fresh_negatives(
    *,
    n: int,
    feat_fn: _FeatureFn,
    sample_neg: _NegSampler,
    final_storage: torch.device,
    seed_draw: tuple[_SharedDraws, int] | None,
) -> tuple[TokenFeatures, Tensor]:
    """Sample ``n`` training negatives and compute their features.

    ``seed_draw`` names the draw a rerun repeats, the seed's own: it is made
    as a shared draw of that seed and its features are memoized. ``None`` is
    an epoch's draw, from the global stream and kept nowhere.

    Labels are sized from the tensor they label, not from the request. The
    sampler guarantees ``n`` rows (see `_make_neg_sampler`), so the two
    agree — but deriving the count locally means the invariant "one label per
    feature row" holds here on its own terms, rather than depending on a
    promise made three call frames away. The sibling pool path already sizes
    its labels this way.
    """
    if seed_draw is None:
        edges = sample_neg(n)
    else:
        draws, seed = seed_draw
        edges = draws.edges(
            kind=sample_neg.kind("train_neg"),
            seed=seed,
            count=n,
            draw=lambda: sample_neg(n, broadcast=False),
        )
    feats = feat_fn(edges, "training negatives", memo=seed_draw is not None)
    if final_storage.type == "cuda":
        feats = feats.to(final_storage)
    return feats, torch.zeros(feats.batch_size, device=final_storage)


def _make_lr_scheduler(
    *,
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    n_train_pos: int,
    log_schedule: bool,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-step LR schedule over the *planned* step horizon.

    One ``scheduler.step()`` per ``optimizer.step()``. Early stopping just
    means training does not traverse the full schedule; the warmup plus
    middle-decay phase is what matters. The banner is logged where
    ``log_schedule`` asks for it.

    """
    # The rows of one tick interval, as `_StepBatches` plans them; the names
    # below count intervals, which are epochs at one eval an epoch.
    intervals = config.train.epochs * config.train.evals_per_epoch
    rows_per_interval = -(
        -loader_rows_per_positive(config.train) * n_train_pos // config.train.evals_per_epoch
    )
    batches_per_epoch = max(-(-rows_per_interval // config.train.batch_size), 1)
    steps_per_epoch = max(-(-batches_per_epoch // config.train.grad_accumulation), 1)
    total_steps = max(intervals * steps_per_epoch, 1)
    lr_lambda, effective_warmup = make_lr_lambda(
        kind=config.train.lr_schedule,
        total_steps=total_steps,
        warmup_steps=config.train.warmup_steps,
        lr_floor_ratio=config.train.lr_floor_ratio,
    )
    if log_schedule:
        clamp_note = (
            f" (auto-clamped from {config.train.warmup_steps})"
            if effective_warmup != config.train.warmup_steps
            and config.train.lr_schedule.startswith("warmup_")
            else ""
        )
        floor_str = (
            str(config.train.lr_floor_ratio)
            if config.train.lr_schedule in ("warmup_cosine", "warmup_linear")
            else "n/a"
        )
        accumulation_note = (
            f" × {config.train.grad_accumulation} accumulated"
            if config.train.grad_accumulation > 1
            else ""
        )
        batch_note = f" of {config.train.batch_size}{accumulation_note}"
        logger.info(
            f"LR schedule: {config.train.lr_schedule} | "
            f"total_steps={total_steps} (epochs={config.train.epochs} × {config.train.evals_per_epoch} evals/epoch × "
            f"{steps_per_epoch} steps/eval{batch_note}) | "
            f"warmup_steps={effective_warmup}{clamp_note} | floor={floor_str}"
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def training_loss(
    logits: Float[Tensor, "rows ..."],
    labels: Float[Tensor, " rows"],
    loss: TrainLossName,
    negatives_per_positive: int,
) -> Float[Tensor, ""]:
    """One micro-batch's loss under ``train.loss`` (`config.TrainLossName`).

    Under ``bce`` a negative's term weighs $1/k$ at ``negatives_per_positive``
    $k$ above 1 (`config.TrainConfig.negatives_per_positive`), and at 1 the
    mean is unweighted, the same call every record before the field made.

    Under ``neo_gnn`` ``logits`` holds each row's three probabilities
    (`structural_heads.NeoGNNPairHead`), each class's mean taken over its own rows,
    and a micro-batch holding one class alone contributes that class's means alone.

    The pairwise members weigh every ordered pair of rows by whether it is a
    positive against a negative, in float32 and without a host sync, which the
    epoch loop is built to avoid; a micro-batch holding one class alone weighs
    no pair and returns a zero that still reaches every logit, so a process
    with such a batch takes the same backward as the rest.
    """
    match loss:
        case TrainLossName.BCE:
            if negatives_per_positive == 1:
                return F.binary_cross_entropy_with_logits(logits, labels)
            weight = torch.where(labels > 0.5, 1.0, 1.0 / negatives_per_positive)
            return F.binary_cross_entropy_with_logits(logits, labels, weight=weight)
        case TrainLossName.AUC_SQUARE | TrainLossName.PAIRWISE_LOGISTIC:
            scores = logits.float()
            positive = (labels > 0.5).float()
            weight = positive[:, None] * (1.0 - positive)[None, :]
            margin = scores[:, None] - scores[None, :]
            pair_loss = (
                (1.0 - margin).square() if loss is TrainLossName.AUC_SQUARE else F.softplus(-margin)
            )
            return (pair_loss * weight).sum() / weight.sum().clamp(min=1.0)
        case TrainLossName.ADJACENCY_BCE:
            raise ValueError(
                "train.loss 'adjacency_bce' scores every pair of the graph at once "
                "(adjacency_loss.adjacency_bce_backward), not a micro-batch's rows."
            )
        case TrainLossName.NEO_GNN:
            positive = (labels > 0.5).unsqueeze(-1)
            probabilities = logits.double()
            # The joint column carries its own 1e-15, which cancels the negative term's, and its
            # float32 mix weights may sum past one, so a negative whose structural and feature
            # probabilities both round to one leaves the logarithm a non-positive argument, which
            # the floor bounds as the other two columns are bounded.
            terms = torch.where(
                positive,
                -torch.log(probabilities + 1e-15),
                -torch.log((1 - probabilities + 1e-15).clamp_min(1e-15)),
            )
            positives = positive.to(terms.dtype)
            pos_mean = (terms * positives).sum(0) / positives.sum().clamp(min=1.0)
            neg_mean = (terms * (1 - positives)).sum(0) / (1 - positives).sum().clamp(min=1.0)
            return (pos_mean + neg_mean).sum()
        case unreachable:
            assert_never(unreachable)


def _process_step_loss(
    logits: Float[Tensor, "rows ..."],
    labels: Float[Tensor, " rows"],
    train: TrainConfig,
    cluster: Cluster,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""]]:
    r"""What this process backpropagates for its share of a micro-batch, and its own mean loss.

    A process of $W$ holds $n_p$ of the micro-batch's units, its rows or, under a pairwise loss,
    its groups of `TrainConfig.pair_group_rows`, with mean loss $L_p$, and backpropagates
    $L_p W n_p / \sum_q n_q$. The gradient reduction averages over the processes, so the gradient
    is that of the mean over every unit of the micro-batch, however unevenly it was shared.
    """
    group = train.pair_group_rows
    if group is None:
        local = training_loss(logits, labels, train.loss, train.negatives_per_positive)
        units = labels.numel()
    else:
        terms = [
            training_loss(
                logits[start : start + group],
                labels[start : start + group],
                train.loss,
                train.negatives_per_positive,
            )
            for start in range(0, labels.numel(), group)
        ]
        local = terms[0] if len(terms) == 1 else torch.stack(terms).mean()
        units = len(terms)
    whole = float(cluster.reduce_sum(local.new_tensor(float(units))))
    return local * (cluster.world_size * units / whole), local


_PROGRESS_EVERY_STEPS: int = 100
"""Optimizer steps between the main process's progress lines within an epoch."""


@final
class _ParameterAverage:
    """An exponential moving average of a module's parameters, swapped into the
    module while an eval tick scores it (`TrainConfig.weight_ema`).

    Every process updates its own copy after the same step from the same
    parameters, so the copies agree as the parameters do.
    """

    def __init__(self, module: nn.Module, decay: float) -> None:
        self.decay = decay
        self.params = [param for param in module.parameters() if param.requires_grad]
        self.shadow = [param.detach().clone() for param in self.params]

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - self.decay)

    @contextmanager
    def swapped(self) -> Generator[None]:
        live = [param.detach().clone() for param in self.params]
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.params, live)

    def state(self) -> list[Tensor]:
        return [tensor.cpu() for tensor in self.shadow]

    @torch.no_grad()
    def load(self, state: list[Tensor]) -> None:
        if len(state) != len(self.shadow):
            raise ValueError(
                f"a parameter average of {len(state)} tensors for {len(self.shadow)} parameters."
            )
        torch._foreach_copy_(self.shadow, [tensor.to(self.shadow[0].device) for tensor in state])


def _train_epoch(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    config: ExperimentConfig,
    device: torch.device,
    final_storage: torch.device,
    autocast_dtype: torch.dtype | None,
    cluster: Cluster,
    average: _ParameterAverage | None,
) -> float:
    """One pass over the loader; returns the mean training loss over every
    process's rows.

    The loss accumulates on-device and is read once at the end, so an
    epoch costs one host sync rather than one per batch, and one reduction
    across processes.
    """
    model.train()
    total_loss = torch.zeros((), device=device)
    rows = 0
    # ``non_blocking`` only bites when the source is pinned (the loader sets
    # ``pin_memory`` on the CPU-storage path) and the destination is CUDA;
    # otherwise it silently degrades to a synchronous copy.
    non_blocking = final_storage.type == "cpu" and device.type == "cuda"
    accumulation = config.train.grad_accumulation
    n_batches = len(train_loader)
    steps_per_epoch = -(-n_batches // accumulation)
    epoch_started = time.monotonic()
    steps_done = 0
    for micro, (phi_u_b, phi_v_b, phi_e_b, edges_b, is_edge_b, labels_b) in enumerate(train_loader):
        phi_u_b = phi_u_b.to(device, non_blocking=non_blocking)
        phi_v_b = phi_v_b.to(device, non_blocking=non_blocking)
        phi_e_b = phi_e_b.to(device, non_blocking=non_blocking)
        edges_b = edges_b.to(device, non_blocking=non_blocking)
        is_edge_b = is_edge_b.to(device, non_blocking=non_blocking)
        labels_b = labels_b.to(device, non_blocking=non_blocking)
        # A step is ``accumulation`` micro-batches, the epoch's last step
        # whatever remains; the loss is averaged over the step's own count,
        # so the gradient is the larger batch's.
        step_start = micro - micro % accumulation
        in_step = min(accumulation, n_batches - step_start)
        last_of_step = micro + 1 == step_start + in_step
        if micro == step_start:
            optimizer.zero_grad()
        # Autocast wraps forward + loss only — backward and the optimizer
        # step stay fp32. bf16 has fp32-like dynamic range, so no GradScaler
        # is needed (unlike fp16).
        with _autocast_ctx(autocast_dtype):
            logits = model(phi_u_b, phi_v_b, phi_e_b, edges_b, is_edge_b)
            weighted, loss = _process_step_loss(logits, labels_b, config.train, cluster)
        with nullcontext() if last_of_step else cluster.no_sync(model):
            (weighted / in_step).backward()
        if last_of_step:
            if config.train.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            scheduler.step()
            if average is not None:
                average.update()
            steps_done += 1
            if cluster.is_main and steps_done % _PROGRESS_EVERY_STEPS == 0:
                # The main process's own accounting: an epoch's length is
                # otherwise readable only once it ends.
                elapsed = time.monotonic() - epoch_started
                per_step = elapsed / steps_done
                logger.info(
                    f"    step {steps_done}/{steps_per_epoch} | {per_step:.2f} s/step"
                    f" | epoch in {per_step * steps_per_epoch / 60:.0f} min at this rate"
                )
        total_loss += loss.detach() * labels_b.numel()
        rows += labels_b.numel()
    totals = torch.stack([total_loss, total_loss.new_tensor(float(rows))])
    loss_sum, all_rows = cluster.reduce_sum(totals).tolist()
    return loss_sum / all_rows


_QUERY_ROWS_CHUNK: Final = 65536
"""Queries per endpoint pass while a set's held rows are computed."""

_QUERY_ROW_SECONDS: Final = 14e-6
"""Seconds the endpoint pass takes a query on ogbl-ppa on an RTX PRO 6000, its
rows of $M^2$ on the device: what a fetch of held rows must beat
(`feature_cache.recompute_bound`)."""


@final
@dataclass(frozen=True)
class _QueryRowHolder:
    """Holds a fixed query set's query-frame rows in the ball model, so a
    batch of them reads its rows by index rather than running the endpoint
    pass (`SubgraphVephormer.hold_query_rows`). Built only where the pass
    feeds those rows alone and the training graph stays put; the rows are
    computed on the graph the model holds, memoized under ``cache``."""

    ball: SubgraphVephormer
    cache: FeatureCache | None
    cluster: Cluster

    @staticmethod
    def of(
        model: nn.Module,
        depletion: _Depletion | None,
        cache: FeatureCache | None,
        cluster: Cluster,
    ) -> _QueryRowHolder | None:
        ball = _ball_model(model)
        if ball is None or depletion is not None or not ball.query_rows_alone():
            return None
        return _QueryRowHolder(ball, cache, cluster)

    def hold(self, name: str, feats: TokenFeatures) -> float:
        """Hold ``feats``' queries under ``name``; returns the seconds it took."""
        started = time.monotonic()
        ball = self.ball
        device = ball.degree.device
        n = ball.degree.numel()
        keys = torch.unique(query_keys(feats.edges.to(device), feats.is_edge.to(device), n))
        width = ball.query_row_width()

        def compute() -> Tensor:
            rows = torch.empty(keys.numel(), width, dtype=torch.float32, device=device)
            for index, lo in enumerate(range(0, keys.numel(), _QUERY_ROWS_CHUNK)):
                if index and index % 256 == 0:
                    elapsed = time.monotonic() - started
                    logger.info(
                        f"    query rows of {name}: {lo:,} of {keys.numel():,} in "
                        f"{elapsed:.0f} s, {elapsed * (keys.numel() - lo) / lo / 60:.0f} min left"
                    )
                hi = min(lo + _QUERY_ROWS_CHUNK, keys.numel())
                edges, is_edge = queries_of_keys(keys[lo:hi], n)
                rows[lo:hi] = ball.query_token_rows(edges, is_edge)
            return rows

        key = query_rows_key(
            ball.adj_crow, ball.adj_col, keys, repr(ball.query_cells), ball.canonical
        )
        with self.cluster.main_first() if self.cache is not None else nullcontext():
            rows = cached_query_rows(
                self.cache,
                key=key,
                label=f"{name} ({keys.numel():,} queries)",
                expected_bytes=keys.numel() * width * 4,
                recompute_seconds=keys.numel() * _QUERY_ROW_SECONDS,
                compute=compute,
            )
        ball.hold_query_rows(
            name, HeldQueryRows(graph=ball.adj_col, keys=keys, rows=rows.to(device))
        )
        seconds = time.monotonic() - started
        logger.info(
            f"  Holding the query rows of {name}: {keys.numel():,} queries, "
            f"{rows.numel() * 4 / 2**30:.2f} GiB, in {seconds:.0f} s"
        )
        return seconds


def _dense_query_edge_cells(ball: SubgraphVephormer | None, cluster: Cluster) -> Tensor | None:
    """Every ordered pair's query-edge cells on the training graph, which the
    reconstruction loss reads where the inner product adds the query edge's term,
    or ``None`` where it does not; computed once a seed, the cells being a
    function of the graph and of the standardization fitted before the seed."""
    if ball is None:
        raise ValueError("train.loss 'adjacency_bce' needs the ball model's GCN and graph.")
    if cluster.world_size > 1:
        raise ValueError(
            "train.loss 'adjacency_bce' takes one step over every pair an epoch on one "
            f"process, and the run has {cluster.world_size}."
        )
    head = ball.pair_head
    if not isinstance(head, InnerProductPairHead) or head.edge is None:
        return None
    assert ball.e_query_input is not None
    started = time.monotonic()
    cells = query_edge_cells(
        ball.query_edge_cells,
        ball.adj_crow,
        ball.adj_col,
        ball.e_query_input.input_dim,
        CELL_CHUNK,
    )
    logger.info(
        f"  Query-edge cells over every pair: {tuple(cells.shape)} in "
        f"{time.monotonic() - started:.1f} s"
    )
    return cells


def _train_dense_epoch(
    *,
    ball: SubgraphVephormer,
    cells: Tensor | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    config: ExperimentConfig,
    average: _ParameterAverage | None,
) -> float:
    """One optimizer step on the reconstruction loss over every pair of the
    training graph (`config.TrainLossName.ADJACENCY_BCE`); returns the loss."""
    ball.train()
    optimizer.zero_grad()
    with torch.autocast(device_type=ball.adj_col.device.type, enabled=False):
        rows = ball.vertex_rows()
        query_edge = None if cells is None else (cells, *ball.query_edge_affine())
        loss = adjacency_bce_backward(rows, ball.adj_crow, ball.adj_col, query_edge)
    if config.train.grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(ball.parameters(), config.train.grad_clip)
    optimizer.step()
    scheduler.step()
    if average is not None:
        average.update()
    return loss.item()


def _close_seed_resources(
    ckpt_saver: CheckpointSaver,
    tracker: Tracker | None,
    *,
    unwinding: bool,
) -> None:
    """Release a seed's saver thread and tracker, crash path included.

    Both own background workers that outlive the epoch loop, and both have
    a documented reason to be closed deterministically:

    - `CheckpointSaver`'s docstring requires a ``try/finally`` --
      without one a crash orphans pending saves and leaks the executor
      thread.
    - An unclosed tracker leaves its sender flushing on its own
      schedule; `Tracker.close` bounds the wait so the
      seed boundary stays prompt, and it matters *most* on the crash path:
      a run that died in tmux should not also stall on its way out.

    When ``unwinding`` (an exception is already in flight) a shutdown
    failure is logged rather than raised, so it cannot replace the original
    traceback with a less informative one.
    """
    try:
        ckpt_saver.shutdown()
    except Exception as e:
        if not unwinding:
            raise
        logger.warning(f"Checkpoint saver shutdown failed while unwinding: {type(e).__name__}: {e}")
    finally:
        # Runs even when the saver error re-raises: a run left open would
        # trade a clean failure for an unbounded flush at exit.
        if tracker is not None:
            tracker.close()


@final
@dataclass(frozen=True)
class _Depletion:
    """One epoch's thinned training graph under ``train.graph_dropout``, and
    the features and tables read on it (``config.GraphDropout`` says why).

    Built once per run from what the thinning needs -- the undirected
    training edges, the positives, the inventory and the plans -- and asked
    once per epoch for a fresh draw from the seed's stream.
    """

    vertex_fraction: float
    edge_fraction: float
    train_edge_index_ud: Tensor
    train_pos: Tensor
    num_nodes: int
    vephormer_cfg: VephormerConfig
    plans: _ContextPlans | None
    cluster: Cluster

    def thin(self) -> tuple[FeaturePrecompute, _FeatureFn, TokenFeatures, _ContextTables | None]:
        """A thinned graph, its feature function, the positives' features on
        it and its context tables. Nothing is memoized: a thinned graph is
        one epoch's. The draw is the main process's, so every process thins
        the same graph."""
        row, col = self.train_edge_index_ud
        upper = row < col
        pairs = torch.stack([row[upper], col[upper]])
        depleted = self.cluster.from_main(lambda: torch.rand(self.num_nodes) < self.vertex_fraction)
        within = depleted[pairs[0]] & depleted[pairs[1]]
        hidden = self.cluster.from_main(lambda: torch.rand(pairs.size(1)) < self.edge_fraction)
        keep = ~(within & hidden)
        thinned = to_undirected(pairs[:, keep], num_nodes=self.num_nodes)
        pre = FeaturePrecompute(
            _build_adj_csr(thinned, self.num_nodes),
            self.num_nodes,
            densify_adj=self.vephormer_cfg.densify_adj,
            dense_threshold_bytes=self.vephormer_cfg.dense_threshold_bytes,
        )
        feat_fn = _make_feature_fn(pre, self.vephormer_cfg, None, self.cluster)
        positives = feat_fn(self.train_pos, "training positives on the thinned graph", memo=False)
        tables = _context_tables(self.vephormer_cfg, pre, self.num_nodes, self.plans, None)
        return pre, feat_fn, positives, tables


def _valid_precompute(
    vephormer_cfg: VephormerConfig, data: LinkPredictionData, pre: FeaturePrecompute
) -> FeaturePrecompute:
    """The precompute the validation sets read: ``pre`` itself, and one on
    every training row under ``data.train_slice``, whose training graph holds
    only the rows before the slice. Identity is the signal, as for
    `_test_precompute`."""
    if data.held_pos is None:
        return pre
    valid_edge_index_ud = to_undirected(data.valid_rows[0].t(), num_nodes=data.num_nodes)
    logger.info(
        f"Validation graph: every training row, {valid_edge_index_ud.size(1) // 2:,} undirected "
        "edges; training reads the rows before the slice"
    )
    return FeaturePrecompute(
        _build_adj_csr(valid_edge_index_ud, data.num_nodes),
        data.num_nodes,
        densify_adj=vephormer_cfg.densify_adj,
        dense_threshold_bytes=vephormer_cfg.dense_threshold_bytes,
    )


def _eval_graph_state(
    vephormer_cfg: VephormerConfig,
    data: LinkPredictionData,
    pre: FeaturePrecompute,
    other: FeaturePrecompute,
    rows: RecordRows,
    context_plans: _ContextPlans | None,
    feature_cache: FeatureCache | None,
) -> dict[str, Tensor | None] | None:
    """The ball's state on an evaluation graph other than the training one,
    or ``None`` where the two are one graph or the model holds none."""
    if other is pre or context_plans is None:
        return None
    return _graph_state_of(
        other,
        _context_tables(vephormer_cfg, other, data.num_nodes, context_plans, feature_cache),
        _record_state(vephormer_cfg, rows, data.num_nodes, other),
    )


def _test_precompute(
    config: ExperimentConfig,
    vephormer_cfg: VephormerConfig,
    data: LinkPredictionData,
    train_edge_index_ud: Tensor,
    pre: FeaturePrecompute,
) -> FeaturePrecompute:
    """The precompute the test sets read: ``pre`` itself under
    ``data.test_graph: train``, and a second one on the training graph with
    the validation edges added under ``train+valid``.

    Identity is the signal downstream: a caller compares the result against
    ``pre`` with ``is`` to know whether there is a second graph at all, so
    the training case returns the same object rather than an equal one.
    """
    match config.data.test_graph:
        case "train":
            return pre
        case "train+valid":
            test_edge_index_ud = train_and_valid_edges(
                train_edge_index_ud, data.test_added_rows, data.num_nodes
            )
            logger.info(
                "Test graph: training plus validation edges, "
                f"{test_edge_index_ud.size(1) // 2:,} undirected edges against the training "
                f"graph's {train_edge_index_ud.size(1) // 2:,}; validation reads the training graph"
            )
            return FeaturePrecompute(
                _build_adj_csr(test_edge_index_ud, data.num_nodes),
                data.num_nodes,
                densify_adj=vephormer_cfg.densify_adj,
                dense_threshold_bytes=vephormer_cfg.dense_threshold_bytes,
            )
        case unreachable:
            assert_never(unreachable)


_NO_RECORDS: Final[dict[str, Tensor | None]] = {
    "pair_records": None,
    "record_years": None,
    "vertex_years": None,
    "history_keys": None,
    "history_gaps": None,
    "history_weights": None,
    "edge_history": None,
}


def _record_state(
    vephormer_cfg: VephormerConfig, rows: RecordRows, num_nodes: int, pre: FeaturePrecompute
) -> dict[str, Tensor | None]:
    """The records a graph holds as the ball model reads them, where
    ``model.pair_records``, ``model.vertex_recency`` or ``model.edge_history``
    asks for them: the training positives for the training graph, those and
    the validation positives for the test graph under
    ``data.test_graph: train+valid``. ``pre`` is that graph, whose every edge
    the edge history reads."""
    dated = vephormer_cfg.vertex_recency or vephormer_cfg.context_recency
    if (dated or vephormer_cfg.edge_history) and rows.years is None:
        raise ValueError("records read by year on rows whose years the dataset did not load.")
    state = dict(_NO_RECORDS)
    if vephormer_cfg.pair_records or dated:
        state.update(record_state(rows.pairs, rows.years if dated else None, num_nodes))
    if vephormer_cfg.edge_history:
        if rows.years is None or rows.weights is None:
            raise ValueError("model.edge_history on rows whose weights the dataset did not load.")
        state.update(
            edge_history_state(
                rows.pairs,
                rows.years,
                rows.weights,
                num_nodes,
                pre.adj_csr.crow_indices().cpu(),
                pre.adj_csr.col_indices().cpu().to(torch.long),
            )
        )
    return state


def _graph_state_of(
    pre: FeaturePrecompute, tables: _ContextTables | None, records: dict[str, Tensor | None]
) -> dict[str, Tensor | None]:
    """What ``SubgraphVephormer.set_graph`` takes, from a precompute, its
    tables and its records -- the same tensors ``_build_subgraph_model`` hands
    the constructor."""
    return {
        **records,
        "adj_crow": pre.adj_csr.crow_indices().cpu(),
        "adj_col": pre.adj_csr.col_indices().cpu().to(torch.long),
        "degree": pre.deg.reshape(-1).to(torch.float32).cpu(),
        "vertex_table": None if tables is None else tables.vertex,
        "edge_table": None if tables is None else tables.edge,
        "edge_row": None if tables is None else tables.edge_row,
    }


def _ball_model(model: nn.Module) -> SubgraphVephormer | None:
    """The ball model under its wraps, or ``None`` for the three-token model,
    which holds no graph."""
    inner = unwrap_model(model)
    return inner if isinstance(inner, SubgraphVephormer) else None


@final
@dataclass(frozen=True)
class _SeedResume:
    """A seed's resume point, as ``checkpoints/resume.pt`` holds it.

    Everything the epoch loop owns and cannot rebuild: the parameters and
    the optimizer's moments, the scheduler's step, the main process's RNG
    streams, the early stopper's counters, the seed's scores so far and its
    accounting. What the loop can rebuild -- the per-seed negatives, the
    standardization, the tables -- it rebuilds by re-running the phases
    before the loop under the same seed, which is why a resume re-executes
    them rather than storing their outputs.
    """

    epoch: int
    model_state: dict
    optimizer_state: dict
    scheduler_state: dict
    rng: dict
    """``torch`` and ``cuda`` generator states, ``python`` and ``numpy``, all
    the main process's; the other processes reseed their CUDA streams from
    the epoch, since their dropout masks are theirs alone."""
    stopper_best_valids: dict[str, float]
    stopper_kill_counts: dict[str, int]
    best_valids: dict[str, float]
    run_loggers: dict[str, dict[str, dict]]
    epochs_run: int
    epoch_secs: tuple[float, ...]
    eval_secs: tuple[float, ...]
    neg_feature_sec: float
    draw_kernel_secs: dict[str, float]
    seed_elapsed_sec: float
    ckpt_snapshot_sec: float
    ckpt_async_sec: float
    pool_refresh: dict | None
    """Under ``per_epoch_pool``, the main process's ``torch`` RNG state just
    before the last pool draw and that draw's epoch, so a resume redraws the
    same pool edges instead of storing gigabytes of them; ``None`` while the
    initial pool stands."""
    weight_average: list[Tensor] | None = None
    """The parameter average under ``train.weight_ema``, the live parameters
    being ``model_state``; ``None`` without one."""


def _serialize_loggers(run_loggers: dict[str, dict[str, RunLogger]]) -> dict[str, dict[str, dict]]:
    return {
        setting: {
            key: {
                "results": list(logger_.results),
                "epochs": list(logger_.epochs),
                "lower_is_better": logger_.lower_is_better,
            }
            for key, logger_ in metrics.items()
        }
        for setting, metrics in run_loggers.items()
    }


def _deserialize_loggers(
    serialized: dict[str, dict[str, dict]],
) -> dict[str, dict[str, RunLogger]]:
    loggers: dict[str, dict[str, RunLogger]] = {}
    for setting, metrics in serialized.items():
        loggers[setting] = {}
        for key, state in metrics.items():
            logger_ = RunLogger(lower_is_better=state["lower_is_better"])
            for result, epoch in zip(state["results"], state["epochs"], strict=True):
                logger_.add(tuple(result), epoch)
            loggers[setting][key] = logger_
    return loggers


def _rng_state(device: torch.device) -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _restore_rng(
    state: dict, *, device: torch.device, cluster: Cluster, seed: int, epoch: int
) -> None:
    """The main process takes its streams back exactly; another process
    reseeds its CUDA stream from the epoch, as `_train_one_seed` first seeded
    it from its rank, since only its own dropout masks read it."""
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if device.type != "cuda":
        return
    if cluster.is_main and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
        return
    torch.cuda.manual_seed(seed + cluster.rank + 1_000_003 * epoch)


def _last_interval(train: TrainConfig) -> int:
    """The last tick interval a seed trains to (`TrainConfig.last_epoch`); the
    schedule's horizon is ``epochs`` either way."""
    return train.last_epoch() * train.evals_per_epoch


def _honoured_stop(output_dir: Path, interval: int, evals_per_epoch: int) -> tuple[int, int] | None:
    """``(epoch, requested)`` where the run's `StopRequest` stops the seed at this
    tick: an epoch boundary at or past the epoch it names, so the seed closes as
    ``train.stop_epoch`` at that epoch would close it."""
    epoch, within = divmod(interval, evals_per_epoch)
    if within:
        return None
    request = read_stop_request(output_dir)
    if request is None or epoch < request.epoch:
        return None
    return epoch, request.epoch


def _train_one_seed(
    *,
    seed: int,
    config: ExperimentConfig,
    model: nn.Module,
    device: torch.device,
    bundle: _FeatureBundle,
    final_storage: torch.device,
    feat_fn: _FeatureFn,
    sample_neg: _NegSampler,
    draws: _SharedDraws,
    n_train_pos: int,
    active_settings: list[str],
    es_thresholds: dict[str, int],
    output_dir: Path,
    history_file: IO[str] | None,
    provenance: RunProvenance,
    run_name: str,
    train_autocast_dtype: torch.dtype | None,
    eval_autocast_dtype: torch.dtype | None,
    pool_feats: TokenFeatures | None,
    depletion: _Depletion | None,
    test_graph: dict[str, Tensor | None] | None,
    valid_graph: dict[str, Tensor | None] | None,
    cluster: Cluster,
    site: Site,
    heartbeat: Heartbeat,
    resume: _SeedResume | None,
    deadline: float | None,
) -> _SeedOutcome:
    """Train the run's seed to completion, to its early stop, or to the deadline.

    ``resume`` continues the seed from its resume point; ``deadline`` is the
    Unix time this process must be gone by, past which the seed suspends
    after the last tick that fits.

    ``test_graph`` and ``valid_graph`` are what the ball model reads for the
    test and validation sets where that is not the training graph
    (``data.test_graph``, ``data.train_slice``), as ``set_graph`` takes it;
    ``None`` otherwise.

    The model is re-initialized rather than rebuilt, so the standardization
    buffers and the node-feature buffer stand while every learnable tensor is
    drawn from ``init_seed(seed)``.

    ``pool_feats`` is the initial train-neg pool under ``per_epoch_pool``, the
    driver holding no other reference to it, so the first refresh drops it
    before drawing its successor and one pool is resident at a time.

    The record is the main process's: ``history_file`` is open there and
    ``None`` elsewhere, where the tick scores the process's shard and takes
    the stop decision the main process broadcasts.
    """
    if cluster.is_main == (history_file is None):
        raise ValueError("the history file is open on the main process and only there.")
    logger.info(f"=== Seed {seed} ===")
    heartbeat.phase("training")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _log_seed_memory(f"seed {seed} start", device)

    tracker = (
        site.open_tracker(
            dataset=config.data.dataset_name,
            arm=config.source_config_stem or run_name,
            seed=seed,
            config=config.model_dump(),
            provenance=provenance,
            run_dir=output_dir,
        )
        if config.trackio_enabled and cluster.is_main
        else None
    )
    init_seed(seed)
    unwrap_model(model).reset_parameters()
    # The wrapper synchronized the parameters when it was built, not now.
    cluster.sync_parameters(model)
    if device.type == "cuda" and cluster.world_size > 1:
        # The same seed everywhere would give every process the dropout mask
        # of every other; the offset leaves the main process's stream as a
        # single process's.
        torch.cuda.manual_seed(seed + cluster.rank)
    match config.train.optimizer:
        case "adamw":
            optim_cls = torch.optim.AdamW
        case "adam":
            optim_cls = torch.optim.Adam
        case unreachable:
            assert_never(unreachable)
    optimizer = optim_cls(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    scheduler = _make_lr_scheduler(
        optimizer=optimizer,
        config=config,
        n_train_pos=n_train_pos,
        log_schedule=True,
    )
    ckpt_saver = CheckpointSaver(
        config.train.checkpoint
        if cluster.is_main
        else config.train.checkpoint.model_copy(update={"enabled": False}),
        output_dir / CHECKPOINT_DIR,
        optimizer=optimizer,
    )

    resample = config.train.train_neg_resample
    n_train_neg = config.train.negatives_per_positive * n_train_pos
    train_loader: DataLoader | None = None
    # The pool: the initial one, replaced on each refresh by a freshly
    # sampled and recomputed one.
    seed_pool_feats: TokenFeatures | None = pool_feats
    del pool_feats
    seed_start = time.monotonic()
    neg_feature_sec = 0.0
    epoch_secs: list[float] = []
    eval_secs: list[float] = []
    draw_kernel_secs: dict[str, float] = {}
    # Every draw this seed makes is one phase, however many blocks it takes.
    collect_draw = partial(collect_kernel_timings, draw_kernel_secs, phase=_PHASE_TRAIN_NEG)
    holder = _QueryRowHolder.of(model, depletion, draws.cache, cluster)

    if resample == "per_seed":
        logger.info(f"  Computing training-negative features: {n_train_neg} edges")
        neg_started = time.monotonic()
        with collect_draw():
            neg_feats, neg_labels = _fresh_negatives(
                n=n_train_neg,
                feat_fn=feat_fn,
                sample_neg=sample_neg,
                final_storage=final_storage,
                seed_draw=(draws, seed),
            )
        if holder is not None:
            holder.hold("train_neg", neg_feats)
        seed_draw_sec = time.monotonic() - neg_started
        neg_feature_sec += seed_draw_sec
        logger.info(f"  Training-negative features: {seed_draw_sec:.1f}s")
        train_loader = _build_train_loader(
            train_pos_feats=bundle.train_pos_feats,
            train_pos_labels=bundle.train_pos_labels,
            neg_feats=neg_feats,
            neg_labels=neg_labels,
            batch_size=config.train.batch_size,
            final_storage=final_storage,
            device=device,
            cluster=cluster,
            evals_per_epoch=config.train.evals_per_epoch,
            seed=seed,
        )
        # The loader's cat dataset owns its own storage; drop the sources so
        # they do not stay resident for the whole seed.
        del neg_feats, neg_labels

    run_loggers: dict[str, dict[str, RunLogger]] = {setting: {} for setting in active_settings}
    best_valids: dict[str, float] = {setting: float("-inf") for setting in active_settings}
    stopper = _EarlyStopper(es_thresholds)
    epochs_run = 0
    # The loop counts tick intervals, which are epochs at one eval an epoch;
    # `epoch_position` is what a log line or a record calls the epoch.
    last_interval = _last_interval(config.train)
    start_epoch = 1
    seed_elapsed_carry = 0.0
    # The main process's ``torch`` RNG state before the last pool draw, and
    # that draw's epoch: what a resume replays the pool from.
    pool_refresh: dict | None = None
    average = (
        None
        if config.train.weight_ema is None
        else _ParameterAverage(unwrap_model(model), config.train.weight_ema)
    )
    if resume is not None:
        # Everything before this point ran as the first process did, under
        # the same seed, so the negatives it drew are the same negatives; from
        # here the loop's own state is the resume point's.
        start_epoch = resume.epoch + 1
        unwrap_model(model).load_state_dict(resume.model_state, strict=True)
        cluster.sync_parameters(model)
        if average is not None:
            if resume.weight_average is None:
                raise ValueError(
                    "the run averages its parameters (train.weight_ema) and the resume point "
                    "holds no average."
                )
            average.load(resume.weight_average)
        optimizer.load_state_dict(resume.optimizer_state)
        scheduler.load_state_dict(resume.scheduler_state)
        run_loggers = _deserialize_loggers(resume.run_loggers)
        best_valids = dict(resume.best_valids)
        stopper.best_valids = dict(resume.stopper_best_valids)
        stopper.kill_counts = dict(resume.stopper_kill_counts)
        epochs_run = resume.epochs_run
        epoch_secs = list(resume.epoch_secs)
        eval_secs = list(resume.eval_secs)
        neg_feature_sec = resume.neg_feature_sec
        draw_kernel_secs.update(resume.draw_kernel_secs)
        ckpt_saver.snapshot_time_sec = resume.ckpt_snapshot_sec
        ckpt_saver.async_time_sec = resume.ckpt_async_sec
        seed_elapsed_carry = resume.seed_elapsed_sec
        seed_start -= seed_elapsed_carry
        if resume.pool_refresh is not None and resample == "per_epoch_pool":
            pool_refresh = resume.pool_refresh
            pool_size = config.train.train_neg_pool_factor * n_train_pos
            logger.info(
                f"  Redrawing the train-neg pool of epoch {pool_refresh['epoch']} "
                f"(size={pool_size:,}) for the resume"
            )
            torch.set_rng_state(pool_refresh["rng"])
            seed_pool_feats = None
            pool_edges = sample_neg(pool_size)
            with collect_draw():
                new_pool = feat_fn(pool_edges, "training-negative pool", memo=False)
            if final_storage.type == "cuda":
                new_pool = new_pool.to(final_storage)
            seed_pool_feats = new_pool
            del pool_edges, new_pool
        _restore_rng(resume.rng, device=device, cluster=cluster, seed=seed, epoch=resume.epoch)
        logger.info(
            f"  Resumed seed {seed} after epoch {resume.epoch} "
            f"({seed_elapsed_carry / 3600:.2f} h spent before this process)"
        )

    # The graph the run validates on, taken from the model before any epoch
    # thins it and before any tick swaps the test graph in; the three-token
    # model holds none.
    ball = _ball_model(model)
    if holder is not None:
        holder.hold("train_pos", bundle.train_pos_feats)
        # The sets an eval tick reads on the training graph; a set read on
        # another graph runs the pass there.
        for setting, pack in bundle.eval_features.items():
            if valid_graph is None:
                holder.hold(f"{setting}/valid_pos", pack.valid_pos_feats)
                holder.hold(f"{setting}/valid_neg", pack.valid_neg_feats)
            if test_graph is None:
                holder.hold(f"{setting}/test_pos", pack.test_pos_feats)
                holder.hold(f"{setting}/test_neg", pack.test_neg_feats)
        if seed_pool_feats is not None:
            neg_feature_sec += holder.hold("train_neg_pool", seed_pool_feats)
    swaps_graph = depletion is not None or test_graph is not None or valid_graph is not None
    full_graph = ball.graph_state() if ball is not None and swaps_graph else None
    eval_graphs = (
        _EvalGraphs.on_device(ball, valid_graph, test_graph, device)
        if ball is not None
        and full_graph is not None
        and (test_graph is not None or valid_graph is not None)
        else None
    )

    dense_cells = (
        _dense_query_edge_cells(ball, cluster)
        if config.train.loss is TrainLossName.ADJACENCY_BCE
        else None
    )

    def _evaluator(settings: list[str]) -> dict[str, dict[str, tuple[float, float, float]]]:
        if ball is not None and full_graph is not None:
            ball.set_graph(full_graph)
        return _evaluate(
            model,
            bundle.eval_features,
            settings,
            device,
            config.train.eval_batch_size,
            eval_autocast_dtype,
            cluster,
            eval_graphs,
        )

    # The epoch loop owns two background workers (the checkpoint saver's
    # executor thread and the tracker's sender). A crash
    # here -- CUDA OOM being the realistic one -- must still release them;
    # see _close_seed_resources.
    seed_completed = False
    diverged_at: int | None = None
    suspended_at: int | None = None
    stopped_on_request: tuple[int, int] | None = None
    last_loss: float | None = None
    try:
        for epoch in range(start_epoch, last_interval + 1):
            # The epoch boundary of the sketch's cadence; nothing where the
            # draw is per forward.
            if ball is not None and ball.probes is not None:
                ball.probes.redraw()
            neg_started = time.monotonic()
            match resample:
                case "per_seed":
                    # The loader was built once before the epoch loop; a
                    # per-seed draw needs nothing per epoch.
                    pass
                case "per_epoch":
                    # Release the previous epoch's loader (and its cat dataset)
                    # before allocating this epoch's, so two 2 x n_train_pos
                    # datasets are never resident together.
                    train_loader = None
                    epoch_feat_fn = feat_fn
                    epoch_pos_feats = bundle.train_pos_feats
                    if depletion is not None:
                        # This epoch's graph: the positives, the negatives and,
                        # for the ball model, the draw and the tables all read
                        # the thinned one; evaluation switches back.
                        with collect_draw():
                            thin_pre, epoch_feat_fn, epoch_pos_feats, thin_tables = depletion.thin()
                        if final_storage.type == "cuda":
                            epoch_pos_feats = epoch_pos_feats.to(final_storage)
                        if ball is not None:
                            ball.set_graph(_graph_state_of(thin_pre, thin_tables, _NO_RECORDS))
                        logger.info(
                            f"  Thinned graph: {thin_pre.adj_csr.col_indices().numel() // 2:,} "
                            f"of {n_train_pos:,} training edges kept"
                        )
                        del thin_pre, thin_tables
                    with collect_draw():
                        neg_feats, neg_labels = _fresh_negatives(
                            n=n_train_neg,
                            feat_fn=epoch_feat_fn,
                            sample_neg=sample_neg,
                            final_storage=final_storage,
                            seed_draw=None,
                        )
                    train_loader = _build_train_loader(
                        train_pos_feats=epoch_pos_feats,
                        train_pos_labels=bundle.train_pos_labels,
                        neg_feats=neg_feats,
                        neg_labels=neg_labels,
                        batch_size=config.train.batch_size,
                        final_storage=final_storage,
                        device=device,
                        cluster=cluster,
                        evals_per_epoch=config.train.evals_per_epoch,
                        seed=seed,
                    )
                    del neg_feats, neg_labels, epoch_pos_feats
                case "per_epoch_pool":
                    refresh_every = config.train.train_neg_pool_refresh_every
                    if refresh_every != "never" and epoch > 1 and (epoch - 1) % refresh_every == 0:
                        pool_size = config.train.train_neg_pool_factor * n_train_pos
                        logger.info(
                            f"  Refreshing train-neg pool at epoch {epoch} "
                            f"(every {refresh_every} epochs, "
                            f"factor={config.train.train_neg_pool_factor}, size={pool_size:,})"
                        )
                        # Drop the outgoing pool BEFORE computing the new one, so
                        # two pools are never resident together. (Freeing the
                        # initial one only reclaims memory on the GPU path, where
                        # Phase 3 gave it its own storage; on the CPU path it is a
                        # view into the union bundle either way.)
                        seed_pool_feats = None
                        pool_refresh = {"rng": torch.get_rng_state(), "epoch": epoch}
                        pool_edges = sample_neg(pool_size)
                        with collect_draw():
                            new_pool = feat_fn(pool_edges, "training-negative pool", memo=False)
                        if final_storage.type == "cuda":
                            new_pool = new_pool.to(final_storage)
                        seed_pool_feats = new_pool
                        del pool_edges, new_pool
                        if holder is not None:
                            holder.ball.release_query_rows("train_neg_pool")
                            holder.hold("train_neg_pool", seed_pool_feats)
                    assert seed_pool_feats is not None
                    # Index-gather an n_train_neg-sized subset. ``randperm`` uses the
                    # global RNG seeded at seed start, so each seed gets an
                    # independent sequence of per-epoch subsets, each sampled without
                    # replacement within the epoch.
                    neg_idx = cluster.from_main(
                        partial(_random_prefix, seed_pool_feats.batch_size, n_train_neg)
                    )
                    train_loader = None  # release before the gather + cat allocate
                    neg_feats = seed_pool_feats[neg_idx]
                    neg_labels = torch.zeros(neg_idx.size(0), device=final_storage)
                    train_loader = _build_train_loader(
                        train_pos_feats=bundle.train_pos_feats,
                        train_pos_labels=bundle.train_pos_labels,
                        neg_feats=neg_feats,
                        neg_labels=neg_labels,
                        batch_size=config.train.batch_size,
                        final_storage=final_storage,
                        device=device,
                        cluster=cluster,
                        evals_per_epoch=config.train.evals_per_epoch,
                        seed=seed,
                    )
                    del neg_idx, neg_feats, neg_labels
                case unreachable:
                    assert_never(unreachable)

            # Everything the match arms above may have done: a fresh draw,
            # a pool refresh, a gather. Zero under ``per_seed``, whose draw
            # happened once before the loop.
            neg_sec = time.monotonic() - neg_started
            neg_feature_sec += neg_sec

            assert train_loader is not None
            _set_loader_epoch(train_loader, epoch)
            train_started = time.monotonic()
            if config.train.loss is TrainLossName.ADJACENCY_BCE:
                assert ball is not None
                mean_loss = _train_dense_epoch(
                    ball=ball,
                    cells=dense_cells,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    average=average,
                )
            else:
                mean_loss = _train_epoch(
                    model=model,
                    train_loader=train_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    device=device,
                    final_storage=final_storage,
                    autocast_dtype=train_autocast_dtype,
                    cluster=cluster,
                    average=average,
                )
            # ``_train_epoch`` ends in a ``.item()``, so the device is
            # synchronized here and the wall time is the epoch's own.
            train_sec = time.monotonic() - train_started
            epoch_sec = neg_sec + train_sec
            epoch_secs.append(epoch_sec)
            epochs_run += 1
            position = epoch_position(epoch, config.train.evals_per_epoch)
            if not math.isfinite(mean_loss):
                # The mean is reduced across processes, so every process
                # sees the same non-finite value and breaks together. Under
                # Adam the parameters are already non-finite, so the seed
                # cannot recover; its budget goes to the next seed.
                diverged_at = epoch
                logger.error(f"  Epoch {format_epoch(position)} | Loss {mean_loss} | diverged")
                break
            last_loss = mean_loss
            epoch_line = (
                f"  Epoch {format_epoch(position)} | Loss {mean_loss:.4f} | {epoch_sec:.1f}s"
            )
            if round(neg_sec, 1) > 0.0:
                # Only where the epoch drew negatives; a constant "neg 0.0s"
                # on every ``per_seed`` line would say nothing every time.
                epoch_line += f" (train {train_sec:.1f}s, neg {neg_sec:.1f}s)"
            logger.info(epoch_line)

            # ``None`` omits the LR from the log line when no schedule moves it.
            tick_lr = (
                optimizer.param_groups[0]["lr"] if config.train.lr_schedule != "none" else None
            )
            with average.swapped() if average is not None else nullcontext():
                if history_file is not None:
                    tick = run_eval_tick(
                        epoch=epoch,
                        loss=mean_loss,
                        seed=seed,
                        active_settings=active_settings,
                        config=config,
                        evaluator=_evaluator,
                        run_loggers=run_loggers,
                        best_valids_per_setting=best_valids,
                        stopper=stopper,
                        ckpt_saver=ckpt_saver,
                        ckpt_modules={"model": unwrap_model(model)},
                        history_file=history_file,
                        tracker=tracker,
                        epoch_sec=epoch_sec,
                        seed_start=seed_start,
                        heartbeat=heartbeat,
                        lr=tick_lr,
                    )
                else:
                    # The main process's tick evaluates through the same collective,
                    # so this process scores its shard on the same settings and
                    # records nothing.
                    tick = _shard_eval_tick(epoch, active_settings, config, _evaluator)
            if tick.ran:
                eval_secs.append(tick.eval_sec)
            if cluster.from_main_object(tick.stop):
                break
            # The resume point follows the tick's rows and files, so the record
            # is never ahead of it by more than a kill can lose: one tick.
            if tick.snapshot is not None:
                ckpt_saver.save_resume(
                    _resume_payload(
                        epoch=epoch,
                        snapshot=tick.snapshot,
                        scheduler=scheduler,
                        device=device,
                        run_loggers=run_loggers,
                        best_valids=best_valids,
                        stopper=stopper,
                        epochs_run=epochs_run,
                        epoch_secs=epoch_secs,
                        eval_secs=eval_secs,
                        neg_feature_sec=neg_feature_sec,
                        draw_kernel_secs=draw_kernel_secs,
                        seed_elapsed_sec=time.monotonic() - seed_start,
                        ckpt_saver=ckpt_saver,
                        pool_refresh=pool_refresh,
                        average=average,
                        model=model,
                    )
                )
            stop = cluster.from_main_object(
                _honoured_stop(output_dir, epoch, config.train.evals_per_epoch)
                if cluster.is_main and tick.snapshot is not None
                else None
            )
            if stop is not None:
                stopped_on_request = stop
                logger.info(
                    f"  Stopping after epoch {stop[0]} on the run's request to stop at epoch "
                    f"{stop[1]}; the seed closes at its best checkpoint."
                )
                break
            # Decided only where a resume point was just written, so the seed
            # suspends exactly where it continues from and runs no epoch twice.
            suspend = cluster.from_main_object(
                tick.snapshot is not None and past_deadline(deadline, epoch_secs, eval_secs)
            )
            if suspend:
                suspended_at = epoch
                logger.info(
                    f"  Suspending after epoch {epoch}: the next epoch would run past the "
                    f"deadline. Resume with `train-link --resume {output_dir}`."
                )
                heartbeat.phase("suspended")
                break

        seed_completed = True
    finally:
        _close_seed_resources(ckpt_saver, tracker, unwinding=not seed_completed)

    # Release the seed's loader (and its worker processes) before reading
    # RSS, so the figure reflects what the run holds past the seed rather
    # than the seed's dataset copy.
    train_loader = None
    _log_seed_memory(f"seed {seed} end", device)

    return _SeedOutcome(
        run_loggers=run_loggers,
        diverged_at=diverged_at,
        suspended_at=suspended_at,
        stopped_on_request=stopped_on_request,
        last_loss=last_loss,
        epochs_run=epochs_run,
        ckpt_snapshot_sec=ckpt_saver.snapshot_time_sec,
        ckpt_async_sec=ckpt_saver.async_time_sec,
        neg_feature_sec=neg_feature_sec,
        epoch_secs=tuple(epoch_secs),
        eval_secs=tuple(eval_secs),
        draw_kernel_secs=draw_kernel_secs,
    )


def _resume_payload(
    *,
    epoch: int,
    snapshot: Snapshot,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
    run_loggers: dict[str, dict[str, RunLogger]],
    best_valids: dict[str, float],
    stopper: _EarlyStopper,
    epochs_run: int,
    epoch_secs: list[float],
    eval_secs: list[float],
    neg_feature_sec: float,
    draw_kernel_secs: dict[str, float],
    seed_elapsed_sec: float,
    ckpt_saver: CheckpointSaver,
    pool_refresh: dict | None,
    average: _ParameterAverage | None,
    model: nn.Module,
) -> dict:
    """The seed's resume point at this tick, as `_SeedResume` reads it back.

    Built on the training thread from the tick's own snapshot, so the model
    and optimizer states are the ones the tick's files carry and no second
    copy is taken; the saver writes it after them. Under a parameter average
    the tick's snapshot holds the average, so the live parameters are taken
    here and the average beside them.
    """
    if snapshot.optimizer_state is None:
        raise RuntimeError("a resume point needs the optimizer state; the snapshot has none.")
    return {
        "epoch": epoch,
        "model_state": snapshot.states["model"]
        if average is None
        else snapshot_states_cpu({"model": unwrap_model(model)})["model"],
        "weight_average": None if average is None else average.state(),
        "optimizer_state": snapshot.optimizer_state,
        "scheduler_state": scheduler.state_dict(),
        "rng": _rng_state(device),
        "stopper_best_valids": dict(stopper.best_valids),
        "stopper_kill_counts": dict(stopper.kill_counts),
        "best_valids": dict(best_valids),
        "run_loggers": _serialize_loggers(run_loggers),
        "epochs_run": epochs_run,
        "epoch_secs": tuple(epoch_secs),
        "eval_secs": tuple(eval_secs),
        "neg_feature_sec": neg_feature_sec,
        "draw_kernel_secs": dict(draw_kernel_secs),
        "seed_elapsed_sec": seed_elapsed_sec,
        "ckpt_snapshot_sec": ckpt_saver.snapshot_time_sec,
        "ckpt_async_sec": ckpt_saver.async_time_sec,
        "pool_refresh": pool_refresh,
    }


@final
@dataclass(frozen=True)
class _RunResume:
    """What a resumed run starts from: its seed's resume point where one was
    written, and the outcome record as the stopped process left it."""

    seed: _SeedResume | None
    outcome: RunOutcome


def _load_run_resume(run_dir: Path, *, closing: bool = False) -> _RunResume:
    """Read the run's outcome and its seed's resume point.

    A seed stopped before its first tick has no resume point and starts over
    in the same directory. ``closing`` also takes the seed where it was
    recorded killed or crashed, since a close trains nothing and reads only
    the resume point, which a process that died after writing it cannot have
    left half done; under a multi-process launch a stop signal reaches the
    driver as a crash. The seed's record is taken back to running, to be
    closed. A diverged seed stays terminal: its parameters went non-finite.

    Raises:
        RuntimeError: the run keeps no outcome, or its seed is terminal.
    """
    outcome = read_outcome(run_dir)
    if outcome is None:
        raise RuntimeError(f"{run_dir} keeps no {OUTCOME_FILE}; nothing to resume.")
    if not outcome.open and closing and outcome.seed.status in ("killed", "crashed"):
        outcome = outcome.with_seed(
            status="running", reason=None, last_finite=None, best_before=None
        )
    if not outcome.open:
        raise RuntimeError(f"{run_dir} is {outcome.status}: its seed is terminal.")
    payload = load_resume_state(run_dir / CHECKPOINT_DIR)
    seed = None if payload is None else _SeedResume(**payload)
    return _RunResume(seed=seed, outcome=outcome)


def _shard_eval_tick(
    epoch: int,
    active_settings: list[str],
    config: ExperimentConfig,
    evaluator: Callable[[list[str]], dict[str, dict[str, tuple[float, float, float]]]],
) -> EvalTickOutcome:
    """A process's share of the main process's eval tick: the same settings
    on the same epochs, scored and handed over, with the decision left to
    the main process."""
    settings = tick_settings(epoch, active_settings, config)
    if not settings:
        return EvalTickOutcome(ran=False, stop=False, eval_sec=0.0)
    eval_started = time.monotonic()
    evaluator(settings)
    return EvalTickOutcome(ran=True, stop=False, eval_sec=time.monotonic() - eval_started)


def _best_before(
    seed_loggers: dict[str, dict[str, RunLogger]], active_settings: list[str]
) -> dict[str, float] | None:
    """The primary setting's best validation before a divergence, with its epoch
    and test, from the first setting and metric that ticked; ``None`` where none did."""
    for setting in active_settings:
        for run_logger in seed_loggers.get(setting, {}).values():
            if run_logger.results:
                valid, test = run_logger.best_so_far()
                return {
                    "epoch": float(run_logger.best_valid_epoch()),
                    "valid": valid,
                    "test": test,
                }
    return None


def _score_pools(
    output_dir: Path,
    *,
    heartbeat: Heartbeat,
    record: RunOutcome,
    score_pool: bool,
    site: Site,
    publish: bool,
    feature_cache: FeatureCache | None,
    cluster: Cluster,
    deadline: float | None,
    two_hop_placement: TwoHopPlacement,
) -> None:
    """Phase 6: score each sampled setting's whole pool at the seed's selected
        checkpoints, so the record closes carrying the number a paper cites.

        A tick that samples a setting's positives ranks the epochs on a sample,
        and the record's primary is then that sample's. The pool's number is a
        second pass, and running it here rather than leaving it to a later
        command is the same argument publishing makes: a step that has to be
        remembered after a run of days is a step a record goes without.

    What is owed comes from `score.settings_owed`, which a chain's next link
        asks of the same record: nothing where the run samples no setting, since
        the ticks there already carry the pools; nothing where its seed did not
        close or kept no best checkpoint, there being no selected checkpoint to score;
        and nothing once the marker names every sampled setting. Asking through
        that one function rather than restating its conditions here is what keeps
        a link from queueing a pass the scorer would refuse, and this phase from
        skipping one the link would then queue.

        It is a no-op besides where the run suspended, the process that continues
        it scoring it instead, and under ``--no-score-pool``.

        `score.score_run` is called on the finished record rather than on what
        this process still holds, so the automatic path and
        ``train-link --score <run_dir>`` are one call and cannot drift. It costs
        a rebuild of the phases before the seed, which is minutes against
        the run it closes, and buys that the two paths are the same code.

        Every process runs it, as ``--score`` does, so the pool is scored over
        the devices the run trained on rather than on one of them. What is owed
        is the main process's reading of the record, broadcast: the record is
        the main process's to write, and the others reach this phase without
        waiting for its last write and publish, so a reading of their own finds
        the closing seed still running, skips the pass, and leaves the main
        process alone in the pass's first collective.

        Nothing here may fail the run: the seed is trained, recorded and
        published, and a pool that did not score is recovered by the command the
        log names. A signal is not caught, though -- a pool scoring killed at the
        terminal should end the process rather than read as a run that closed.
    """
    # Deferred: `score` imports this module, and the cycle is only a cycle at
    # import time.
    from vephormer.link_prediction.score import score_run, settings_owed

    if not score_pool:
        return
    if record.status == "suspended":
        # The run continues in another process, which scores it when it closes.
        return
    owed = cluster.from_main_call(lambda: settings_owed(output_dir))
    if not owed:
        return
    logger.info(f"Scoring the whole pool of {', '.join(owed)} at the selected checkpoints")
    heartbeat.phase("scoring the pool")
    try:
        outcome = score_run(
            output_dir,
            site=site,
            publish=publish,
            feature_cache=feature_cache,
            cluster=cluster,
            deadline=deadline,
            honour_skip=True,
            two_hop_placement=two_hop_placement,
        )
    except Exception as error:  # noqa: BLE001 - the boundary this phase exists to hold
        # Reported by the process that met it: a failure on one process alone
        # leaves the others waiting in a collective, and its line on stderr is
        # then the only account of why.
        if not cluster.is_main:
            logger.warning(
                f"Process {cluster.rank}: scoring the pool failed ({type(error).__name__}: {error})."
            )
            return
        logger.warning(
            f"Scoring the pool failed ({type(error).__name__}: {error}); the training record is "
            f"complete and the pool is recovered with `train-link --score {output_dir}`."
        )
        return
    if outcome == "suspended":
        logger.info(
            f"POOL_SCORING_SUSPENDED: the deadline ended it between parts; continue with "
            f"`train-link --score {output_dir}`."
        )
        return
    logger.info(f"POOL_SCORED: {outcome}")


def _close_at_resume_point(
    config: ExperimentConfig,
    run_resume: _RunResume,
    output_dir: Path,
    cluster: Cluster,
) -> ExperimentConfig:
    """The run's config and record capped at its seed's resume point, so the
    seed trains nothing and closes as a cap does.

    Raises:
        RuntimeError: the seed wrote no resume point, or stopped between the
            ticks of an epoch.
    """
    seed = run_resume.seed
    if seed is None:
        raise RuntimeError(f"{output_dir}'s seed wrote no resume point; there is nothing to close.")
    epoch, within = divmod(seed.epoch, config.train.evals_per_epoch)
    if within:
        raise RuntimeError(
            f"{output_dir} stopped at tick {seed.epoch}, inside an epoch; a cap counts epochs."
        )
    capped = config.model_copy(
        update={"train": config.train.model_copy(update={"stop_epoch": epoch})}
    )
    if cluster.is_main:
        record_close(output_dir, capped, epoch)
    logger.info(f"Closing the seed at its resume point, epoch {epoch}; nothing is trained.")
    return capped


def _record_seed(
    outcome: _SeedOutcome,
    *,
    record: RunOutcome,
    config: ExperimentConfig,
    active_settings: list[str],
    output_dir: Path,
    timing: dict,
    seed_sec: float,
    publish: bool,
    site: Site,
    cluster: Cluster,
) -> tuple[RunOutcome, ExperimentConfig, dict]:
    """The record of the seed as it ended -- suspended, diverged, or finished,
    capped where a stop request closed it -- and, finished, its results and
    its publish. Returns the outcome as written, the config as the record
    holds it, and the results grid, empty where the seed did not finish."""
    in_epochs = partial(epoch_position, evals_per_epoch=config.train.evals_per_epoch)
    if outcome.suspended_at is not None:
        # No results and no publish: the seed is not closed, and the next
        # process appends to this directory.
        record = record.with_seed(
            status="suspended", epochs=in_epochs(outcome.epochs_run), wall_sec=seed_sec
        )
        if cluster.is_main:
            write_outcome(output_dir, record)
        return record, config, {}
    if outcome.stopped_on_request is not None:
        # The record reads as the capped run it is.
        stopped, requested = outcome.stopped_on_request
        config = config.model_copy(
            update={"train": config.train.model_copy(update={"stop_epoch": stopped})}
        )
        record = cluster.from_main_object(
            record_stop(output_dir, config.model_dump(), record, stopped, requested)
            if cluster.is_main
            else None
        )
    if outcome.diverged_at is not None:
        record = record.with_seed(
            status="diverged",
            epochs=in_epochs(outcome.diverged_at),
            wall_sec=seed_sec,
            reason=f"non-finite loss at epoch {outcome.diverged_at}",
            last_finite=(
                None
                if outcome.last_loss is None
                else {"epoch": float(outcome.diverged_at - 1), "loss": outcome.last_loss}
            ),
            best_before=_best_before(outcome.run_loggers, active_settings),
        )
        # A failure is an outcome, published like a closed seed, and enters no statistic.
        if cluster.is_main:
            write_outcome(output_dir, record)
            if publish:
                site.publish(output_dir)
        return record, config, {}
    record = record.with_seed(
        status="finished", epochs=in_epochs(outcome.epochs_run), wall_sec=seed_sec
    )
    if not cluster.is_main:
        return record, config, {}
    write_outcome(output_dir, record)
    final_results = _save_results(outcome.run_loggers, active_settings, config, output_dir, timing)
    # As the seed closes: the record is complete at exactly this boundary.
    if publish:
        site.publish(output_dir)
    return record, config, final_results


def run_vephormer(
    config: ExperimentConfig,
    *,
    site: Site,
    publish: bool,
    score_pool: bool,
    feature_cache: FeatureCache | None,
    cluster: Cluster,
    resume_dir: Path | None = None,
    deadline: float | None = None,
    run_dir_file: Path | None = None,
    prepare_seeds: tuple[int, ...] | None = None,
    close: bool = False,
    two_hop_placement: TwoHopPlacement = "exact",
) -> dict:
    """Run a Vephormer experiment.

    ``prepare_seeds`` fills the feature cache and trains nothing: the phases
    before the seed run as they do for a run -- the bundle, the tables,
    the rows of ``M^2`` -- then each named seed's training negatives are drawn
    and featured, and the call returns an empty dict with no outcome record
    written. For a machine that computes what other machines will train on.

    ``resume_dir`` continues an existing run in its own directory from its
    seed's resume point (`_load_run_resume`); the phases before the seed run
    again, since their outputs are rebuilt rather than stored. ``deadline`` is
    the Unix time this process must be gone by: the seed suspends after the
    last tick that fits, its resume point written and ``outcome.json`` saying
    ``suspended``, and the call returns an empty dict. ``run_dir_file``
    receives the run directory's path as soon as it exists, for a job script
    that is started again to find what to resume. ``close``, with
    ``resume_dir``, closes the run's seed at its resume point instead of
    continuing it: the seed is
    capped at that epoch (``train.stop_epoch``), trains nothing, and finishes
    as a seed reaching its cap does, at a commit other than the recorded one
    if need be (`results.record_close` logs which).

    ``score_pool`` runs phase 6 below, and has no default for the same
    reason ``publish`` has none: a test or a notebook must not score by
    omission, where a launch should not have to remember to.

    ``publish`` has no default on purpose; `run_vephormer_graph` carries
    the argument. ``feature_cache`` likewise: it is where the feature
    passes are memoized (`.feature_cache`), which the CLI puts under the
    data directory and a test or a notebook leaves ``None``, since a memo
    written from there would be read by the next real run. ``cluster`` is
    the process's place in the launch (`vephormer_workbench.run.cluster`), which the
    CLI detects and a test or a notebook spells as ``Cluster.single()``.

    Under several processes the return value is the main process's; the
    others return an empty dict, having written nothing.

    Five phases, each owned by a helper above:

    1. Load the dataset, resolve the eval settings, build the adjacency.
    2. Compute every feature the run needs in one bundled propagation pass
       (`_compute_feature_bundle`), on CPU regardless of intended
       placement — this bounds the GPU compute peak and keeps a clean
       barrier between compute and training.
    3. Release the compute workspace (`_release_compute_workspace`)
       and place the features (`_place_features`) against what is
       actually free afterwards.
    4. Build and compile the model (`_build_model`).
    5. Train the seed (`_train_one_seed`) and record how it ended
       (`_record_seed`), its results written as it closes.
    6. Score each sampled setting's whole pool at the seed's selected
       checkpoints (`_score_pools`), where the run samples one.
    """
    # The model, its tables and its plans are built from the ball view, and the
    # record keeps the config as given.
    vephormer_cfg = config.model.ball_view()
    run_name = "vephormer"

    device = _resolve_device(config, cluster)
    # The run directory, its log sink and the provenance check are the main
    # process's; the rest learn where it is and write nothing there.
    log_id: int | None = None
    if cluster.is_main:
        opened = _setup_experiment_dir(
            config,
            run_name,
            resume_dir,
            results_root=site.results,
            closing=close,
            run_dir_file=run_dir_file,
        )
        output_dir, log_id, provenance = opened.path, opened.log_sink, opened.provenance
        record = (str(output_dir), provenance)
    else:
        record = None
    output_dir_str, provenance = cluster.from_main_object(record)
    output_dir = Path(output_dir_str)
    # Started before anything else the call does, so the phases below are
    # read against the whole run rather than against the seed's training, which
    # is where ``wall_total_sec`` starts and which on a large graph is a
    # minority of the wall clock.
    timer = PhaseTimer(Heartbeat(output_dir if cluster.is_main else None))
    try:
        logger.info(f"Using device: {device} ({cluster.describe()})")
        check_step_shares(config.train, cluster.world_size)
        if cluster.world_size > 1 or config.train.grad_accumulation > 1:
            accumulation = config.train.grad_accumulation
            logger.info(
                f"Batch: {config.train.batch_size} rows × {accumulation} micro-batches a step, "
                f"over {cluster.world_size} process(es), "
                f"{config.train.batch_size // cluster.world_size} rows each"
            )
        # Seed before any sampling ahead of the seed (the initial train-neg pool
        # and the standardization sample); the seed reseeds as it opens.
        init_seed(config.train.seed)

        # ---- Phase 1: data ------------------------------------------------------
        with timer.phase("data_load"):
            # Main first, since a dataset absent from disk is downloaded by
            # whoever loads it first.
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
            active_settings = _resolve_active_settings(config, data)

            heart_valid_neg: Tensor | None = None
            heart_test_neg: Tensor | None = None
            if "heart" in active_settings:
                heart_valid_neg, heart_test_neg = load_heart_negatives(
                    config.data.dataset_name,
                    data_dir=config.data.data_dir,
                    artifacts=site.artifacts,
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
            eval_edges = _resolve_eval_edges(
                data,
                active_settings,
                heart_valid_neg,
                heart_test_neg,
                config.data.tick_positives,
            )

            logger.info("Building CSR adjacency...")
            adj_csr = _build_adj_csr(train_edge_index_ud, data.num_nodes)
            logger.info("Building feature cache...")
            pre = FeaturePrecompute(
                adj_csr,
                data.num_nodes,
                densify_adj=vephormer_cfg.densify_adj,
                dense_threshold_bytes=vephormer_cfg.dense_threshold_bytes,
            )
            test_pre = _test_precompute(config, vephormer_cfg, data, train_edge_index_ud, pre)
            valid_pre = _valid_precompute(vephormer_cfg, data, pre)
        logger.info(
            f"FeaturePrecompute: densify_adj={vephormer_cfg.densify_adj} resolved to "
            f"{'dense' if pre._densify else 'sparse'} (n={data.num_nodes}, "
            f"dense (n,n) fp32 = {data.num_nodes**2 * 4 / 1024**3:.2f} GiB, "
            f"threshold = {vephormer_cfg.dense_threshold_bytes / 1024**3:.2f} GiB)"
        )
        logger.info(
            f"Per-token widths: u={vephormer_cfg.features.token_width('v')}, "
            f"v={vephormer_cfg.features.token_width('v')}, e={vephormer_cfg.features.token_width('e')}; "
            f"feature_compute_path={vephormer_cfg.feature_compute_path}, canonical={vephormer_cfg.canonical}"
        )
        logger.info("Resolved feature inventory:\n" + vephormer_cfg.features.describe())
        for line in check_katz_radius(vephormer_cfg.features, pre):
            logger.info(line)
        context_plans = _context_plans(vephormer_cfg)
        for line in context_plans.describe() if context_plans is not None else []:
            logger.info("Context tables onto the canonical: " + line)

        # ---- Phase 2: bundled feature compute (all CPU-resident) ----------------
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
        draws = _SharedDraws(feature_cache, pre, cluster)
        # Timed and attributed per kernel: the bundle is one propagation pass
        # over every edge set the run needs, and on a large graph it is hours.
        # The seed adds its own draws to this same dict under its own
        # phase, so the record shows a pass costing the same again for a
        # smaller edge set rather than one summed number that hides it.
        kernel_secs: dict[str, float] = {}
        with (
            timer.phase(_PHASE_FEATURE_BUNDLE),
            collect_kernel_timings(kernel_secs, phase=_PHASE_FEATURE_BUNDLE),
        ):
            bundle = _compute_feature_bundle(
                config=config,
                vephormer_cfg=vephormer_cfg,
                data=data,
                eval_edges=eval_edges,
                feat_fn=feat_fn,
                valid_feat_fn=valid_feat_fn,
                test_feat_fn=test_feat_fn,
                sample_neg=sample_neg,
                draws=draws,
                n_train_pos=n_train_pos,
            )

        # ---- Phase 3: release compute workspace, then place ---------------------
        with timer.phase("placement"):
            free_post = _release_compute_workspace(device)
            final_storage = _place_features(
                bundle=bundle,
                vephormer_cfg=vephormer_cfg,
                config=config,
                device=device,
                eval_edges=eval_edges,
                n_train_pos=n_train_pos,
                free_post=free_post,
            )

        # ---- Phase 4: model -----------------------------------------------------
        # A phase of its own: it runs the chunked kernels a third time (and a
        # fourth under ``v+e``), and inside model_build that cost would
        # read as construction.
        with (
            timer.phase(_PHASE_CONTEXT_TABLE),
            collect_kernel_timings(kernel_secs, phase=_PHASE_CONTEXT_TABLE),
            # Memoized, so the main process fills the memo and the rest read it;
            # the depletion path builds its tables unmemoized and unordered.
            cluster.main_first() if feature_cache is not None else nullcontext(),
        ):
            context_tables = _context_tables(
                vephormer_cfg, pre, data.num_nodes, context_plans, feature_cache
            )
            # The test graph's tables are its own pass, under the same phase.
            test_graph_state = _eval_graph_state(
                vephormer_cfg, data, pre, test_pre, data.test_rows, context_plans, feature_cache
            )
            valid_graph_state = _eval_graph_state(
                vephormer_cfg, data, pre, valid_pre, data.valid_rows, context_plans, feature_cache
            )

        with timer.phase("model_build"):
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

            train_autocast_dtype = torch.bfloat16 if config.train.train_autocast_bf16 else None
            eval_autocast_dtype = torch.bfloat16 if config.train.eval_autocast_bf16 else None
            if train_autocast_dtype is not None or eval_autocast_dtype is not None:
                logger.info(
                    f"Autocast: train={'bf16' if train_autocast_dtype else 'fp32'}, "
                    f"eval={'bf16' if eval_autocast_dtype else 'fp32'}"
                )
            if config.compile:
                _force_compile(model, bundle.train_pos_feats, device, train_autocast_dtype)

        depletion = (
            None
            if config.train.graph_dropout is None
            else _Depletion(
                vertex_fraction=config.train.graph_dropout.vertex_fraction,
                edge_fraction=config.train.graph_dropout.edge_fraction,
                train_edge_index_ud=train_edge_index_ud,
                train_pos=data.train_pos,
                num_nodes=data.num_nodes,
                vephormer_cfg=vephormer_cfg,
                plans=context_plans,
                cluster=cluster,
            )
        )
        if depletion is not None:
            logger.info(
                f"Graph dropout: each epoch {depletion.edge_fraction:.0%} of the training edges "
                f"within a random {depletion.vertex_fraction:.0%} of the vertices are hidden; "
                "evaluation on the full graph"
            )

        if prepare_seeds is not None:
            if feature_cache is None or config.train.train_neg_resample != "per_seed":
                raise ValueError(
                    "prepare_seeds fills the feature cache with each seed's negatives: it needs a "
                    "cache and train.train_neg_resample: per_seed."
                )
            for seed in prepare_seeds:
                with (
                    timer.phase(_PHASE_TRAIN_NEG),
                    collect_kernel_timings(kernel_secs, phase=_PHASE_TRAIN_NEG),
                ):
                    _fresh_negatives(
                        n=config.train.negatives_per_positive * n_train_pos,
                        feat_fn=feat_fn,
                        sample_neg=sample_neg,
                        final_storage=_CPU,
                        seed_draw=(draws, seed),
                    )
                logger.info(f"Prepared seed {seed}'s training negatives")
            logger.info(
                "Prepared; phases: "
                + ", ".join(f"{name}={seconds:.0f}s" for name, seconds in timer.phases().items())
            )
            return {}

        # ---- Phase 5: the seed ---------------------------------------------------
        seed = config.train.seed
        es_thresholds, es_log = resolve_early_stop(
            config.train, active_settings, config.train.epochs * config.train.evals_per_epoch
        )
        logger.info(es_log)
        in_epochs = partial(epoch_position, evals_per_epoch=config.train.evals_per_epoch)
        wall_start = time.monotonic()
        final_results: dict = {}
        run_resume: _RunResume | None = None
        if resume_dir is not None:
            # Every process reads the shared record; the payload is tens of
            # megabytes and the filesystem is the broadcast.
            run_resume = _load_run_resume(output_dir, closing=close)
            if close:
                config = _close_at_resume_point(config, run_resume, output_dir, cluster)
            logger.info(
                f"Resuming seed {seed}"
                + (
                    " from its first epoch"
                    if run_resume.seed is None
                    else " after epoch "
                    + format_epoch(
                        epoch_position(run_resume.seed.epoch, config.train.evals_per_epoch)
                    ).strip()
                )
            )
        seed_resume = None if run_resume is None else run_resume.seed
        timing: dict = make_timing(
            0,
            wall_start,
            0.0,
            0.0,
            timer=timer,
            epoch_secs=[],
            eval_secs=[],
            kernel_secs=kernel_secs,
        )
        resume_epoch = (
            None
            if run_resume is None
            else 0
            if seed_resume is None
            else epoch_position(seed_resume.epoch, config.train.evals_per_epoch)
        )
        history_sink = open_history(output_dir, resume_epoch) if cluster.is_main else nullcontext()
        record = (new_outcome(seed) if run_resume is None else run_resume.outcome).with_seed(
            status="running"
        )
        if cluster.is_main:
            write_outcome(output_dir, record)
        # The bundle lets go of the initial train-neg pool, so the seed's first
        # refresh frees it.
        pool_feats, bundle.neg_pool_feats = bundle.neg_pool_feats, None
        seed_started = time.monotonic()
        with history_sink as history_file:
            try:
                outcome = _train_one_seed(
                    site=site,
                    seed=seed,
                    config=config,
                    model=model,
                    device=device,
                    bundle=bundle,
                    final_storage=final_storage,
                    feat_fn=feat_fn,
                    sample_neg=sample_neg,
                    draws=draws,
                    n_train_pos=n_train_pos,
                    active_settings=active_settings,
                    es_thresholds=es_thresholds,
                    output_dir=output_dir,
                    history_file=history_file,
                    provenance=provenance,
                    run_name=run_name,
                    train_autocast_dtype=train_autocast_dtype,
                    eval_autocast_dtype=eval_autocast_dtype,
                    pool_feats=pool_feats,
                    depletion=depletion,
                    test_graph=test_graph_state,
                    valid_graph=valid_graph_state,
                    cluster=cluster,
                    heartbeat=timer.heartbeat,
                    resume=seed_resume,
                    deadline=deadline,
                )
            except BaseException as error:
                # The record before the traceback: a crash is an outcome
                # and a signal a kill.
                failed = "killed" if isinstance(error, KeyboardInterrupt) else "crashed"
                record = record.with_seed(
                    status=failed, reason=f"{type(error).__name__}: {error}"[:200]
                )
                if cluster.is_main:
                    write_outcome(output_dir, record)
                raise
        del pool_feats
        seed_sec = time.monotonic() - seed_started
        if seed_resume is not None:
            # What the seed spent in the processes before this one, which its
            # resume point carries, as it carries the outcome's totals.
            seed_sec += seed_resume.seed_elapsed_sec
            wall_start -= seed_resume.seed_elapsed_sec
        for name, seconds in outcome.draw_kernel_secs.items():
            kernel_secs[name] = kernel_secs.get(name, 0.0) + seconds
        # Split out rather than nested, so the phases partition the time they
        # cover and a reader can add them up.
        timer.add(_PHASE_TRAIN_NEG, outcome.neg_feature_sec)
        timer.add("train", seed_sec - outcome.neg_feature_sec)
        timing = make_timing(
            in_epochs(outcome.epochs_run),
            wall_start,
            outcome.ckpt_snapshot_sec,
            outcome.ckpt_async_sec,
            timer=timer,
            epoch_secs=list(outcome.epoch_secs),
            eval_secs=list(outcome.eval_secs),
            kernel_secs=kernel_secs,
        )
        record, config, final_results = _record_seed(
            outcome,
            record=record,
            config=config,
            active_settings=active_settings,
            output_dir=output_dir,
            timing=timing,
            seed_sec=seed_sec,
            publish=publish,
            site=site,
            cluster=cluster,
        )

        # A "leaked semaphore" warning from joblib's loky backend may still
        # appear at shutdown — a transitive dependency (not our code, not the
        # DataLoader) spawns loky workers via the internal API, and joblib's
        # public parallel_config(backend='threading') does not redirect them.
        # Cosmetic, and it fires after TRAINING_COMPLETE.
        gc.collect()

        _score_pools(
            output_dir,
            heartbeat=timer.heartbeat,
            record=record,
            site=site,
            score_pool=score_pool,
            publish=publish,
            feature_cache=feature_cache,
            cluster=cluster,
            deadline=deadline,
            two_hop_placement=two_hop_placement,
        )

        for line in format_timing_lines(timing):
            logger.info(line)
        logger.info(f"Results saved to {output_dir}")
        if record.status == "suspended":
            logger.info(f"TRAINING_SUSPENDED: resume with `train-link --resume {output_dir}`")
        else:
            logger.info("TRAINING_COMPLETE")
        return final_results
    except BaseException as error:
        # Into the run's own log while its sink is still attached, so a
        # crash is read from the record rather than from whatever terminal
        # the process wrote to.
        logger.exception("run failed")
        if cluster.is_main:
            record_setup_failure(output_dir, error)
        raise
    finally:
        # The run's file sink is per-run. Leaving it attached after a crash
        # would cross-log any subsequent in-process run into this run's
        # log.txt, and leak the handler for the life of the process.
        if log_id is not None:
            logger.remove(log_id)
