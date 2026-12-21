"""Dataset loaders: the three families, and who owns each one's split.

Every loader returns a `LinkPredictionData`, but they differ in where
the split and the evaluation negatives come from, which is what makes a number
comparable to a published one:

- Planetoid (`load_planetoid`) takes both from HeaRT's files.
- OGBL (`load_ogbl`) takes OGB's graphs and splits through
  ``ogb_mirror``, and hard negatives through ``heart_mirror``; ogbl-ppa additionally needs the 100K subset HeaRT scored,
  recovered by `_derive_ppa_subset_indices`.

``heart_mirror`` owns where the HeaRT artifacts come from and how they are
stored; nothing here reads the published tarball.
- MPLP (`load_mplp_mat`) has no published split at all, so this module
  constructs one, and the reason `_sample_unrelated_negatives` reproduces
  PyG's semantics rather than inventing its own.
- The heterophilic graphs publish no link-prediction split either, so this
  module draws one under the run's protocol and pins it by digest: HeaRT's
  existing-setting procedure on Platonov et al.'s files, one split per split
  seed apart from the run's (`load_heterophilic`), or DisenLink's, which Link-MoE cites, on PyG's raw files, one split per seed
  (`load_disenlink`); with MPLP, the only places the negatives are ours rather
  than the literature's.

The training and the evaluation negatives follow two conventions, each the reference
implementations': a training negative may repeat and is no training edge, whereas an
evaluation negative drawn here is distinct and is an edge of no split.
"""

import hashlib
import io
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, NamedTuple, assert_never, final

import numpy as np
import orjson
import torch
from jaxtyping import Bool, Float, Int
from loguru import logger
from torch import Tensor
from torch_geometric.utils import to_undirected

from vephormer import public_data
from vephormer.link_prediction import heart_mirror
from vephormer.link_prediction.config import (
    HETEROPHILIC_DATASETS,
    MPLP_DATASETS,
    HeterophilicProtocolName,
)
from vephormer.link_prediction.ogb_mirror import load_ogb
from vephormer.site import ArtifactSource

PLANETOID_DATASETS = {"cora", "citeseer", "pubmed"}
OGBL_DATASETS = {"ogbl-collab", "ogbl-ddi", "ogbl-ppa", "ogbl-citation2"}

_MPLP_SPLIT_REVISION = 2
"""Bumped whenever the MPLP split construction changes, so a stale cache is
bypassed instead of silently reused.

The cache is under ``data/`` which is gitignored, so pulling a fix does not
invalidate anyone's existing ``.pt`` -- only the filename can. Revision 2
negatives are distinct, canonically oriented, and disjoint between the valid
and test pools; revision 1 splits are not comparable and should not be mixed
into a results table with revision 2 ones.
"""

# The eight attribute-free graphs of MPLP (Dong et al. 2024) Table 1, tracked
# under ``assets/datasets/mplp/`` and pinned in ``data_sources.toml``.
_MPLP_MAT_FILENAMES = {
    "usair": "USAir.mat",
    "ns": "NS.mat",
    "pb": "PB.mat",
    "yeast": "Yeast.mat",
    "celegans": "Celegans.mat",
    "power": "Power.mat",
    "router": "Router.mat",
    "ecoli": "Ecoli.mat",
}


@final
class RecordRows(NamedTuple):
    """A graph's rows, and per row its year and its weight where the split
    records them."""

    pairs: Tensor
    years: Tensor | None
    weights: Tensor | None


def _joined(first: Tensor | None, second: Tensor | None) -> Tensor | None:
    return None if first is None or second is None else torch.cat([first, second])


@final
@dataclass(slots=True, frozen=True)
class LinkPredictionData:
    """Immutable dataset container for link prediction.

    ``train_pos`` stores each edge once as ``(src, dst)`` with shape
    ``(num_edges, 2)``.  For undirected datasets the two columns are
    interchangeable; for directed datasets (e.g. ogbl-citation2) column 0
    is the source and column 1 is the target.
    """

    vertex_attributes: Tensor | None
    num_nodes: int
    train_pos: Tensor
    valid_pos: Tensor
    test_pos: Tensor
    valid_neg: Tensor
    test_neg: Tensor

    # ogbl-ppa only: HeaRT evaluates on a 100K positive subset (for both the
    # HeaRT and existing settings of HeaRT-ogb refer to subsets/full sets in
    # different ways). To match HeaRT's "existing setting" semantics we keep
    # ``valid_pos``/``test_pos`` as the FULL OGB-shipped positives (~3.24M
    # valid, ~162K test) and store the HeaRT subset indices here. The heart
    # eval branch indexes positives with these; the benchmark branch uses the
    # full set.
    heart_valid_pos_indices: Tensor | None = None
    heart_test_pos_indices: Tensor | None = None
    train_year: Tensor | None = None
    """The year of each ``train_pos`` row, where the split records one
    (`config.edge_years_recorded`); a pair collaborating in several years is
    several rows."""
    valid_year: Tensor | None = None
    """The year of each ``valid_pos`` row, alongside ``train_year``."""
    train_weight: Tensor | None = None
    """The weight of each ``train_pos`` row, where the split records one: on
    ogbl-collab the number of papers the pair co-authored in the row's year.
    ``None`` where the positives are not rows (`slice_training`)."""
    valid_weight: Tensor | None = None
    """The weight of each ``valid_pos`` row, alongside ``train_weight``."""
    graph_pos: Tensor | None = None
    """The rows the training graph holds where they are not ``train_pos``
    (`slice_training`), with ``graph_year`` and ``graph_weight`` their years and
    weights; ``None`` where the
    training positives are the graph."""
    graph_year: Tensor | None = None
    graph_weight: Tensor | None = None
    held_pos: Tensor | None = None
    """Training rows in neither the training graph nor ``train_pos`` that the
    test graph still holds (`slice_training`), with ``held_year`` and
    ``held_weight``."""
    held_year: Tensor | None = None
    held_weight: Tensor | None = None

    @property
    def graph_rows(self) -> RecordRows:
        """The rows of the graph training queries read, their years and weights."""
        if self.graph_pos is None:
            return RecordRows(self.train_pos, self.train_year, self.train_weight)
        return RecordRows(self.graph_pos, self.graph_year, self.graph_weight)

    @property
    def positives_in_graph(self) -> bool:
        """Whether every training positive is a row of the training graph, so
        that a training query's own row is in the graph it reads."""
        return self.held_pos is None

    @property
    def valid_rows(self) -> RecordRows:
        """The rows of the graph validation queries read -- every training row,
        the graph's and any held out of it -- their years and weights."""
        rows = self.graph_rows
        if self.held_pos is None:
            return rows
        return RecordRows(
            torch.cat([rows.pairs, self.held_pos]),
            _joined(rows.years, self.held_year),
            _joined(rows.weights, self.held_weight),
        )

    @property
    def test_rows(self) -> RecordRows:
        """The rows of the test graph under ``test_graph: train+valid`` --
        every training row and the validation rows -- their years and weights."""
        rows = self.valid_rows
        return RecordRows(
            torch.cat([rows.pairs, self.valid_pos]),
            _joined(rows.years, self.valid_year),
            _joined(rows.weights, self.valid_weight),
        )

    @property
    def test_added_rows(self) -> Tensor:
        """The rows the test graph holds beyond the training graph."""
        return (
            self.valid_pos if self.held_pos is None else torch.cat([self.held_pos, self.valid_pos])
        )


def recent_positives(data: LinkPredictionData, year: int) -> LinkPredictionData:
    """Train on the training rows from ``year`` on, over the graph of every row.

    The graph is unchanged and every positive is still one of its rows; what
    changes is which rows the loss reads, the recent ones a held-out pair of
    the years after the training span resembles in when its endpoints last
    published, where the whole span's rows pair authors many of whom stopped.

    Raises:
        ValueError: where the rows carry no years, or where the year keeps
            none of them or all of them.
    """
    if data.train_year is None:
        raise ValueError("selecting the training rows by year on rows that carry no year.")
    recent = data.train_year >= year
    if not bool(recent.any()) or bool(recent.all()):
        span = f"[{int(data.train_year.min())}, {int(data.train_year.max())}]"
        raise ValueError(
            f"train_positives_from={year} keeps none or all of the rows, which span {span}."
        )
    logger.info(
        f"Training positives from {year} on: {int(recent.sum()):,} of the "
        f"{recent.numel():,} rows of the training graph"
    )
    return replace(
        data,
        train_pos=data.train_pos[recent],
        train_year=data.train_year[recent],
        train_weight=None if data.train_weight is None else data.train_weight[recent],
        graph_pos=data.train_pos,
        graph_year=data.train_year,
        graph_weight=data.train_weight,
    )


def slice_training(data: LinkPredictionData, year: int) -> LinkPredictionData:
    """Train on one year of the training rows over the graph of the years before it.

    The training graph becomes the rows dated before ``year``; the positives,
    the unordered pairs of that year's rows whose endpoints both have a row
    before it, as OGB drew the validation and test pairs of the years after
    the training span; every row of ``year`` stays in the test graph. So a
    training positive reads its graph as a held-out one reads its own -- a
    pair it repeats present, its paper's co-authors absent -- rather than as
    a row of the graph it is scored in. Validation reads every training row,
    as it does unsliced.

    Raises:
        ValueError: where the rows carry no years, or where the year leaves
            either part empty.
    """
    if data.train_year is None:
        raise ValueError("slicing the training rows by year on rows that carry no year.")
    before = data.train_year < year
    at = data.train_year == year
    if not bool(before.any()) or not bool(at.any()):
        span = f"[{int(data.train_year.min())}, {int(data.train_year.max())}]"
        raise ValueError(f"train_slice={year} leaves a part empty; the rows span {span}.")
    graph_pos = data.train_pos[before]
    seen = torch.zeros(data.num_nodes, dtype=torch.bool)
    seen[graph_pos.reshape(-1)] = True
    rows = data.train_pos[at]
    low = torch.minimum(rows[:, 0], rows[:, 1])
    high = torch.maximum(rows[:, 0], rows[:, 1])
    pairs = torch.unique(torch.stack([low, high], dim=1), dim=0)
    positives = pairs[seen[pairs[:, 0]] & seen[pairs[:, 1]]]
    logger.info(
        f"Training on {year}: {positives.size(0):,} pairs of its {rows.size(0):,} rows between "
        f"vertices of the {graph_pos.size(0):,} rows before it, the training graph"
    )
    return replace(
        data,
        train_pos=positives,
        train_year=torch.full((positives.size(0),), year, dtype=data.train_year.dtype),
        train_weight=None,
        graph_pos=graph_pos,
        graph_year=data.train_year[before],
        graph_weight=None if data.train_weight is None else data.train_weight[before],
        held_pos=data.train_pos[~before],
        held_year=data.train_year[~before],
        held_weight=None if data.train_weight is None else data.train_weight[~before],
    )


def prepare_graph(data: LinkPredictionData) -> Tensor:
    """Build the undirected training edge index from the dataset.

    Returns ``train_edge_index_ud``: symmetrized COO edge index. The
    training adjacency is built downstream from this (``_build_adj_csr``
    in ``train.py``). Always symmetrizes: the model and evaluation
    assume an undirected training graph. Directed support, if ever
    needed, is a feature to add here — not a knob to predeclare.
    """
    return to_undirected(data.graph_rows[0].t())


def train_and_valid_edges(
    train_edge_index_ud: Int[Tensor, "2 num_train_ud"],
    valid_pos: Int[Tensor, "num_valid 2"],
    num_nodes: int,
) -> Int[Tensor, "2 num_test_ud"]:
    """The undirected edge index the test queries read under
    ``data.test_graph: train+valid``: the training graph with the
    validation edges added, symmetrized and coalesced, so an edge stored in
    both, or twice among the validation edges, is one edge.

    Unweighted on purpose: the operators are, and the references that add
    validation edges give them weight one.
    """
    return to_undirected(
        torch.cat([train_edge_index_ud, valid_pos.t()], dim=1), num_nodes=num_nodes
    )


VALID_TRAIN_SPLIT_SEED: Final = 0
"""The seed of the one permutation of the validation rows whose prefix
`move_valid_into_training` moves, apart from every run's own, so an arm's
seeds and every resume move the same positives."""


def move_valid_into_training(
    data: LinkPredictionData,
    heart_valid_neg: Int[Tensor, "num_valid num_neg 2"] | None,
    fraction: float,
) -> tuple[LinkPredictionData, Int[Tensor, "num_kept num_neg 2"] | None]:
    """Move a fraction of the validation positives into the training
    positives, and so into the training graph; the rest stay validation,
    with their own rows of HeaRT negatives (`config.DataConfig.valid_train_fraction`).

    The moved rows are the first ``round(fraction * n)`` of one permutation
    under `VALID_TRAIN_SPLIT_SEED`, so a larger fraction's validation rows
    are a subset of a smaller one's. The kept rows stay in their split order.

    Raises:
        ValueError: where a part would be empty, where the validation split
            repeats a pair (a repeat split across the parts would put a
            validation query's own edge in the training graph), where the
            positives are a subset HeaRT indexes separately, or where the
            HeaRT rows do not match the positives.
    """
    valid_pos = data.valid_pos
    count = valid_pos.size(0)
    moved_count = round(fraction * count)
    if not 0 < moved_count < count:
        raise ValueError(
            f"valid_train_fraction={fraction} moves {moved_count} of {count} validation "
            "positives; both the moved part and the kept part must be non-empty."
        )
    if data.heart_valid_pos_indices is not None:
        raise ValueError(
            "valid_train_fraction on a dataset whose HeaRT positives are a subset of the "
            "benchmark's; the split is defined for one set of validation positives."
        )
    if heart_valid_neg is not None and heart_valid_neg.size(0) != count:
        raise ValueError(
            f"HeaRT validation negatives have {heart_valid_neg.size(0)} rows against "
            f"{count} validation positives."
        )
    low = torch.minimum(valid_pos[:, 0], valid_pos[:, 1])
    high = torch.maximum(valid_pos[:, 0], valid_pos[:, 1])
    if torch.unique(low * data.num_nodes + high).numel() != count:
        raise ValueError(
            "the validation positives repeat a pair, which the split would put on both sides."
        )
    order = torch.randperm(count, generator=torch.Generator().manual_seed(VALID_TRAIN_SPLIT_SEED))
    moved = order[:moved_count]
    kept = order[moved_count:].sort().values
    logger.info(
        f"Validation positives into training: {moved_count} of {count} moved, "
        f"{count - moved_count} kept to select on"
    )
    moved_data = replace(
        data,
        train_pos=torch.cat([data.train_pos, valid_pos[moved].to(data.train_pos.dtype)]),
        valid_pos=valid_pos[kept],
        train_year=None
        if data.train_year is None or data.valid_year is None
        else torch.cat([data.train_year, data.valid_year[moved]]),
        valid_year=None if data.valid_year is None else data.valid_year[kept],
        train_weight=None
        if data.train_weight is None or data.valid_weight is None
        else torch.cat([data.train_weight, data.valid_weight[moved]]),
        valid_weight=None if data.valid_weight is None else data.valid_weight[kept],
    )
    return moved_data, None if heart_valid_neg is None else heart_valid_neg[kept]


def edges_at_or_after(
    train_year: Int[Tensor, " num_train"] | Int[Tensor, "num_train 1"], year_min: int
) -> Bool[Tensor, " num_train"]:
    """The training edges a year cutoff keeps: those dated at or after it.

    ``>=`` rather than ``>``, which is how every reference spells the filter
    (`config.DataConfig.edge_filter` lists them); the other sign
    would keep a different training graph under the same recorded cutoff.
    The column comes as a vector or as one column, depending on the OGB
    release, hence the two shapes.
    """
    return train_year.reshape(-1) >= year_min


def _derive_ppa_subset_indices(
    valid_pairs: Int[Tensor, "n_valid_subset 2"],
    test_pairs: Int[Tensor, "n_test_subset 2"],
    valid_pos_full: Int[Tensor, "n_valid 2"],
    test_pos_full: Int[Tensor, "n_test 2"],
) -> tuple[Int[Tensor, " n_valid_subset"], Int[Tensor, " n_test_subset"]]:
    """Locate HeaRT's ogbl-ppa subset within the full OGB split.

    HeaRT publishes negatives for 100K of the split's positives but no index
    file naming which — the positives are recoverable from the negatives
    themselves, since upstream fixes one endpoint per half of a row
    (``heart_mirror``'s module docstring carries the layout, and its pack
    stores the two fixed endpoints outright as ``valid_pairs`` / ``test_pairs``).
    Looking each pair up in the full split reproduces HeaRT's exact published
    subset, so HeaRT-reported numbers remain comparable.
    """

    def lookup(pairs: Int[Tensor, "k 2"], full: Int[Tensor, "n 2"]) -> Int[Tensor, " k"]:
        # Pack each (source, target) into a single int64 for vectorised search.
        # Stride 2**32 is safe: ogbl-ppa has 576K nodes, citation2 has 2.9M;
        # both fit comfortably below 2**32.
        full_np = full.numpy()
        pairs_np = pairs.numpy()
        stride = np.int64(1) << 32
        full_keys = full_np[:, 0].astype(np.int64) * stride + full_np[:, 1].astype(np.int64)
        pair_keys = pairs_np[:, 0].astype(np.int64) * stride + pairs_np[:, 1].astype(np.int64)
        order = np.argsort(full_keys, kind="stable")
        sorted_keys = full_keys[order]
        pos = np.searchsorted(sorted_keys, pair_keys)
        if pos.max(initial=-1) >= len(sorted_keys) or not np.array_equal(
            sorted_keys[pos], pair_keys
        ):
            raise RuntimeError(
                "ogbl-ppa subset derivation: a (source, target) encoded in the "
                "negatives was not found in the full OGB split. OGB version "
                "mismatch or corrupted negatives."
            )
        return torch.from_numpy(order[pos]).long()

    return lookup(valid_pairs, valid_pos_full), lookup(test_pairs, test_pos_full)


# ---------------------------------------------------------------------------
# Planetoid datasets (Cora, Citeseer, Pubmed)
# ---------------------------------------------------------------------------


def load_planetoid(
    name: str, data_dir: str = "data", *, artifacts: ArtifactSource | None
) -> LinkPredictionData:
    """Load a Planetoid dataset using the exact HeaRT split from Li et al. 2023."""
    split = heart_mirror.load_planetoid_split(name, data_dir, artifacts=artifacts)
    x = heart_mirror.load_planetoid_features(name, data_dir, artifacts=artifacts)
    num_nodes = x.size(0)

    logger.info(
        f"Loaded HeaRT split for {name}: "
        f"{split['train_pos'].size(0)} train, {split['valid_pos'].size(0)} valid, "
        f"{split['test_pos'].size(0)} test edges, {num_nodes} nodes"
    )

    return LinkPredictionData(
        vertex_attributes=x,
        num_nodes=num_nodes,
        train_pos=split["train_pos"],
        valid_pos=split["valid_pos"],
        valid_neg=split["valid_neg"],
        test_pos=split["test_pos"],
        test_neg=split["test_neg"],
    )


# ---------------------------------------------------------------------------
# OGBL datasets
# ---------------------------------------------------------------------------


def _normalize_split_edge(
    split_edge: dict,
) -> tuple[
    Int[Tensor, "n_train 2"],
    Int[Tensor, "n_valid 2"],
    Int[Tensor, " ..."],
    Int[Tensor, "n_test 2"],
    Int[Tensor, " ..."],
]:
    """Normalize OGB's two ``split_edge`` formats into ``(num, 2)``
    positives and the format's negative layout, as
    ``(train_pos, valid_pos, valid_neg, test_pos, test_neg)``.

    Branches on the split *format*, not the dataset name: citation2 is the
    directed one today, and a second directed dataset would otherwise be
    read as undirected — or, where the key it wants is absent, crash
    somewhere later.

    - undirected (``"edge"``): positives ``(num_pos, 2)``; flat shared
      negatives ``(num_neg, 2)``, the same format as Planetoid.
    - directed (``"source_node"`` / ``"target_node"``): positives stacked
      to ``(num_pos, 2)``; per-positive target negatives ``(num_pos, K)``
      paired with their own row's source into ``(num_pos, K, 2)``.
    """
    if "source_node" not in split_edge["train"]:
        return (
            split_edge["train"]["edge"],
            split_edge["valid"]["edge"],
            split_edge["valid"]["edge_neg"],
            split_edge["test"]["edge"],
            split_edge["test"]["edge_neg"],
        )

    def pos(split: str) -> Tensor:
        return torch.stack(
            [split_edge[split]["source_node"], split_edge[split]["target_node"]], dim=1
        )

    def neg(split: str) -> Tensor:
        source = split_edge[split]["source_node"]
        neg_targets = split_edge[split]["target_node_neg"]
        return torch.stack([source.unsqueeze(1).expand_as(neg_targets), neg_targets], dim=2)

    return pos("train"), pos("valid"), neg("valid"), pos("test"), neg("test")


def load_ogbl(
    name: str,
    data_dir: str = "data",
    *,
    edge_year_min: int | None,
    artifacts: ArtifactSource | None,
) -> LinkPredictionData:
    """Load an OGBL dataset using OGB splits and HeaRT negatives.

    The original OGB archive is installed as `ogb_mirror` pins it.
    OGB parses verified local files and cannot download from an upstream host.

    Handles dataset-specific quirks:
    - ogbl-ddi: no node features (x is None)
    - ogbl-ppa: subset evaluation (100K val/test edges)
    - ogbl-citation2: directed graph
    - ogbl-collab: ``edge_year_min`` keeps the training edges dated at or
      after it, from the split's ``year`` column (`config.DataConfig.edge_filter`
      parsed); ``None`` keeps them all. Refused where the split has no such
      column, and where the cutoff would keep nothing or drop nothing, the
      latter being ``None`` spelled as a filter.
    """
    pyg_data, split_edge = load_ogb(name, data_dir, artifacts=artifacts)
    num_nodes = pyg_data.num_nodes

    # Node features (None for ogbl-ddi)
    x = None
    if hasattr(pyg_data, "x") and pyg_data.x is not None:
        x = pyg_data.x.to(torch.float)

    train_pos, valid_pos, valid_neg, test_pos, test_neg = _normalize_split_edge(split_edge)

    train_year = _split_year(split_edge, "train")
    train_weight = _split_column(split_edge, "train", "weight")
    if edge_year_min is not None:
        if train_year is None:
            raise ValueError(
                f"edge_year_min={edge_year_min} on {name!r}, whose training split "
                f"records no year per edge (keys: {sorted(split_edge['train'])})."
            )
        keep = edges_at_or_after(train_year, edge_year_min)
        n_before = train_pos.size(0)
        span = f"[{int(train_year.min())}, {int(train_year.max())}]"
        if not bool(keep.any()):
            raise ValueError(
                f"edge_year_min={edge_year_min} keeps none of the {n_before} "
                f"training edges of {name!r}, whose years span {span}."
            )
        if bool(keep.all()):
            raise ValueError(
                f"edge_year_min={edge_year_min} drops none of the {n_before} training "
                f"edges of {name!r}, whose years span {span}; a filter that filters nothing "
                "is no filter, so leave edge_filter unset."
            )
        train_pos = train_pos[keep]
        train_year = train_year[keep]
        train_weight = None if train_weight is None else train_weight[keep]
        logger.info(
            f"Training edges from {edge_year_min} on: {train_pos.size(0)} of {n_before} kept "
            f"({n_before - train_pos.size(0)} dropped; years span "
            f"[{int(train_year.min())}, {int(train_year.max())}])"
        )

    # ogbl-ppa: full-set vs HeaRT-subset positives — see the
    # ``heart_*_pos_indices`` field comment and ``_derive_ppa_subset_indices``.
    heart_valid_pos_indices: Tensor | None = None
    heart_test_pos_indices: Tensor | None = None
    if name == "ogbl-ppa":
        heart_valid_pos_indices, heart_test_pos_indices = _derive_ppa_subset_indices(
            heart_mirror.load_negative_positives(name, "valid", data_dir, artifacts=artifacts),
            heart_mirror.load_negative_positives(name, "test", data_dir, artifacts=artifacts),
            valid_pos,
            test_pos,
        )
        logger.info(
            f"ogbl-ppa: full valid={valid_pos.size(0)}, test={test_pos.size(0)}; "
            f"HeaRT subset valid={heart_valid_pos_indices.numel()}, "
            f"test={heart_test_pos_indices.numel()}"
        )

    logger.info(
        f"Loaded {name}: {num_nodes} nodes, {train_pos.size(0)} train, "
        f"{valid_pos.size(0)} valid, {test_pos.size(0)} test edges"
        + (f", x={x.shape}" if x is not None else ", no node features")
    )

    return LinkPredictionData(
        vertex_attributes=x,
        num_nodes=num_nodes,
        train_pos=train_pos,
        valid_pos=valid_pos,
        valid_neg=valid_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        heart_valid_pos_indices=heart_valid_pos_indices,
        heart_test_pos_indices=heart_test_pos_indices,
        train_year=train_year,
        valid_year=_split_year(split_edge, "valid"),
        train_weight=train_weight,
        valid_weight=_split_column(split_edge, "valid", "weight"),
    )


def _split_year(split_edge: dict, split: str) -> Tensor | None:
    """The split's year column as a vector, where it records one."""
    return _split_column(split_edge, split, "year")


def _split_column(split_edge: dict, split: str, column: str) -> Tensor | None:
    """A per-row column of the split as a vector, where it records one."""
    return split_edge[split][column].reshape(-1) if column in split_edge[split] else None


# ---------------------------------------------------------------------------
# MPLP attribute-free .mat datasets
# ---------------------------------------------------------------------------


def _load_mat_undirected_edges(mat: bytes) -> tuple[Int[Tensor, "E 2"], int]:
    """Read a SEAL/MPLP-style ``.mat`` adjacency from the file's bytes.

    Returns each undirected edge once as ``(src, dst)`` with ``src < dst`` and
    no self-loops, plus the implied ``num_nodes``.
    """
    import scipy.io as sio  # heavy import; defer to call site

    # ``spmatrix=False`` opts into the sparse *array* return type that becomes
    # scipy's default in 1.20; leaving it unset emits a DeprecationWarning and
    # would silently change type under us at that release. We only touch
    # ``.tocoo()``, ``.row``, ``.col`` and ``.shape``, all of which coo_array
    # supports identically, so the migration is a no-op for this function.
    A = sio.loadmat(io.BytesIO(mat), spmatrix=False)["net"].tocoo()
    row, col = A.row.astype(np.int64), A.col.astype(np.int64)
    keep = row < col  # drops self-loops (row==col) and the symmetric mirror.
    edges = torch.from_numpy(np.stack([row[keep], col[keep]], axis=1))
    # From the matrix dimension, not from max(index) + 1: the latter silently
    # drops trailing isolated nodes, which would shrink the negative-sampling
    # range and the node count the model is built for. All eight shipped .mat
    # files happen to agree today, so this is a latent correctness fix.
    num_nodes = int(A.shape[0])
    return edges, num_nodes


def _sample_unrelated_negatives(
    pos_edges: Int[Tensor, "num_pos 2"],
    num_nodes: int,
    num_neg: int,
    generator: torch.Generator,
) -> Int[Tensor, "num_neg 2"]:
    """Sample ``num_neg`` **distinct** non-edges uniformly, without replacement.

    Reproduces the semantics of PyG's (deprecated)
    ``train_test_split_edges``, which is what MPLP (Dong et al. 2024) uses to
    build the splits its Table 1 reports. PyG enumerates the non-edges of the
    upper triangle and takes a ``randperm`` prefix, which makes two properties
    structural rather than incidental:

    1. **No repeats.** A ``randperm`` prefix is a draw without replacement.
    2. **One orientation per pair.** ``triu(diagonal=1)`` means ``(u, v)`` and
       ``(v, u)`` can never both appear; MPLP additionally runs the pool
       through a helper it names ``removerepeated``.

    Both matter to the metric rather than to taste: a repeated non-edge is
    counted twice when ranking a positive against the pool, and a pair present
    in both orientations is the same non-edge counted twice again, so either
    silently reweights the negative distribution.

    Returned pairs are canonical (``src < dst``), matching MPLP's convention.

    We keep rejection sampling rather than PyG's dense ``(n, n)`` mask -- that
    mask is ``O(n^2)`` and the graphs here are small only by accident of this
    dataset family -- but sample without replacement by deduplicating, and do
    the whole thing vectorised instead of in a Python loop.

    Uniformity checked empirically: over 20k draws of 10 from a 12-node graph
    with 3 edges (63 eligible non-edges), chi^2 = 48.5 on 62 dof, every pair
    drawn, no positive ever drawn. The ratio sitting a little under 1.0 is the
    expected signature of sampling *without* replacement -- within one draw the
    per-pair counts are negatively correlated, so the spread is narrower than
    the independent-multinomial null.
    """
    max_pairs = num_nodes * (num_nodes - 1) // 2
    n_pos = pos_edges.size(0)
    if num_neg > max_pairs - n_pos:
        raise ValueError(
            f"cannot draw {num_neg} distinct non-edges: the graph has "
            f"{max_pairs} node pairs of which {n_pos} are edges, leaving "
            f"{max_pairs - n_pos}."
        )

    # Pack a canonical pair into one int64 so membership and de-duplication are
    # both single vectorised ops. num_nodes^2 stays far below int64 range.
    def _pack(lo: Tensor, hi: Tensor) -> Tensor:
        return lo * num_nodes + hi

    pos_lo = torch.minimum(pos_edges[:, 0], pos_edges[:, 1])
    pos_hi = torch.maximum(pos_edges[:, 0], pos_edges[:, 1])
    pos_keys = torch.sort(_pack(pos_lo, pos_hi)).values

    found = torch.empty(0, dtype=torch.long)
    while found.numel() < num_neg:
        # Oversample to absorb self-loops, positives and repeats in one pass.
        batch = max(num_neg - found.numel(), 1024) * 2
        u = torch.randint(0, num_nodes, (batch,), generator=generator)
        v = torch.randint(0, num_nodes, (batch,), generator=generator)
        lo, hi = torch.minimum(u, v), torch.maximum(u, v)
        keys = _pack(lo, hi)[lo != hi]

        if pos_keys.numel():
            idx = torch.searchsorted(pos_keys, keys).clamp_max(pos_keys.numel() - 1)
            keys = keys[pos_keys[idx] != keys]

        found = torch.unique(torch.cat([found, keys]))

    # torch.unique sorts, so a prefix would be biased toward low node ids --
    # and load_mplp_mat slices this pool into valid/test. Shuffle first.
    found = found[torch.randperm(found.numel(), generator=generator)[:num_neg]]
    return torch.stack([found // num_nodes, found % num_nodes], dim=1)


def load_mplp_mat(
    name: str,
    data_dir: str = "data",
    split_seed: int = 0,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> LinkPredictionData:
    """Load an MPLP attribute-free graph with a deterministic random split.

    Split protocol matches MPLP (Dong et al. 2024) Table 1: random 70/10/20
    edge split with random unrelated negatives, equal in count to the positive
    edges per split. The split is keyed only by ``split_seed`` -- run-to-run
    variance in our pipeline reflects model init, not split luck.

    Negatives follow MPLP's own construction, which runs PyG's
    ``train_test_split_edges`` and then de-duplicates: one draw of
    ``n_valid + n_test`` **distinct** non-edges, split into the two pools, so
    within-pool repeats and valid/test overlap are both impossible. Drawing
    the pools independently allows a non-edge to appear twice in one pool or in
    both -- measured 0-3 repeats per pool and 0-7 shared pairs per dataset. See `_sample_unrelated_negatives`.
    """
    if name not in _MPLP_MAT_FILENAMES:
        raise ValueError(
            f"unknown MPLP dataset {name!r}; implemented: {sorted(_MPLP_MAT_FILENAMES)}."
        )
    mat = public_data.dataset_asset(f"mplp/{_MPLP_MAT_FILENAMES[name]}", data_dir)

    cache_dir = Path(data_dir) / "mplp" / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = (
        cache_dir / f"split_seed{split_seed}_v{round(val_ratio * 100)}_t{round(test_ratio * 100)}"
        f"_r{_MPLP_SPLIT_REVISION}.pt"
    )

    if cache_path.exists():
        bundle = torch.load(cache_path, weights_only=False)
        logger.info(f"Loaded cached MPLP split for {name} from {cache_path}")
    else:
        edges, num_nodes = _load_mat_undirected_edges(mat)

        generator = torch.Generator().manual_seed(split_seed)
        perm = torch.randperm(edges.size(0), generator=generator)
        n_test = round(edges.size(0) * test_ratio)
        n_val = round(edges.size(0) * val_ratio)
        test_idx = perm[:n_test]
        valid_idx = perm[n_test : n_test + n_val]
        train_idx = perm[n_test + n_val :]

        train_pos = edges[train_idx]
        valid_pos = edges[valid_idx]
        test_pos = edges[test_idx]
        # One draw, then split -- as PyG's train_test_split_edges does. Two
        # independent draws let the same non-edge land in both pools, so a
        # validation negative can reappear as a test negative: measured at
        # 0-7 shared pairs per dataset when drawn that way.
        neg = _sample_unrelated_negatives(
            edges, num_nodes, valid_pos.size(0) + test_pos.size(0), generator
        )
        valid_neg = neg[: valid_pos.size(0)]
        test_neg = neg[valid_pos.size(0) :]

        bundle = {
            "num_nodes": num_nodes,
            "train_pos": train_pos,
            "valid_pos": valid_pos,
            "test_pos": test_pos,
            "valid_neg": valid_neg,
            "test_neg": test_neg,
            "split_seed": split_seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
        }
        # Write-then-rename, matching save_checkpoint: two processes building
        # the same split concurrently (e.g. a sweep over datasets, or the test
        # suite alongside a run) would otherwise let one read a half-written
        # file. POSIX guarantees same-filesystem rename atomicity, and the
        # content is deterministic in split_seed, so whichever writer lands
        # last is equivalent. Observed in practice, not hypothetical.
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(bundle, tmp_path)
        tmp_path.rename(cache_path)
        logger.info(f"Cached MPLP split for {name} to {cache_path}")

    logger.info(
        f"Loaded MPLP {name}: {bundle['num_nodes']} nodes, "
        f"{bundle['train_pos'].size(0)} train / {bundle['valid_pos'].size(0)} valid / "
        f"{bundle['test_pos'].size(0)} test edges (no node features)"
    )

    return LinkPredictionData(
        vertex_attributes=None,
        num_nodes=bundle["num_nodes"],
        train_pos=bundle["train_pos"],
        valid_pos=bundle["valid_pos"],
        test_pos=bundle["test_pos"],
        valid_neg=bundle["valid_neg"],
        test_neg=bundle["test_neg"],
    )


# ---------------------------------------------------------------------------
# Heterophilic graphs
# ---------------------------------------------------------------------------


@final
@dataclass(slots=True, frozen=True)
class _HeterophilicSource:
    """One graph file, Platonov et al. 2023's as ``yandex-research/heterophilous-graphs``
    publishes it, and what it must hold."""

    filename: str
    num_nodes: int
    num_edges: int
    """Undirected edges, each once, without self-loops."""

    @property
    def asset(self) -> str:
        return f"heterophilous/{self.filename}"

    @property
    def sha256(self) -> str:
        """The pin ``data_sources.toml`` holds."""
        return public_data.data_sources().assets[self.asset].source.sha256


_HETEROPHILIC_SOURCES: Final[dict[str, _HeterophilicSource]] = {
    "chameleon": _HeterophilicSource("chameleon.npz", 2277, 31371),
    "squirrel": _HeterophilicSource("squirrel.npz", 5201, 198353),
    "chameleon-filtered": _HeterophilicSource("chameleon_filtered.npz", 890, 8854),
    "squirrel-filtered": _HeterophilicSource("squirrel_filtered.npz", 2223, 46998),
}
"""The unfiltered files are the geom-gcn graphs PyG's ``WikipediaNetwork``
loads, made undirected: 31,371 and 198,353 edges against PyG's 36,101 and
217,073 directed rows, of which 50 and 140 are self-loops.
The filtered ones drop the duplicated vertices Platonov et al. found."""

PINNED_HETEROPHILIC_SPLIT_SEED: Final = 0
"""The split seed every heterophilic record before ``data.heterophilic_split_seed``
read, and that field's default; the split seed is apart from ``train.seed``."""

HETEROPHILIC_SPLIT_REVISION: Final = 1
"""Bumped with any change to `draw_heterophilic_split`, together with
`_HETEROPHILIC_SPLIT_DIGESTS`, since the file name is the only key a stale
split under ``data/`` cannot outlive."""

HETEROPHILIC_VALID_FRACTION: Final = 0.05
HETEROPHILIC_TEST_FRACTION: Final = 0.10

HETEROPHILIC_SPLIT_ARRAYS: Final = ("train_pos", "valid_pos", "test_pos", "valid_neg", "test_neg")

_HETEROPHILIC_SPLIT_DIGESTS: Final[dict[str, dict[int, dict[str, str]]]] = {
    "chameleon": {
        0: {
            "train_pos": "b6d0022a080b57db0d9d8b30abfe267d816e5de1a5da9151a737e8f9c707d43d",
            "valid_pos": "4273627d3140f31e98dbe9ea710b9c2be96f09e59a2d1b2b814b16dc19b08e07",
            "test_pos": "772aa385dd9a5f587143f788bcc4da35ebcd04c8be2588d83bdd8feaf58a974d",
            "valid_neg": "719753a42a5f0078c82f0385ff733bf42bdc724598df3ee56b27c70f2d40f185",
            "test_neg": "bf2117fd3b63ce3b3ca921e98df050a1d03b8ecafb5140f7b55dc142cd01325c",
        },
        1966: {
            "train_pos": "2ee6806159e52380eced622f0b46a6fbec811f936415bc832c5bc7757ec3deeb",
            "valid_pos": "0377c1f3dfef61446069dfb0026d5497dca187c80fccf26aca0058c12480f4e1",
            "test_pos": "806f231bf568f9d2253165307dfeae42127665632e2ca513f748aaa508e4bf86",
            "valid_neg": "bec26b3da430190de7dc363dec6b12bbd18415e03f5ea5858407c9ce9c2d233b",
            "test_neg": "c2b438d0edfacc1b8a2975a79fdb8437717173969b8bf7f333a5712f02bf04ee",
        },
        10213: {
            "train_pos": "9efd5849bb806a037d6da7a4998e88f1bd2e53033f881cf902994ffb78fdd5e8",
            "valid_pos": "82cfbe08b4755a5ceff8960f5714e668f6ce65384683ee16fbe1aa38027e8bd0",
            "test_pos": "e213e109fde994c9f286d33a85aed077122a3a569c2097bd94ca9f7123168dc9",
            "valid_neg": "cc89d6ef8fe4e97ed8ce6d69a6c7155134c305203851e8d59459646bbfbafe95",
            "test_neg": "88bffea703fd1fe2f1618a79538c7dba237165d6d0e53a7988ee980b3657d54a",
        },
        19894: {
            "train_pos": "e57b8f7ac1a8292ec4cf03d126fe135316141db94be5904813b23bb27d73d3db",
            "valid_pos": "4f4a1e6b118de04e416bef87aea2de04e8c04e03ebafdc660881f447742c7f3d",
            "test_pos": "e8f345be57d15cb99e2c5a38eaed362d1aab2985e24be59bcaf131cde713f55e",
            "valid_neg": "99a0f95606de8abd3e7bee07b95a85b3e125fad01d6c61be83d00398b002a339",
            "test_neg": "8d671c39eba90c77be10f28f93de50a02b137ad998cdce85e61ba2e7b59d2c70",
        },
        25751: {
            "train_pos": "80e00f630db2f0307c8eeeea07c97578f962996ae9b90aa30fdf5a664a7e4b74",
            "valid_pos": "0d7130e556ddcde2732ea4b28ca3b8186868dad63356a8fe9482f57134c0d016",
            "test_pos": "e52fccdd3d4f7339862451aece9afa9c4619404433b6f6324b5d96295e16e46e",
            "valid_neg": "14835d6c436a9cbe406fe93351ca786022716e5af67fb0b8f170e7bef3c0d60c",
            "test_neg": "12931690e437291eaac949aed2c2a8293d32a1a5252fd7f3194700e83b138d3b",
        },
        29148: {
            "train_pos": "64ebcf9bfd9a6cd065aead997f04c146e5ed41cd0d1e510c0ac6d5f226554e02",
            "valid_pos": "12b990b283b0609f1da8aa2f08dfc1160dfa17225f0bb7f1dad28bbe8be66e1a",
            "test_pos": "bc41d0fba64a9d404709cb79fa7fd1d404e1c9170372d0423425309fbbb1f638",
            "valid_neg": "7d4e8d8ba804860aba28de9b28f08fba5b4b2f9d0d842c9f86ca09f59e72d3ce",
            "test_neg": "09e1bb70f8f991375ae5614ebf0b51956daa114db2f8cf0ea6a574a8ce3f8459",
        },
    },
    "squirrel": {
        0: {
            "train_pos": "55ae5c2ec639bc982e6c0c2dcaa650f935ca087392f6eba4574a1f2559c9f89b",
            "valid_pos": "11ec0fe60b398337be04d344d5e83a8c6ee5adf9b48fa2b3e76f3e4deac34612",
            "test_pos": "e33fea4706202c4458bfb9dff42a4ab7ec10910fc9a398664a0f19bba9aa0fc4",
            "valid_neg": "e57e805f3670fead8af2d3143cf4be849681c861f1e2b35b1e6eecaa23bf169e",
            "test_neg": "5389eb3cb309ef0a51dda97a5c0769213c82bd253d6a9a2a1d044657027849f7",
        },
    },
    "chameleon-filtered": {
        0: {
            "train_pos": "47eccab1c0643857cd552f4fad28787ac998db5d431fb99c5c83a28f297f0f8b",
            "valid_pos": "3776277edd7b5931fae728be7c96558365de42b40a3003fb1446c77c0464a5ff",
            "test_pos": "cdf4044cdc40aa78a1fd75d925a12059e606fa8bf4d55d3efa883763d647870b",
            "valid_neg": "33caa2f49057055f9a03b9f27384826e4d0608b6c1a39bbf75147a88963b6fc4",
            "test_neg": "cd78ff0aaa9c360e2a222f83aba4dc9f08ed7ef47500147171aba440791707f8",
        },
    },
    "squirrel-filtered": {
        0: {
            "train_pos": "3621f6409bd1edc994298db5c34a950021b5a09232c8b1cbc93934faf6d8fbea",
            "valid_pos": "bfe972fa11355b6279656775ddd35083a0862d5b0a3080181158098be6149b9b",
            "test_pos": "c78b6b6845d1ffd400ef93aea7688e532f3230f5fb2d8e3a05bee66750d178f8",
            "valid_neg": "93fd6ca7ca2684b023f16b219a690949f6afe005d656ad543ed1ecbe8fe23640",
            "test_neg": "8c765add8bd3646a6ffe26f27f33898a1d7e51b9ea9397ca1d2c9e6988a9d3d8",
        },
    },
}
"""Each graph's and split seed's array digests (`split_array_digest`), so a
draw that a changed random stream makes differently is refused rather than
becoming a second split under the same name.
Every graph pins seed 0, and chameleon also the five seeds of the baselines'
split screen.
A seed pinned nowhere here is held to the sidecar its first draw wrote."""


def split_array_digest(array: np.ndarray) -> str:
    """The sha256 of an index array's C-order little-endian int64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()


def _read_heterophilic_source(name: str, data_dir: str) -> tuple[Tensor, Int[Tensor, "E 2"]]:
    """The vertex attributes and the canonical edges ``src < dst``, sorted,
    after checking the file's digest and what it holds."""
    if name not in _HETEROPHILIC_SOURCES:
        raise ValueError(
            f"unknown heterophilic dataset {name!r}; implemented: {sorted(_HETEROPHILIC_SOURCES)}."
        )
    source = _HETEROPHILIC_SOURCES[name]
    path = source.asset
    with np.load(
        io.BytesIO(public_data.dataset_asset(path, data_dir)), allow_pickle=False
    ) as archive:
        features = archive["node_features"]
        edges = archive["edges"].astype(np.int64)
    lo, hi = np.minimum(edges[:, 0], edges[:, 1]), np.maximum(edges[:, 0], edges[:, 1])
    keys = np.unique(lo * features.shape[0] + hi)
    canonical = np.stack([keys // features.shape[0], keys % features.shape[0]], axis=1)
    counts = (features.shape[0], len(edges), len(canonical), int((lo == hi).sum()))
    if counts != (source.num_nodes, source.num_edges, source.num_edges, 0):
        raise ValueError(
            f"{path}: (nodes, rows, distinct undirected edges, self-loops) = {counts}, "
            f"expected ({source.num_nodes}, {source.num_edges}, {source.num_edges}, 0)."
        )
    return torch.from_numpy(features).to(torch.float32), torch.from_numpy(canonical)


def draw_heterophilic_split(
    edges: Int[Tensor, "E 2"], num_nodes: int, seed: int
) -> dict[str, Int[Tensor, "n 2"]]:
    """HeaRT's existing-setting split, as HeaRT's ``split_CoraCiteseerPubmed.py``
    makes its Planetoid files and Link-MoE's experts ran it.

    One permutation of the unique undirected edges gives the first
    ``int(0.05 E)`` to validation, the next ``int(0.10 E)`` to test and the
    rest to training. Each evaluation split gets as many uniform non-edges as
    it has positives, ranked as one shared pool.
    HeaRT's script draws them pair by pair, admitting a self-pair or a repeat;
    here they come from one draw of distinct canonical non-edges of the whole
    graph (`_sample_unrelated_negatives`), so the two pools are also disjoint.
    """
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(edges.size(0), generator=generator)
    n_valid = int(edges.size(0) * HETEROPHILIC_VALID_FRACTION)
    n_test = int(edges.size(0) * HETEROPHILIC_TEST_FRACTION)
    negatives = _sample_unrelated_negatives(edges, num_nodes, n_valid + n_test, generator)
    return {
        "train_pos": edges[perm[n_valid + n_test :]],
        "valid_pos": edges[perm[:n_valid]],
        "test_pos": edges[perm[n_valid : n_valid + n_test]],
        "valid_neg": negatives[:n_valid],
        "test_neg": negatives[n_valid:],
    }


def heterophilic_split_path(name: str, split_seed: int, data_dir: str) -> Path:
    """Where split seed ``split_seed``'s split is written, keyed by its
    provenance: the graph, the seed and the procedure's revision (the source
    is pinned by digest)."""
    return (
        Path(data_dir)
        / "heterophilic"
        / name
        / f"split_seed{split_seed}_r{HETEROPHILIC_SPLIT_REVISION}.npz"
    )


def _sidecar_digests(path: Path) -> dict[str, str]:
    """The array digests the sidecar beside ``path`` holds."""
    sidecar_path = path.with_suffix(".json")
    if not sidecar_path.exists():
        raise ValueError(
            f"{path} has no sidecar at {sidecar_path}, and its seed is pinned nowhere in "
            "data._HETEROPHILIC_SPLIT_DIGESTS; delete the file to draw it again."
        )
    sidecar = orjson.loads(sidecar_path.read_bytes())
    return {key: sidecar["arrays"][key]["sha256"] for key in HETEROPHILIC_SPLIT_ARRAYS}


def _check_split_digests(
    name: str, split_seed: int, digests: dict[str, str], where: str, written: Path | None
) -> None:
    """Hold a split to its pin, or, at a seed pinned nowhere, to the sidecar
    ``written`` beside it; a fresh draw of an unpinned seed has nothing to
    meet.

    Raises:
        ValueError: an unknown graph, or digests other than the pinned or
            written ones.
    """
    if name not in _HETEROPHILIC_SPLIT_DIGESTS:
        raise ValueError(
            f"no pinned split digests for {name!r}; {where} gives {digests}. "
            "Pin them in data._HETEROPHILIC_SPLIT_DIGESTS."
        )
    pinned = _HETEROPHILIC_SPLIT_DIGESTS[name]
    if split_seed in pinned:
        expected, against = pinned[split_seed], "the pinned one"
    elif written is not None:
        expected, against = _sidecar_digests(written), "its sidecar's"
    else:
        logger.warning(
            f"the {name} split of seed {split_seed} is pinned nowhere; its digests are "
            f"{digests}. Pin them in data._HETEROPHILIC_SPLIT_DIGESTS before citing it."
        )
        return
    if digests != expected:
        raise ValueError(
            f"the {name} split of seed {split_seed} {where} differs from {against}: got "
            f"{digests}, expected {expected}. A draw that moved means the random stream "
            "changed; restore the file rather than re-pinning."
        )


def _write_heterophilic_split(
    name: str, split_seed: int, path: Path, split: dict[str, np.ndarray]
) -> None:
    """The split as ``.npz`` and a sidecar ``.json`` holding each array's digest,
    each written beside its final name and renamed, so a reader never sees half."""
    source = _HETEROPHILIC_SOURCES[name]
    sidecar = {
        "dataset": name,
        "source": f"assets/datasets/heterophilous/{source.filename}",
        "source_sha256": source.sha256,
        "num_nodes": source.num_nodes,
        "split_seed": split_seed,
        "revision": HETEROPHILIC_SPLIT_REVISION,
        "valid_fraction": HETEROPHILIC_VALID_FRACTION,
        "test_fraction": HETEROPHILIC_TEST_FRACTION,
        "procedure": "HeaRT existing setting: unique undirected edges, 85/5/10, "
        "one uniform non-edge per evaluation positive, a shared pool",
        "digest": "sha256 of the C-order little-endian int64 bytes of the (n, 2) array",
        "arrays": {
            key: {"shape": list(value.shape), "sha256": split_array_digest(value)}
            for key, value in split.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".{os.getpid()}.tmp"
    npz_tmp = path.with_name(path.name + suffix)
    with npz_tmp.open("wb") as stream:
        np.savez(stream, **split)
    json_tmp = path.with_suffix(".json" + suffix)
    json_tmp.write_bytes(orjson.dumps(sidecar, option=orjson.OPT_INDENT_2))
    json_tmp.rename(path.with_suffix(".json"))
    npz_tmp.rename(path)


def load_heterophilic(name: str, split_seed: int, data_dir: str = "data") -> LinkPredictionData:
    """Load a heterophilic Wikipedia graph under the split of seed ``split_seed``.

    The split is drawn once per graph and seed (`draw_heterophilic_split`),
    written under ``data/heterophilic/<name>/`` with a sidecar of its digests
    for readers outside this package, and held to `_HETEROPHILIC_SPLIT_DIGESTS`
    whether drawn or read, so every model and seed ranks the same pairs.
    """
    features, edges = _read_heterophilic_source(name, data_dir)
    num_nodes = features.size(0)
    path = heterophilic_split_path(name, split_seed, data_dir)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            split = {key: archive[key] for key in HETEROPHILIC_SPLIT_ARRAYS}
        _check_split_digests(
            name,
            split_seed,
            {key: split_array_digest(value) for key, value in split.items()},
            f"at {path}",
            path,
        )
        logger.info(f"Loaded the {name} split of seed {split_seed} from {path}")
    else:
        drawn = draw_heterophilic_split(edges, num_nodes, split_seed)
        split = {key: drawn[key].numpy() for key in HETEROPHILIC_SPLIT_ARRAYS}
        _check_split_digests(
            name,
            split_seed,
            {key: split_array_digest(value) for key, value in split.items()},
            "as drawn",
            None,
        )
        _write_heterophilic_split(name, split_seed, path, split)
        logger.info(f"Drew the {name} split of seed {split_seed} and wrote it to {path}")
    tensors = {key: torch.from_numpy(value) for key, value in split.items()}
    logger.info(
        f"Loaded {name}: {num_nodes} nodes, {tensors['train_pos'].size(0)} train / "
        f"{tensors['valid_pos'].size(0)} valid / {tensors['test_pos'].size(0)} test edges"
    )
    return LinkPredictionData(
        vertex_attributes=features,
        num_nodes=num_nodes,
        train_pos=tensors["train_pos"],
        valid_pos=tensors["valid_pos"],
        test_pos=tensors["test_pos"],
        valid_neg=tensors["valid_neg"],
        test_neg=tensors["test_neg"],
    )


# ---------------------------------------------------------------------------
# Heterophilic graphs under DisenLink's setting
# ---------------------------------------------------------------------------


@final
@dataclass(slots=True, frozen=True)
class _RawWikipediaSource:
    """One raw graph file and what it must hold.

    The file is PyG's raw MUSAE file, ``WikipediaNetwork(name,
    geom_gcn_preprocess=False)``'s ``<name>.npz``, tracked xz-compressed;
    the decompressed bytes are DisenLink's copy, since PyG's host for them,
    ``graphmining.ai/datasets/ptg/wiki``, no longer resolves (2026-11-09).
    """

    filename: str
    num_nodes: int
    num_rows: int
    """Rows of the edge list, which holds every edge in both directions, some
    of them more than once, and self-loops."""

    @property
    def asset(self) -> str:
        return f"musae_raw/{self.filename}"

    @property
    def sha256(self) -> str:
        """Of the decompressed ``.npz``, the bytes PyG downloads; the pin
        ``data_sources.toml`` holds."""
        return public_data.data_sources().assets[self.asset].source.sha256


_DISENLINK_SOURCES: Final[dict[str, _RawWikipediaSource]] = {
    "chameleon": _RawWikipediaSource("chameleon.npz.xz", 2277, 72202),
    "squirrel": _RawWikipediaSource("squirrel.npz.xz", 5201, 434146),
}

DISENLINK_TRAIN_FRACTION: Final = 0.85
DISENLINK_TEST_SHARE: Final = 2 / 3
"""The share of the held-out rows that goes to test, the rest to validation."""
DISENLINK_NEGATIVE_ROUNDS: Final = 5
"""DisenLink's ``--m``: structured-sampling rounds, one negative per
evaluation row each."""

DISENLINK_SPLIT_REVISION: Final = 1
"""Bumped with any change to `draw_disenlink_split`, together with
`_DISENLINK_SPLIT_DIGESTS`."""

_DISENLINK_SPLIT_DIGESTS: Final[dict[str, dict[int, str]]] = {
    "chameleon": {
        0: "4d09d656710677e003d008c8ebe20f05440fb0b18745b5160e18a5f473b97fb6",
        1: "b9544db0eac99807cb01b55d0d3991d732037e370bf40daaa59353f31fe596a6",
        2: "a5329b9ac24834be0d5beb06c0529a87888cc7c2a00e5464e22bbf2c8c16a9cb",
        3: "a65cd9468c97857027ff98e6af6ac612da323a67c75e62f7aacd3db38d670790",
        4: "d247bb92a5b9d0d010a6aeb13fed881cef077ce31c5c1f7a48e706f6824b781b",
        5: "af750dec4a34d64ae3c277fd0d761974e8e067fed8857c71c2cfe21e04a9ab5f",
        6: "f91c29e3a1a504bf80d923c57d131f7435d95157a6fdb1141bf54fdcb40c085e",
        7: "6339054a6bd33ca3abb39cf1645c459beb191a3f4ad176199424a8f50a998f96",
        8: "ec8e52a627f778b562d6575d28e66fbfca4ad6be50fe337aa2743a4001186d07",
        9: "cda3f226c3428ed0ac9b66f496b55d54b022091ceb222915a4e7a3992f659fc9",
    },
    "squirrel": {
        0: "ff12a1d2b4575bd44d74c6d9db0a2ae3d7308c0fefbd3f0cee43846b3ea8d26b",
        1: "5932c832c7e8016075a8451940e38200650ad1544ef422845844f5dd7ec52573",
        2: "cb69c10b6f24057b1b394c7528cf53217765f7858ae805660c838dbf93c4e1aa",
        3: "7ad1388d2f81189017d5e16f06f0236fc7103977476fe906130afd47e2f21aec",
        4: "d6ac3fe6d81550a2f9156e64b409f8070e4586d32a889f36382c7a90a9c28555",
        5: "0f1ccb6360197dc06f075fa9df6ec7157781a2dc6181b52de8d9c645b403eccd",
        6: "7f6fa8e8869ecd6c13945c28ab271e37e3f10c6c918f60377d1e2fd85dbc01e0",
        7: "31e7dbc18a8b4a1f8f457c1525f03e56ac356b3b5fe730edd3a43652c26171e9",
        8: "9815e42bf49259833ac9eb2a4eeffe9507ce5e4267c3214bc7542cefa2761155",
        9: "c64a0ed703e021fa047821f2d972151e1fc3b783cd6353612c69d07aff9f5aea",
    },
}
"""Each graph's and seed's `split_digest`, so a draw that a changed random
stream makes differently is refused; a seed without one is refused too, since
its split would be read by no other model."""


def split_digest(split: dict[str, np.ndarray]) -> str:
    """The sha256 of the five arrays' `split_array_digest`s, in
    `HETEROPHILIC_SPLIT_ARRAYS` order, joined by newlines."""
    joined = "\n".join(split_array_digest(split[key]) for key in HETEROPHILIC_SPLIT_ARRAYS)
    return hashlib.sha256(joined.encode()).hexdigest()


def read_disenlink_source(
    name: str, data_dir: str
) -> tuple[Float[Tensor, "N d"], Int[Tensor, "R 2"]]:
    """The raw graph's row-standardized attributes and its edge rows as stored.

    The attributes are DisenLink's ``(x - mean(x, dim=1)) / std(x, dim=1)``, in
    float32, with torch's unbiased ``std``.
    The rows are the file's ``edges``, directed, duplicates and self-loops kept.
    """
    if name not in _DISENLINK_SOURCES:
        raise ValueError(
            f"no raw MUSAE graph for {name!r}; implemented: {sorted(_DISENLINK_SOURCES)}."
        )
    source = _DISENLINK_SOURCES[name]
    path = source.asset
    raw = public_data.dataset_asset(path, data_dir)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        features = torch.from_numpy(archive["features"]).to(torch.float32)
        edges = torch.from_numpy(archive["edges"].astype(np.int64))
    counts = (features.size(0), edges.size(0), int(edges.max()) + 1)
    if counts != (source.num_nodes, source.num_rows, source.num_nodes):
        raise ValueError(
            f"{path}: (nodes, rows, largest index + 1) = {counts}, expected "
            f"({source.num_nodes}, {source.num_rows}, {source.num_nodes})."
        )
    standardized = (features - features.mean(dim=1, keepdim=True)) / features.std(
        dim=1, keepdim=True
    )
    return standardized, edges


def _structured_negatives(
    sources: Int[Tensor, " n"],
    edge_keys: Int[Tensor, " R"],
    num_nodes: int,
    generator: torch.Generator,
) -> Int[Tensor, " n"]:
    """PyG's ``structured_negative_sampling`` for the rows whose sources are
    given: for each, a uniform vertex ``k`` such that ``(source, k)`` is no
    directed row of the graph, redrawn until it is not; ``k`` may be the source
    itself, as ``contains_neg_self_loops=True`` allows."""
    targets = torch.randint(num_nodes, sources.shape, generator=generator)
    rest = torch.arange(sources.size(0))
    while rest.numel() > 0:
        hit = torch.isin(sources[rest] * num_nodes + targets[rest], edge_keys)
        rest = rest[hit]
        targets[rest] = torch.randint(num_nodes, rest.shape, generator=generator)
    return targets


def _unique_pairs(pairs: Int[Tensor, "n 2"], num_nodes: int) -> Int[Tensor, "m 2"]:
    """The distinct directed pairs, sorted, self-pairs removed."""
    keys = torch.unique(pairs[:, 0] * num_nodes + pairs[:, 1])
    unique = torch.stack([keys // num_nodes, keys % num_nodes], dim=1)
    return unique[unique[:, 0] != unique[:, 1]]


@final
@dataclass(slots=True, frozen=True)
class DisenLinkDraw:
    """One seed's split under DisenLink's setting, the rows as drawn and the
    pairs the model reads."""

    split: dict[str, Int[Tensor, "n 2"]]
    """``train_pos`` the training rows' distinct undirected edges ``src < dst``,
    self-loops removed, the graph DisenLink's ``adj_sym`` is off its diagonal;
    each evaluation split's distinct directed pairs, self-pairs removed, the
    pairs its dense masks hold."""
    counts: dict[str, int]
    """Rows and pairs before the deduplication, and the self-pairs removed."""


def draw_disenlink_split(edges: Int[Tensor, "R 2"], num_nodes: int, seed: int) -> DisenLinkDraw:
    """DisenLink's split and negatives (``main_disentangled.py``), which
    Link-MoE's Table 10 cites, under ``seed``.

    One permutation of the rows gives the first ``floor(0.85 R)`` to training;
    of the ``m`` left, the first ``floor(2/3 m)`` go to test and the rest to
    validation, the counts of scikit-learn's two ``train_test_split`` calls.
    Each evaluation row ``(i, j)`` gets `DISENLINK_NEGATIVE_ROUNDS` structured
    negatives ``(i, k)`` against every row of the graph.
    The evaluation pairs then collapse as DisenLink's dense adjacency masks
    collapse them, and a self-pair, which the feature pipeline cannot score,
    is removed.
    """
    generator = torch.Generator().manual_seed(seed)
    num_rows = edges.size(0)
    n_train = int(np.floor(DISENLINK_TRAIN_FRACTION * num_rows))
    n_test = int(np.floor(DISENLINK_TEST_SHARE * (num_rows - n_train)))
    perm = torch.randperm(num_rows, generator=generator)
    rows = {
        "train": edges[perm[:n_train]],
        "test": edges[perm[n_train : n_train + n_test]],
        "valid": edges[perm[n_train + n_test :]],
    }
    edge_keys = torch.unique(edges[:, 0] * num_nodes + edges[:, 1])
    negatives = {}
    for name in ("valid", "test"):
        sources = rows[name][:, 0]
        rounds = [
            torch.stack(
                [sources, _structured_negatives(sources, edge_keys, num_nodes, generator)], dim=1
            )
            for _ in range(DISENLINK_NEGATIVE_ROUNDS)
        ]
        negatives[name] = torch.cat(rounds)
    train = rows["train"]
    lo, hi = torch.minimum(train[:, 0], train[:, 1]), torch.maximum(train[:, 0], train[:, 1])
    split = {
        "train_pos": _unique_pairs(torch.stack([lo, hi], dim=1), num_nodes),
        "valid_pos": _unique_pairs(rows["valid"], num_nodes),
        "test_pos": _unique_pairs(rows["test"], num_nodes),
        "valid_neg": _unique_pairs(negatives["valid"], num_nodes),
        "test_neg": _unique_pairs(negatives["test"], num_nodes),
    }
    counts = {
        "train_rows": n_train,
        "valid_rows": rows["valid"].size(0),
        "test_rows": n_test,
        "valid_neg_rows": negatives["valid"].size(0),
        "test_neg_rows": negatives["test"].size(0),
        "valid_self_pairs": int((rows["valid"][:, 0] == rows["valid"][:, 1]).sum()),
        "test_self_pairs": int((rows["test"][:, 0] == rows["test"][:, 1]).sum()),
        "valid_neg_self_pairs": int((negatives["valid"][:, 0] == negatives["valid"][:, 1]).sum()),
        "test_neg_self_pairs": int((negatives["test"][:, 0] == negatives["test"][:, 1]).sum()),
    }
    return DisenLinkDraw(split=split, counts=counts)


def disenlink_split_path(name: str, seed: int, data_dir: str) -> Path:
    """Where seed ``seed``'s split is written, beside the pinned ones under the
    graph's name suffixed by the protocol."""
    return (
        Path(data_dir)
        / "heterophilic"
        / f"{name}-disenlink"
        / f"split_seed{seed}_r{DISENLINK_SPLIT_REVISION}.npz"
    )


def _check_disenlink_digest(name: str, seed: int, digest: str, where: str) -> None:
    pinned = _DISENLINK_SPLIT_DIGESTS.get(name, {})
    if seed not in pinned:
        raise ValueError(
            f"no pinned DisenLink split for {name!r} at seed {seed}; {where} gives {digest}. "
            f"Pinned seeds: {sorted(pinned)}. Pin it in data._DISENLINK_SPLIT_DIGESTS."
        )
    if digest != pinned[seed]:
        raise ValueError(
            f"the {name} DisenLink split at seed {seed} {where} has digest {digest}, pinned "
            f"{pinned[seed]}. A draw that moved means the random stream changed; restore the "
            "pinned file rather than re-pinning."
        )


def _write_disenlink_split(name: str, seed: int, path: Path, draw: DisenLinkDraw) -> None:
    """The split as ``.npz`` and a sidecar ``.json`` of its digests and
    counts, each written beside its final name and renamed."""
    source = _DISENLINK_SOURCES[name]
    split = {key: draw.split[key].numpy() for key in HETEROPHILIC_SPLIT_ARRAYS}
    sidecar = {
        "dataset": name,
        "protocol": "disenlink",
        "source": f"assets/datasets/musae_raw/{source.filename}",
        "source_compression": "xz",
        "source_sha256": source.sha256,
        "num_nodes": source.num_nodes,
        "attributes": "the source's 'features', standardized per row: "
        "(x - mean(x, dim=1)) / std(x, dim=1), unbiased std, float32",
        "split_seed": seed,
        "revision": DISENLINK_SPLIT_REVISION,
        "train_fraction": DISENLINK_TRAIN_FRACTION,
        "test_share_of_held_out": DISENLINK_TEST_SHARE,
        "negative_rounds": DISENLINK_NEGATIVE_ROUNDS,
        "procedure": "DisenLink's main_disentangled.py, which Link-MoE's Table 10 cites: the "
        "raw directed rows split 85/5/10, five structured negatives (i, k) per evaluation row "
        "(i, j) against every row; train_pos the training rows' distinct undirected edges "
        "without self-loops, each evaluation array its distinct directed pairs without "
        "self-pairs; each positive ranked against its split's whole negative pool",
        "counts": draw.counts,
        "split_digest": split_digest(split),
        "digest": "sha256 of the C-order little-endian int64 bytes of the (n, 2) array",
        "arrays": {
            key: {"shape": list(value.shape), "sha256": split_array_digest(value)}
            for key, value in split.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".{os.getpid()}.tmp"
    npz_tmp = path.with_name(path.name + suffix)
    with npz_tmp.open("wb") as stream:
        np.savez(stream, **split)
    json_tmp = path.with_suffix(".json" + suffix)
    json_tmp.write_bytes(orjson.dumps(sidecar, option=orjson.OPT_INDENT_2))
    npz_tmp.rename(path)
    json_tmp.rename(path.with_suffix(".json"))


def load_disenlink(name: str, seed: int, data_dir: str = "data") -> LinkPredictionData:
    """Load a raw MUSAE graph under DisenLink's setting, the split seed
    ``seed``'s (`draw_disenlink_split`).

    The split is drawn once per graph and seed, written under
    ``data/heterophilic/<name>-disenlink/`` with a sidecar for readers outside
    this package, and held to `_DISENLINK_SPLIT_DIGESTS` whether drawn or read,
    so seed k of every model ranks the same pairs.
    """
    features, edges = read_disenlink_source(name, data_dir)
    num_nodes = features.size(0)
    path = disenlink_split_path(name, seed, data_dir)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            split = {key: torch.from_numpy(archive[key]) for key in HETEROPHILIC_SPLIT_ARRAYS}
        _check_disenlink_digest(
            name, seed, split_digest({k: v.numpy() for k, v in split.items()}), f"at {path}"
        )
        logger.info(f"Loaded the {name} DisenLink split of seed {seed} from {path}")
    else:
        draw = draw_disenlink_split(edges, num_nodes, seed)
        split = draw.split
        _check_disenlink_digest(
            name, seed, split_digest({k: v.numpy() for k, v in split.items()}), "as drawn"
        )
        _write_disenlink_split(name, seed, path, draw)
        logger.info(f"Drew the {name} DisenLink split of seed {seed} and wrote it to {path}")
    logger.info(
        f"Loaded {name} (disenlink, seed {seed}): {num_nodes} nodes, {split['train_pos'].size(0)} "
        f"train edges / {split['valid_pos'].size(0)} valid / {split['test_pos'].size(0)} test "
        f"pairs, {split['valid_neg'].size(0)} / {split['test_neg'].size(0)} negatives"
    )
    return LinkPredictionData(
        vertex_attributes=features,
        num_nodes=num_nodes,
        train_pos=split["train_pos"],
        valid_pos=split["valid_pos"],
        test_pos=split["test_pos"],
        valid_neg=split["valid_neg"],
        test_neg=split["test_neg"],
    )


# ---------------------------------------------------------------------------
# Dispatcher and HeaRT negatives
# ---------------------------------------------------------------------------


def load_dataset(
    name: str,
    data_dir: str = "data",
    *,
    edge_year_min: int | None,
    artifacts: ArtifactSource | None,
    heterophilic_protocol: HeterophilicProtocolName | None = None,
    heterophilic_split_seed: int = PINNED_HETEROPHILIC_SPLIT_SEED,
    seed: int | None = None,
) -> LinkPredictionData:
    """Load a dataset by name, dispatching to the appropriate loader.

    ``edge_year_min`` is the OGB loader's year filter, the parsed
    ``config.DataConfig.edge_filter``; the config validator refuses it off
    ogbl-collab, and the raise here is for a caller that bypasses the config.
    ``heterophilic_protocol`` is ``config.DataConfig.heterophilic_protocol``,
    required on a heterophilic graph and refused elsewhere;
    ``heterophilic_split_seed`` is ``config.DataConfig.heterophilic_split_seed``,
    read under ``heart_existing`` alone and refused elsewhere unless it is the
    pinned seed.
    ``artifacts`` is the site's store of the pinned files, ``None`` for their publishers (`site.Site.artifacts`).
    ``seed`` is the run's ``train.seed``, required under ``disenlink``, whose
    split is drawn under it, and read by no other loader.
    """
    if heterophilic_split_seed != PINNED_HETEROPHILIC_SPLIT_SEED and (
        name not in HETEROPHILIC_DATASETS or heterophilic_protocol != "heart_existing"
    ):
        raise ValueError(
            f"heterophilic_split_seed={heterophilic_split_seed} on {name!r} under "
            f"{heterophilic_protocol!r}; a split seed is read under 'heart_existing' alone."
        )
    if name in OGBL_DATASETS:
        return load_ogbl(name, data_dir, edge_year_min=edge_year_min, artifacts=artifacts)
    if edge_year_min is not None:
        raise ValueError(
            f"edge_year_min={edge_year_min} on {name!r}, which records no year per "
            "training edge; the filter is the OGB loader's."
        )
    if name in PLANETOID_DATASETS:
        return load_planetoid(name, data_dir, artifacts=artifacts)
    if name in MPLP_DATASETS:
        return load_mplp_mat(name, data_dir)
    if name in HETEROPHILIC_DATASETS:
        match heterophilic_protocol:
            case "heart_existing":
                return load_heterophilic(name, heterophilic_split_seed, data_dir)
            case "disenlink":
                if seed is None:
                    raise ValueError(
                        f"{name!r} under disenlink reads the split of a seed; none was given."
                    )
                return load_disenlink(name, seed, data_dir)
            case None:
                raise ValueError(f"{name!r} is read under a protocol; none was given.")
            case unreachable:
                assert_never(unreachable)
    if heterophilic_protocol is not None:
        raise ValueError(
            f"heterophilic_protocol={heterophilic_protocol!r} on {name!r}, not a heterophilic graph."
        )
    raise ValueError(
        f"unknown dataset {name!r}; the loader families are Planetoid "
        f"{sorted(PLANETOID_DATASETS)}, OGB {sorted(OGBL_DATASETS)}, MPLP {sorted(MPLP_DATASETS)} "
        f"and heterophilic {sorted(HETEROPHILIC_DATASETS)}."
    )


def load_heart_negatives(
    name: str,
    data_dir: str = "data",
    *,
    artifacts: ArtifactSource | None,
) -> tuple[Int[Tensor, "n_valid num_neg 2"], Int[Tensor, "n_test num_neg 2"]]:
    """Load the pre-computed HeaRT hard negative samples."""
    valid_neg = heart_mirror.load_negatives(name, "valid", data_dir, artifacts=artifacts)
    test_neg = heart_mirror.load_negatives(name, "test", data_dir, artifacts=artifacts)
    logger.info(
        f"Loaded HeaRT negatives for {name}: valid {tuple(valid_neg.shape)}, "
        f"test {tuple(test_neg.shape)}"
    )
    return valid_neg, test_neg
