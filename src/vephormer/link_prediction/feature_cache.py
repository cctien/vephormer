"""A memo of `compute_token_features`
on disk, keyed by everything its value depends on.

The chunked endpoint kernels cost what the vertex count they propagate over
costs, so on a large graph every edge set a run evaluates -- the feature
bundle, the two context tables, each seed's training negatives -- is a pass
of hours over the same graph, and a second run of the same config pays them
all again. The tables are functions of the
graph and the inventory alone, the bundle of those and the edge sets; a run
that has computed them once has computed them for every later run.

The key is exact rather than descriptive: a digest of the graph's CSR arrays,
of the query edges, of the resolved specs of the classes assembled, of the
canonical, and of the source of every module a kernel runs through. A cache
is then a memo of one pure function, and a stale entry is unreachable rather
than detected: a kernel edit, a different inventory or a different draw is a
different key and so a different file. What the key leaves out is
deliberate -- the compute path and the chunk sizes change the reduction
order and not the value, which ``tests/test_spec_equivalence.py`` pins.

A hit is bitwise the value computed at the miss, so a run reading the cache
computes what a run writing it computed. A file is written whole and then
renamed, so a run killed mid-write leaves nothing a later one could read.
A miss is computed under a lock on the key, so of several runs starting on a
cold memo at once -- the seeds of one arm on a shared filesystem -- one
computes and the rest wait and then hit, rather than each paying the pass and
racing to write one file.
The files are large -- the ogbl-ppa bundle is 7.7 GB, its edge table 1.8 GB
-- and are never pruned here: the log names the file each hit and miss
touched, and deleting the directory is the whole reset.

A key names one edge set, never a union of several. A pass costs what the
vertices it propagates over cost, so the sets of one run are computed in one
pass over their union (`cached_feature_sets`), but each is stored under its
own key: a run that changes one of them -- a larger tick sample, another
seed's negatives -- misses that one and pays one pass for it, where a key of
the union would miss everything it was computed beside. A set that is rows
of a larger one names it (`PoolRows`), and is read out of the larger set's
file where that exists: a tick's sample out of the whole pool a scoring run
has featured.

A drawn edge set is keyed by where it came from and not by what was drawn
(`cached_draw`): the graph, the kind of draw, its seed and its count, with
the edges in the file. A sampler's streams are not promised to agree across
machines, and a draw that differed would key its features differently on
each, every machine paying the pass for a set it alone holds; with the draw
in the file, the first machine to reach a seed draws and the rest train on
what it drew.

Behind the directory sits an optional remote tier (``remote_cache``), asked
on a local miss and pushed to after a compute, under the same keys.
"""

import fcntl
import hashlib
import importlib
import itertools
import os
import pkgutil
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, final

import orjson
import torch
from loguru import logger
from vephormer_workbench.run.memo import CACHE_DIRECTORY, RatedTier, RemoteTier
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

from vephormer.link_prediction.features.canonical import Canonical
from vephormer.link_prediction.features.precompute import FeaturePrecompute
from vephormer.link_prediction.features.spec import FeaturesConfig, TokenClass
from vephormer.link_prediction.tokenize import TokenFeatures
from vephormer.train_common import isolated_rng

_FORMAT: Final = "feature-cache-1"
"""Bumped when the file layout below changes, so an older file is a miss."""

_DRAW_FORMAT: Final = "draw-1"
"""Bumped when a draw's file layout changes or a sampler's meaning does."""

_FEATURE_NAMES: Final = ("phi_u", "phi_v", "phi_e")


def feature_cache_directory(data_dir: str | Path, dataset_name: str) -> Path:
    return Path(data_dir) / CACHE_DIRECTORY / dataset_name


@final
@dataclass(frozen=True)
class FeatureCache:
    """Where one dataset's memo lives: a directory, and the tier behind it."""

    directory: Path
    namespace: str
    """The prefix of this dataset's keys in the remote tier."""
    remote: RemoteTier | None

    def fetch(self, path: Path) -> bool:
        """Whether ``path`` is on disk, asking the remote tier where it is not."""
        if path.exists():
            return True
        if self.remote is None:
            return False
        return self.remote.fetch(self.remote_key(path), path)

    def push(self, path: Path) -> None:
        if self.remote is not None:
            self.remote.push(path, self.remote_key(path))

    def remote_key(self, path: Path) -> str:
        return f"{self.namespace}/{path.relative_to(self.directory).as_posix()}"


@final
@dataclass(frozen=True)
class PoolRows:
    """A larger edge set that a set is rows of: ``edges[rows]`` is the set."""

    edges: Tensor
    rows: Tensor
    """Ascending."""


@final
@dataclass(frozen=True)
class FeatureSet:
    label: str
    edges: Tensor
    pool: PoolRows | None


def _kernel_modules() -> tuple[str, ...]:
    """Every module a feature value is computed through: the whole of the
    features package, enumerated rather than listed so a module added to it
    is in the key without an edit here, plus the assembly layer and what it
    contracts against outside the package."""
    package = importlib.import_module("vephormer.link_prediction.features")
    inside = sorted(f"{package.__name__}.{m.name}" for m in pkgutil.iter_modules(package.__path__))
    return (
        "vephormer_layers.polynomials",
        "vephormer.link_prediction.tokenize",
        "vephormer.link_prediction.sparse.csr",
        "vephormer.link_prediction.sparse.overlap",
        *inside,
    )


def kernel_source_digest() -> str:
    """A digest of the kernel modules' source, so an edit to any of them is
    a new key."""
    digest = hashlib.blake2b(digest_size=16)
    for name in _kernel_modules():
        module = importlib.import_module(name)
        if module.__file__ is None:
            raise RuntimeError(f"{name} has no source file to digest.")
        digest.update(name.encode())
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def _digest_tensor(digest: hashlib._Hash, t: Tensor) -> None:
    t = t.detach().cpu().contiguous()
    digest.update(str(t.dtype).encode())
    digest.update(str(tuple(t.shape)).encode())
    digest.update(t.numpy().tobytes())


def feature_cache_key(
    pre: FeaturePrecompute,
    edges: Tensor,
    features: FeaturesConfig,
    *,
    token_classes: Collection[TokenClass],
    canonical: Canonical,
) -> str:
    """The key of one ``compute_token_features`` call."""
    digest = hashlib.blake2b(digest_size=20)
    digest.update(_FORMAT.encode())
    digest.update(kernel_source_digest().encode())
    _digest_tensor(digest, pre.adj_csr.crow_indices())
    _digest_tensor(digest, pre.adj_csr.col_indices())
    _digest_tensor(digest, edges.to(torch.long))
    classes = sorted(token_classes)
    digest.update(
        orjson.dumps(
            {
                "classes": classes,
                "specs": {c: [s.model_dump() for s in features.table_specs(c)] for c in classes},
                "canonical": canonical.value,
            },
            option=orjson.OPT_SORT_KEYS,
        )
    )
    return digest.hexdigest()


def cached_token_features(
    cache: FeatureCache | None,
    *,
    pre: FeaturePrecompute,
    edges: Tensor,
    features: FeaturesConfig,
    token_classes: Collection[TokenClass],
    canonical: Canonical,
    label: str,
    compute: Callable[[], TokenFeatures],
) -> TokenFeatures:
    """``compute()`` memoized under ``cache``; computed and not stored
    where ``cache`` is ``None``. `cached_feature_sets` of one set."""
    (only,) = cached_feature_sets(
        cache,
        pre=pre,
        sets=[FeatureSet(label, edges, None)],
        features=features,
        token_classes=token_classes,
        canonical=canonical,
        compute=lambda _: compute(),
    )
    return only


def cached_feature_sets(
    cache: FeatureCache | None,
    *,
    pre: FeaturePrecompute,
    sets: Sequence[FeatureSet],
    features: FeaturesConfig,
    token_classes: Collection[TokenClass],
    canonical: Canonical,
    compute: Callable[[Tensor], TokenFeatures],
) -> list[TokenFeatures]:
    """The features of every set, in order: each read from its own file, or
    out of its pool's, and the rest computed by one ``compute`` over their
    union and stored a set a file. One ``compute`` over them all, and nothing
    stored, where ``cache`` is ``None``.

    The three feature tensors are stored; ``edges`` and ``is_edge`` are
    rebuilt from the arguments, since the key already fixes both. The
    result is CPU-resident either way, as the driver's feature function
    is.
    """
    for one in sets:
        if one.pool is not None and not torch.equal(one.pool.edges[one.pool.rows], one.edges):
            raise ValueError(f"{one.label}: the set is not the rows of the pool it names.")
    if cache is None:
        return _compute_union(list(sets), compute)

    def key_of(edges: Tensor) -> str:
        return feature_cache_key(
            pre, edges, features, token_classes=token_classes, canonical=canonical
        )

    def file_of(key: str) -> Path:
        return cache.directory / f"{key}.safetensors"

    def assemble(one: FeatureSet, stored: Mapping[str, Tensor]) -> TokenFeatures:
        return TokenFeatures(
            stored["phi_u"],
            stored["phi_v"],
            stored["phi_e"],
            one.edges.to(torch.long).cpu(),
            pre.is_edge(one.edges).cpu(),
        )

    def write(one: FeatureSet, path: Path, computed: TokenFeatures) -> None:
        _write(
            path,
            computed,
            label=one.label,
            token_classes=token_classes,
            canonical=canonical,
            edges=one.edges,
            pre=pre,
        )
        cache.push(path)

    def read(one: FeatureSet, path: Path) -> TokenFeatures | None:
        if cache.fetch(path):
            logger.info(f"Feature cache hit for {one.label}: {path}")
            return assemble(one, load_file(str(path)))
        if one.pool is None:
            return None
        pool_path = file_of(key_of(one.pool.edges))
        if not cache.fetch(pool_path):
            return None
        logger.info(f"Feature cache hit for {one.label}, as rows of its pool: {pool_path}")
        sliced = assemble(one, _read_rows(pool_path, one.pool.rows))
        write(one, path, sliced)
        return sliced

    cache.directory.mkdir(parents=True, exist_ok=True)
    paths = [file_of(key_of(one.edges)) for one in sets]
    found: list[TokenFeatures | None] = [
        read(one, path) for one, path in zip(sets, paths, strict=True)
    ]
    missing = sorted({path for path, hit in zip(paths, found, strict=True) if hit is None})
    with ExitStack() as locks:
        # In one order on every process, so two runs missing overlapping sets
        # cannot each hold a lock the other waits for.
        for path in missing:
            locks.enter_context(_key_lock(path.with_suffix(".lock"), path.name))
        found = [
            hit if hit is not None else read(one, path)
            for one, path, hit in zip(sets, paths, found, strict=True)
        ]
        owed = [i for i, hit in enumerate(found) if hit is None]
        if owed:
            labels = ", ".join(sets[i].label for i in owed)
            logger.info(f"Feature cache miss for {labels}: computing in one pass, then writing")
            union = _compute_union([sets[i] for i in owed], compute)
            for i, computed in zip(owed, union, strict=True):
                write(sets[i], paths[i], computed)
                found[i] = computed
    return [_present(hit) for hit in found]


def _present(hit: TokenFeatures | None) -> TokenFeatures:
    if hit is None:
        raise RuntimeError("A feature set was neither read nor computed.")
    return hit


def _compute_union(
    sets: list[FeatureSet], compute: Callable[[Tensor], TokenFeatures]
) -> list[TokenFeatures]:
    union = compute(torch.cat([one.edges for one in sets], dim=0))
    offsets = [0, *itertools.accumulate(one.edges.size(0) for one in sets)]
    return [union[offsets[i] : offsets[i + 1]] for i in range(len(sets))]


def _read_rows(path: Path, rows: Tensor) -> dict[str, Tensor]:
    """``rows`` of every tensor in the file, read run by run through the
    mapping, so a sample of a pool of gigabytes reads the sample."""
    breaks = (torch.nonzero(rows[1:] != rows[:-1] + 1).flatten() + 1).tolist()
    starts = [0, *breaks]
    stops = [*breaks, rows.numel()]
    runs = [
        (int(rows[a]), int(rows[b - 1]) + 1) for a, b in zip(starts, stops, strict=True) if b > a
    ]
    with safe_open(str(path), framework="pt") as stored:
        return {
            name: torch.cat([stored.get_slice(name)[lo:hi] for lo, hi in runs], dim=0)
            for name in _FEATURE_NAMES
        }


def draw_key(pre: FeaturePrecompute, provenance: Mapping[str, str | int]) -> str:
    digest = hashlib.blake2b(digest_size=20)
    digest.update(_DRAW_FORMAT.encode())
    _digest_tensor(digest, pre.adj_csr.crow_indices())
    _digest_tensor(digest, pre.adj_csr.col_indices())
    digest.update(orjson.dumps(dict(provenance), option=orjson.OPT_SORT_KEYS))
    return digest.hexdigest()


def cached_draw(
    cache: FeatureCache | None,
    *,
    pre: FeaturePrecompute,
    provenance: Mapping[str, str | int],
    label: str,
    draw: Callable[[], Tensor],
) -> Tensor:
    """The edge set ``provenance`` names on this graph: read where a machine
    has drawn it, and otherwise drawn, under streams seeded from the
    provenance and put back afterwards, and stored. A run that reads the draw
    and a run that makes it therefore continue identically, and with no cache
    the draw is still a function of its provenance alone."""
    key = draw_key(pre, provenance)

    def drawn() -> Tensor:
        # numpy's legacy seeding takes 32 bits.
        with isolated_rng(int(key[:8], 16)):
            return draw().to(torch.long).cpu().contiguous()

    if cache is None:
        return drawn()
    path = cache.directory / "draws" / f"{key}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _key_lock(path.with_suffix(".lock"), label):
        if cache.fetch(path):
            logger.info(f"Draw cache hit for {label}: {path}")
            return load_file(str(path))["edges"]
        edges = drawn()
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        save_file(
            {"edges": edges},
            str(tmp),
            metadata={"format": _DRAW_FORMAT, "label": label}
            | {name: str(value) for name, value in provenance.items()},
        )
        tmp.replace(path)
        logger.info(f"Draw cache wrote {label}: {path}")
        cache.push(path)
    return edges


@contextmanager
def _key_lock(lock_path: Path, label: str) -> Generator[None]:
    """An exclusive lock on one key, held across the miss; a second process
    on the same key blocks here and finds the file on release."""
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info(f"Feature cache for {label}: another process is computing it; waiting")
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write(
    path: Path,
    computed: TokenFeatures,
    *,
    label: str,
    token_classes: Collection[TokenClass],
    canonical: Canonical,
    edges: Tensor,
    pre: FeaturePrecompute,
) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    save_file(
        {
            "phi_u": computed.phi_u.cpu().contiguous(),
            "phi_v": computed.phi_v.cpu().contiguous(),
            "phi_e": computed.phi_e.cpu().contiguous(),
        },
        str(tmp),
        metadata={
            "format": _FORMAT,
            "label": label,
            "classes": ",".join(sorted(token_classes)),
            "canonical": canonical.value,
            "num_edges": str(edges.size(0)),
            "num_nodes": str(pre.num_nodes),
            "nnz": str(pre.adj_csr.col_indices().numel()),
            "kernel_source": kernel_source_digest(),
        },
    )
    tmp.replace(path)
    logger.info(f"Feature cache wrote {label}: {path} ({path.stat().st_size / 2**30:.2f} GiB)")


_QUERY_ROWS_FORMAT: Final = "query-rows-1"
"""Bumped when a held query-rows file's layout changes."""

_QUERY_ROW_MODULES: Final = (
    "vephormer.endpoint_pass",
    "vephormer.two_hop",
    "vephormer.subgraph_tokens",
    "vephormer.subgraph_transformer",
)
"""What a query's held rows are computed through beside the kernel modules:
the pass, the rows of ``M^2`` it reads, the layout and the model's reading."""


def query_rows_key(crow: Tensor, col: Tensor, keys: Tensor, plan: str, canonical: Canonical) -> str:
    """The key of one query set's held rows (`subgraph_transformer.HeldQueryRows`):
    the graph, the set's query keys, the model's query-cell plan as its
    ``repr`` and the canonical, under the source of every module the rows are
    computed through."""
    digest = hashlib.blake2b(digest_size=20)
    digest.update(_QUERY_ROWS_FORMAT.encode())
    digest.update(kernel_source_digest().encode())
    for name in _QUERY_ROW_MODULES:
        module = importlib.import_module(name)
        if module.__file__ is None:
            raise RuntimeError(f"{name} has no source file to digest.")
        digest.update(name.encode())
        digest.update(Path(module.__file__).read_bytes())
    _digest_tensor(digest, crow)
    _digest_tensor(digest, col)
    _digest_tensor(digest, keys)
    digest.update(plan.encode())
    digest.update(canonical.value.encode())
    return digest.hexdigest()


def recompute_bound(
    cache: FeatureCache, expected_bytes: int, recompute_seconds: float
) -> FeatureCache:
    """``cache`` with its remote tier's download floor raised to the rate at which
    fetching ``expected_bytes`` takes as long as computing them, so a download
    slower than the compute is abandoned as a miss and computed instead. The tier
    judges the rate a window at a time, so a fetch that keeps to the floor ends
    within about the compute's time plus a window; a floor already higher stands."""
    remote = cache.remote
    if not isinstance(remote, RatedTier) or recompute_seconds <= 0:
        return cache
    return replace(cache, remote=remote.with_floor(expected_bytes / recompute_seconds))


def cached_query_rows(
    cache: FeatureCache | None,
    *,
    key: str,
    label: str,
    expected_bytes: int,
    recompute_seconds: float,
    compute: Callable[[], Tensor],
) -> Tensor:
    """``compute()`` memoized under ``key`` as ``query_rows/<key>``, computed
    under a lock on the key so one process pays for a miss; computed and not
    stored where ``cache`` is ``None``. CPU-resident either way. A remote fetch
    slower than ``recompute_seconds`` for ``expected_bytes`` is abandoned and
    computed here (`recompute_bound`)."""
    if cache is None:
        return compute().cpu()
    path = cache.directory / "query_rows" / f"{key}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    bounded = recompute_bound(cache, expected_bytes, recompute_seconds)
    with _key_lock(path.with_suffix(".lock"), label):
        if bounded.fetch(path):
            logger.info(f"Query-rows cache hit for {label}: {path}")
            return load_file(str(path))["rows"]
        logger.info(f"Query-rows cache miss for {label}: computing, then writing")
        rows = compute().cpu().contiguous()
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        save_file(
            {"rows": rows},
            str(tmp),
            metadata={"format": _QUERY_ROWS_FORMAT, "label": label, "rows": str(rows.size(0))},
        )
        tmp.replace(path)
        logger.info(
            f"Query-rows cache wrote {label}: {path} ({path.stat().st_size / 2**30:.2f} GiB)"
        )
        cache.push(path)
    return rows
