r"""The columns of $M^2$ for every vertex, built once per graph and read per
batch; and the sparse column machinery the build and the readers share.

A column $M^2 e_u$ is supported on $u$'s two-hop neighbourhood, and the exact
entries the probe correction reads at depth 4 -- a token's entries to the
query endpoints through depth 3, the query's own blocks through depth 4 --
are all entries of those columns at the endpoints: depth 2 read directly,
depth 3 as one step of $M$ from a column read at a token's endpoint, and the
block at 4 as a product of two columns. Expanding a column per batch pays
its size with multiplicity, every two-hop path counted and then summed away
by a sort, and pays it again at every step an endpoint recurs, which on a
graph with hubs is thousands of times an epoch. Built once, the rows hold the
distinct entries, and a batch's work is a gather and binary searches.

The rows are CSR over the column's vertex $u$: row $u$ holds the pairs
$(x, (M^2)_{x u})$ with $x$ ascending, so a key ``column * n + x`` built
from rows taken in column order is sorted by construction. Placement follows
size: on the compute device where the rows fit beside the model, in a
memory-mapped file on the host otherwise, gathered through pinned memory --
the file is what lets several processes of one machine share one copy
through the page cache. A store directory memoizes the build by a digest of
the CSR and the operator, so every seed and run on one graph shares it; a
graph without a store, a thinned epoch's for one, is built in memory or in
a temporary directory and discarded with it.
"""

import atexit
import hashlib
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never, final

import numpy as np
import orjson
import torch
from jaxtyping import Float, Int
from loguru import logger
from vephormer_workbench.run.memo import RemoteTier, fetch_store, push_store
from torch import Tensor

from vephormer.link_prediction.config import ProbeOperatorName
from vephormer.link_prediction.sparse.csr import chunk_bounds, csr_row_ids, expand_csr_rows

_FORMAT: str = "two_hop_rows/1"
"""Bumped when the on-disk layout or the entries' definition changes, so an
older store is unreachable rather than misread."""

_STORE_FILES: tuple[str, ...] = ("crow.i64", "col.i32", "val.f32")
_STORE_MARKER: str = "done.json"
"""Written last and read first: a store without it is absent."""

_CHUNK_ENTRIES: int = 1 << 27
"""Two-hop entries with multiplicity expanded per build chunk, bounding the
keys sorted at once to about a gigabyte."""

_DEVICE_FRACTION: float = 0.25
"""The share of the device's free memory the rows may take to live there."""

_DEVICE_RESERVE: int = 16 << 30
"""Bytes of the device's free memory ``device`` placement leaves for the
rest of the run: the model, its tables and a scored batch's activations."""

type TwoHopPlacement = Literal["exact", "bound", "device"]
"""How the rows are placed, which changes no value they hold.
``bound``: by the expansion's upper bound on their bytes, decided before the
build -- on the compute device where the bound is within `_DEVICE_FRACTION` of
its free memory, in the memory-mapped host file otherwise.
``exact``: as ``bound``, then rows that went to the host file move to the
device once their exact bytes, known from the build or the store, are within
that share, since the bound counts every two-hop path with its multiplicity and
can exceed the exact size several times over.
``device``: as ``exact``, but the rows move wherever their exact bytes leave
`_DEVICE_RESERVE` free, rather than within a share of the free memory, which
on a large card withholds more than the rest of the run needs."""


def inverse_degree(degree: Float[Tensor, " n"]) -> Float[Tensor, " n"]:
    """``1 / d`` where ``d > 0`` and ``0`` at an isolated vertex, whose ``P`` row is zero."""
    return torch.where(degree > 0, 1.0 / degree.clamp_min(1.0), torch.zeros_like(degree))


def lookup(
    keys: Int[Tensor, " S"], values: Float[Tensor, " S"], wanted: Int[Tensor, " W"]
) -> Float[Tensor, " W"]:
    """The stored value at each wanted key and ``0`` where the key is absent,
    ``keys`` sorted and unique."""
    if keys.numel() == 0:
        return torch.zeros(wanted.shape, dtype=values.dtype, device=values.device)
    wanted = wanted.to(keys.dtype)
    position = torch.searchsorted(keys, wanted).clamp_(max=keys.numel() - 1)
    zero = torch.zeros((), dtype=values.dtype, device=values.device)
    return torch.where(keys[position] == wanted, values[position], zero)


def expand_step(
    keys: Int[Tensor, " S"],
    values: Float[Tensor, " S"],
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    inv_degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
) -> tuple[Int[Tensor, " S2"], Float[Tensor, " S2"]]:
    """One application of ``M`` to sparse columns keyed ``column * n + vertex``:
    ``(M x)_y = sum_{x in N(y)} M_{yx} x_x``, each stored entry expanded over
    its vertex's neighbours and the duplicates summed. Returns sorted unique
    keys in the keys' own dtype, which the caller has sized to the key range."""
    n = inv_degree.numel()
    column = torch.div(keys, n, rounding_mode="floor")
    vertex = keys - column * n
    row_of, flat = expand_csr_rows(crow, vertex.long())
    y = col[flat]
    spread_keys = column[row_of] * n + y.to(keys.dtype)
    match operator:
        case "A":
            weight = values[row_of]
        case "P":
            weight = values[row_of] * inv_degree[y]
        case "D+A" | "D-A":
            # The Laplacians keep a diagonal term, ``d_x`` times the entry at
            # its own vertex, beside the signed spread over the neighbours.
            sign = 1.0 if operator == "D+A" else -1.0
            degree = torch.where(inv_degree > 0, 1.0 / inv_degree.clamp_min(1e-30), 0.0)
            weight = torch.cat([sign * values[row_of], values * degree[vertex.long()]])
            spread_keys = torch.cat([spread_keys, keys])
        case unreachable:
            assert_never(unreachable)
    new_keys, inverse = torch.unique(spread_keys, return_inverse=True)
    summed = torch.zeros(new_keys.numel(), dtype=values.dtype, device=values.device)
    return new_keys, summed.index_add_(0, inverse, weight)


def two_hop_digest(crow: Tensor, col: Tensor, operator: ProbeOperatorName) -> str:
    """The store key: the CSR arrays, the operator and the format."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(_FORMAT.encode())
    digest.update(operator.encode())
    for t in (crow, col):
        t = t.detach().cpu().contiguous()
        digest.update(str(t.dtype).encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


@final
@dataclass(frozen=True)
class TwoHopRows:
    """Column ``u`` of ``M^2`` for every vertex ``u``, CSR over ``u`` with the
    entries of a row ascending in ``x``. ``crow`` sits on the compute device
    and, where the entries live on the host, ``crow_host`` beside them."""

    n: int
    operator: ProbeOperatorName
    crow: Int[Tensor, " n_plus_1"]
    col: Int[Tensor, " nnz"]
    val: Float[Tensor, " nnz"]
    crow_host: Int[Tensor, " n_plus_1"] | None
    """``None`` where the entries live on the device."""

    @property
    def on_device(self) -> bool:
        return self.crow_host is None

    @torch.compiler.disable
    def gather(
        self, vertices: Int[Tensor, " R"]
    ) -> tuple[Int[Tensor, " S"], Int[Tensor, " S"], Float[Tensor, " S"]]:
        """The rows of ``vertices`` concatenated in order, on the compute
        device: ``(row_of, x, value)`` with ``row_of`` the position in
        ``vertices`` and each row's ``x`` ascending.

        Outside the compiled graph: the host path reads a mapped file and
        pins memory, which dynamo cannot trace, and the output's size is
        data-dependent either way."""
        if self.crow_host is None:
            row_of, flat = expand_csr_rows(self.crow, vertices)
            return row_of, self.col[flat].long(), self.val[flat]
        # The rows are contiguous runs of the mapped file, concatenated by
        # numpy straight into pinned memory -- one C-level pass, where a
        # torch copy per run pays a dispatch each on rows of a few thousand
        # entries -- and shipped in one transfer; the bookkeeping of which
        # run is which stays on the device, where a row expansion over the
        # batch costs nothing.
        row_of, _ = expand_csr_rows(self.crow, vertices)
        on_host = vertices.cpu()
        starts = self.crow_host[on_host].tolist()
        lengths = (self.crow_host[on_host + 1] - self.crow_host[on_host]).tolist()
        total = sum(lengths)
        col = torch.empty(total, dtype=torch.int32).pin_memory()
        val = torch.empty(total, dtype=torch.float32).pin_memory()
        col_host, val_host = self.col.numpy(), self.val.numpy()
        runs = [(start, start + length) for start, length in zip(starts, lengths, strict=True)]
        if total:
            np.concatenate([col_host[a:b] for a, b in runs], out=col.numpy())
            np.concatenate([val_host[a:b] for a, b in runs], out=val.numpy())
        device = vertices.device
        return (
            row_of,
            col.to(device, non_blocking=True).long(),
            val.to(device, non_blocking=True),
        )


def _expansion_sizes(crow: Tensor, col: Tensor, degree: Tensor) -> Tensor:
    """``sum_{x in N(u)} d_x`` per vertex: the entries with multiplicity a
    column's expansion produces, an upper bound on its distinct entries."""
    return torch.zeros_like(degree).index_add_(0, csr_row_ids(crow), degree[col])


@final
@dataclass(frozen=True)
class RemoteStores:
    """The tier behind a store directory: a store is fetched from it where
    the directory lacks one and pushed to it once built, under ``prefix``
    and the store's own name."""

    tier: RemoteTier
    prefix: str


def _store_complete(store: Path) -> bool:
    return (store / _STORE_MARKER).is_file()


_WARM_BLOCK: int = 1 << 28
"""Bytes per read of the sequential pass that warms a store."""


def _warm(path: Path) -> None:
    """Read the file through once, in order, so the mapping's pages come out
    of the page cache. A gather touches a few thousand entries at thousands of
    offsets, which on a cold network filesystem is a round trip per page --
    measured on a cluster's Lustre, a run that had just written its 32 GiB
    store stepped within a minute, and one that found it on disk had not
    stepped after twenty."""
    started = time.monotonic()
    with open(path, "rb", buffering=0) as handle:
        block = bytearray(_WARM_BLOCK)
        while handle.readinto(block):
            pass
    logger.info(
        f"Two-hop rows: warmed {path.name} ({path.stat().st_size / 2**30:.1f} GiB) "
        f"in {time.monotonic() - started:.0f}s"
    )


def _load(store: Path, device: torch.device) -> TwoHopRows:
    meta = orjson.loads((store / _STORE_MARKER).read_bytes())
    for name in ("col.i32", "val.f32"):
        _warm(store / name)
    n = int(meta["n"])
    nnz = int(meta["nnz"])
    crow_host = torch.from_numpy(np.fromfile(store / "crow.i64", dtype=np.int64, count=n + 1))
    # Copy-on-write mappings: private, shared through the page cache while
    # untouched, and writable as far as torch is concerned.
    col = torch.from_numpy(np.memmap(store / "col.i32", dtype=np.int32, mode="c", shape=(nnz,)))
    val = torch.from_numpy(np.memmap(store / "val.f32", dtype=np.float32, mode="c", shape=(nnz,)))
    return TwoHopRows(
        n=n,
        operator=meta["operator"],
        crow=crow_host.to(device),
        col=col,
        val=val,
        crow_host=crow_host,
    )


def build_two_hop_rows(
    crow: Int[Tensor, " n_plus_1"],
    col: Int[Tensor, " nnz"],
    degree: Float[Tensor, " n"],
    operator: ProbeOperatorName,
    device: torch.device,
    store: Path | None,
    remote: RemoteStores | None = None,
    *,
    placement: TwoHopPlacement = "exact",
) -> TwoHopRows:
    """The rows for the graph given, read from ``store`` where a complete
    build sits there or ``remote`` holds one, and built otherwise, on
    ``device`` chunk by chunk.

    Placement is by size: the rows stay on the device where the expansion's
    upper bound on their bytes is within `_DEVICE_FRACTION` of its free
    memory, and go to a memory-mapped file otherwise -- under ``store``, or
    under a temporary directory removed at exit where none is given. A
    store is written to a temporary name and renamed complete last, so a
    reader never sees a partial build and concurrent builders of one graph
    end with one identical store. Under ``placement="exact"`` rows built or read
    into the host file move to the device once their exact bytes fit there
    (`TwoHopPlacement`).
    """
    if store is not None and remote is not None and not _store_complete(store):
        fetch_store(
            remote.tier, f"{remote.prefix}/{store.name}", _STORE_FILES, _STORE_MARKER, store
        )
    if store is not None and _store_complete(store):
        logger.info(f"Two-hop rows: reading {store}")
        return _place(_load(store, device), device, placement)
    n = degree.numel()
    crow, col, degree = crow.to(device), col.to(device), degree.to(device)
    inv_degree = inverse_degree(degree)
    sizes = _expansion_sizes(crow, col, degree)
    upper_bytes = 8 * int(sizes.clamp(max=n).sum())
    free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
    to_device = device.type == "cuda" and upper_bytes <= _DEVICE_FRACTION * free
    bounds = chunk_bounds(sizes, _CHUNK_ENTRIES)
    logger.info(
        f"Two-hop rows: building for {n:,} vertices in {len(bounds)} chunk(s), "
        f"{int(sizes.sum()):,} entries with multiplicity, "
        f"{'on the device' if to_device else 'on the host'}"
    )
    if to_device:
        return _build_on_device(crow, col, inv_degree, operator, n, bounds, device)
    if store is None:
        scratch = Path(tempfile.mkdtemp(prefix="two_hop_"))
        atexit.register(shutil.rmtree, scratch, ignore_errors=True)
        built = _build_to_store(crow, col, inv_degree, operator, n, bounds, device, scratch)
        return _place(built, device, placement)
    built = _build_to_store(crow, col, inv_degree, operator, n, bounds, device, store)
    if remote is not None:
        push_store(remote.tier, store, f"{remote.prefix}/{store.name}", _STORE_FILES, _STORE_MARKER)
    return _place(built, device, placement)


def _place(rows: TwoHopRows, device: torch.device, placement: TwoHopPlacement) -> TwoHopRows:
    """``rows`` on the device where `TwoHopPlacement`'s rule admits their exact
    bytes, as they are otherwise."""
    if rows.on_device or device.type != "cuda":
        return rows
    exact = rows.col.numel() * (rows.col.element_size() + rows.val.element_size())
    free = torch.cuda.mem_get_info(device)[0]
    match placement:
        case "bound":
            return rows
        case "exact":
            fits = exact <= _DEVICE_FRACTION * free
            rule = f"{_DEVICE_FRACTION} of the device's free {free / 2**30:.1f} GiB"
        case "device":
            fits = exact + _DEVICE_RESERVE <= free
            rule = (
                f"the device's free {free / 2**30:.1f} GiB less {_DEVICE_RESERVE / 2**30:.0f} GiB"
            )
        case _ as unreachable:
            assert_never(unreachable)
    if not fits:
        logger.info(f"Two-hop rows: {exact / 2**30:.2f} GiB stay on the host, over {rule}")
        return rows
    logger.info(f"Two-hop rows: {exact / 2**30:.2f} GiB moved to the device, within {rule}")
    return TwoHopRows(
        n=rows.n,
        operator=rows.operator,
        crow=rows.crow,
        col=rows.col.to(device),
        val=rows.val.to(device),
        crow_host=None,
    )


def _chunk_rows(
    lo: int,
    hi: int,
    crow: Tensor,
    col: Tensor,
    inv_degree: Tensor,
    operator: ProbeOperatorName,
    n: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(counts, x, value)`` of the columns of vertices ``[lo, hi)``: the
    one-hots expanded twice, keyed ``local * n + x`` in 64 bits since a
    chunk's key range is up to ``n^2``."""
    width = hi - lo
    keys = torch.arange(width, device=device, dtype=torch.int64) * n + torch.arange(
        lo, hi, device=device
    )
    values = torch.ones(width, dtype=torch.float32, device=device)
    for _ in range(2):
        keys, values = expand_step(keys, values, crow, col, inv_degree, operator)
    local = torch.div(keys, n, rounding_mode="floor")
    x = keys - local * n
    counts = torch.bincount(local, minlength=width)
    return counts, x, values


def _build_on_device(
    crow: Tensor,
    col: Tensor,
    inv_degree: Tensor,
    operator: ProbeOperatorName,
    n: int,
    bounds: list[tuple[int, int]],
    device: torch.device,
) -> TwoHopRows:
    counts_parts, x_parts, val_parts = [], [], []
    for lo, hi in bounds:
        counts, x, values = _chunk_rows(lo, hi, crow, col, inv_degree, operator, n, device)
        counts_parts.append(counts)
        x_parts.append(x.to(torch.int32))
        val_parts.append(values)
    counts_all = torch.cat(counts_parts)
    crow2 = torch.zeros(n + 1, dtype=torch.int64, device=device)
    crow2[1:] = torch.cumsum(counts_all, 0)
    return TwoHopRows(
        n=n,
        operator=operator,
        crow=crow2,
        col=torch.cat(x_parts),
        val=torch.cat(val_parts),
        crow_host=None,
    )


def _build_to_store(
    crow: Tensor,
    col: Tensor,
    inv_degree: Tensor,
    operator: ProbeOperatorName,
    n: int,
    bounds: list[tuple[int, int]],
    device: torch.device,
    store: Path,
) -> TwoHopRows:
    store.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=store.name + ".partial-", dir=store.parent))
    counts_parts = []
    nnz = 0
    with open(partial / "col.i32", "wb") as f_col, open(partial / "val.f32", "wb") as f_val:
        for i, (lo, hi) in enumerate(bounds):
            counts, x, values = _chunk_rows(lo, hi, crow, col, inv_degree, operator, n, device)
            counts_parts.append(counts.cpu())
            f_col.write(x.to(torch.int32).cpu().numpy().tobytes())
            f_val.write(values.cpu().numpy().tobytes())
            nnz += x.numel()
            if (i + 1) % 20 == 0 or i + 1 == len(bounds):
                logger.info(f"  two-hop chunk {i + 1}/{len(bounds)}: {nnz:,} entries so far")
    crow2 = torch.zeros(n + 1, dtype=torch.int64)
    crow2[1:] = torch.cumsum(torch.cat(counts_parts), 0)
    crow2.numpy().tofile(partial / "crow.i64")
    (partial / _STORE_MARKER).write_bytes(
        orjson.dumps({"format": _FORMAT, "n": n, "nnz": nnz, "operator": operator})
    )
    try:
        partial.rename(store)
    except OSError:
        # A concurrent builder of the same graph finished first, with the
        # same content.
        shutil.rmtree(partial, ignore_errors=True)
    logger.info(f"Two-hop rows: wrote {store} ({nnz:,} entries, {8 * nnz / 2**30:.2f} GiB)")
    return _load(store, device)
