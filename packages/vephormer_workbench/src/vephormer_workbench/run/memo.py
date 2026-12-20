"""A memo of files keyed by content, on a local directory and, where it has one, a remote tier behind it.

An object is immutable and named by the key the memo gives it, a digest of everything its value depends on,
so there is no invalidation and no listing: a reader asks for one key and either has the bytes or does not.
A file lands under a temporary name and is renamed, so a killed writer or reader leaves nothing a later one
could read. The tier is any `RemoteTier`: a directory (`DirectoryTier`) or a store
over the network, which never fails the memo, every failure of its own reading as a miss.

It imports nothing of this package but the ports it fills, so a record-layer module may keep a memo.
"""

import fcntl
import os
import shutil
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, final, runtime_checkable

from loguru import logger

CACHE_DIRECTORY: Final = "feature_cache"
"""The directory under a data directory that the tier mirrors: a file's path
under it is its key."""


@runtime_checkable
class RemoteTier(Protocol):
    """What a cache asks of the tier behind it. No method raises on a failure
    of the network or the store. Checkable at runtime for the test suite's
    type hook, which meets it in the tensor modules' signatures."""

    def fetch(self, key: str, destination: Path) -> bool:
        """``destination`` holds the object on a true return, written whole
        and renamed; untouched on a false one."""
        ...

    def has(self, key: str) -> bool: ...

    def push(self, source: Path, key: str) -> bool:
        """Whether the object is in the tier afterwards."""
        ...


@runtime_checkable
class RatedTier(RemoteTier, Protocol):
    """A tier that abandons a download slower than a floor, which a reader that could compute the
    object itself may raise."""

    def with_floor(self, bytes_per_second: float) -> RemoteTier:
        """This tier, its floor raised to ``bytes_per_second``; a floor already higher stands."""
        ...


def partial_path(destination: Path) -> Path:
    return destination.with_name(f"{destination.name}.{os.getpid()}.part")


@final
@dataclass(frozen=True)
class DirectoryTier:
    """The tier as a directory: a shared filesystem's, and the test suite's."""

    root: Path

    def fetch(self, key: str, destination: Path) -> bool:
        source = self.root / key
        if not source.is_file():
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(destination)
        shutil.copyfile(source, partial)
        partial.replace(destination)
        return True

    def has(self, key: str) -> bool:
        return (self.root / key).is_file()

    def push(self, source: Path, key: str) -> bool:
        target = self.root / key
        if target.is_file():
            return True
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(target)
        shutil.copyfile(source, partial)
        partial.replace(target)
        return True


def fetch_store(
    tier: RemoteTier, prefix: str, names: Sequence[str], marker: str, destination: Path
) -> bool:
    """A directory of several files, complete or absent: the marker is read
    first and written last on both sides, and the directory appears under its
    name only with every file in it."""
    if not tier.has(f"{prefix}/{marker}"):
        return False
    partial = destination.with_name(f"{destination.name}.fetch-{os.getpid()}")
    shutil.rmtree(partial, ignore_errors=True)
    if not all(tier.fetch(f"{prefix}/{name}", partial / name) for name in (*names, marker)):
        shutil.rmtree(partial, ignore_errors=True)
        return False
    try:
        partial.rename(destination)
    except OSError:
        # Another process completed the same store first.
        shutil.rmtree(partial, ignore_errors=True)
    return True


def push_store(
    tier: RemoteTier, directory: Path, prefix: str, names: Sequence[str], marker: str
) -> bool:
    if tier.has(f"{prefix}/{marker}"):
        return True
    return all(tier.push(directory / name, f"{prefix}/{name}") for name in (*names, marker))


def memoized_file(
    root: Path, key: str, *, remote: RemoteTier | None, write: Callable[[Path], None]
) -> Path:
    """``root / key``, complete: read where it lies, fetched from ``remote``
    under ``key`` where it does not, and otherwise written by ``write`` and
    pushed.

    ``write`` fills a temporary name beside the file, renamed once it returns,
    so a writer killed mid-file leaves nothing a later reader takes for the
    object. The processes of one machine that miss one key at once -- the
    seeds of a queue, the tiles of a node -- queue on a lock on it, so one
    fetches or writes and the rest find the file.
    """
    path = root / key
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with _key_lock(path.with_name(f"{path.name}.lock"), key):
        if path.is_file():
            return path
        if remote is not None and remote.fetch(key, path):
            return path
        partial = partial_path(path)
        try:
            write(partial)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(path)
        if remote is not None:
            remote.push(path, key)
    return path


@final
@dataclass(frozen=True, slots=True)
class FileMemo:
    """`run.ports.MemoStore` over a local directory and, where it has one, the remote tier behind it
    (`memoized_file`), which a project's shell builds and hands its computing core."""

    root: Path
    remote: RemoteTier | None

    def file(self, key: str, write: Callable[[Path], None], *, shared: bool) -> Path:
        return memoized_file(self.root, key, remote=self.remote if shared else None, write=write)

    def scratch(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root


@contextmanager
def _key_lock(lock_path: Path, key: str) -> Generator[None]:
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info(f"Cache: another process is making {key}; waiting for it")
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
