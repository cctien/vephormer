"""Files held to a pinned size and SHA-256, and the cache directories they are built in."""

import fcntl
import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import final

import orjson
from pydantic import BaseModel, ConfigDict, model_validator

from vephormer.data_sources import FileDigest


@final
class ArtifactError(RuntimeError):
    """A dataset artifact cannot be acquired or verified."""


def safe_relative_path(value: str) -> str:
    """Require a normalized relative POSIX path, including on Windows readers."""
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
        or str(path) != value
        or value == "."
    ):
        raise ArtifactError(f"unsafe artifact path {value!r}")
    return value


@final
class ArchiveLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    root: str
    members: dict[str, FileDigest]

    @model_validator(mode="after")
    def check_paths(self):
        safe_relative_path(self.root)
        if len(PurePosixPath(self.root).parts) != 1 or not self.members:
            raise ValueError("an archive needs one root and a nonempty file inventory")
        for path in self.members:
            safe_relative_path(path)
        return self


def file_digest(path: Path) -> FileDigest:
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return FileDigest(size=path.stat().st_size, sha256=checksum)


def verify_file(path: Path, expected: FileDigest) -> None:
    if not path.is_file() or path.stat().st_size != expected.size:
        raise ArtifactError(
            f"missing or truncated artifact: {path} (expected {expected.size} bytes)"
        )
    if file_digest(path) != expected:
        raise ArtifactError(
            f"SHA-256 mismatch for {path}; remove this corrupt cache file and retry"
        )


@contextmanager
def exclusive_lock(path: Path) -> Generator[None]:
    """Serialize cache writers across processes; process death releases the lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def write_json(path: Path, value: BaseModel | dict) -> None:
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(
        orjson.dumps(data, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n"
    )
    temporary.replace(path)
