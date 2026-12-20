"""The datasets' files from their publishers, as ``data_sources.toml`` pins them.

Each archive is pinned by size and SHA-256, so a download is used only once it is the archive the pin names, and a
host that moves is a one-line edit there.
Everything lands under ``<data_dir>/public/``, and every file built from an archive is checked against the
digest ``data_sources.toml`` gives it.

A file tracked under ``assets/datasets/`` is read from the tracked copy where the checkout has one, and otherwise
downloaded from its publisher (`dataset_asset`); either way the bytes are the served file's, checked against
its pin.
"""

import functools
import hashlib
import lzma
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, assert_never

from loguru import logger

from vephormer.artifacts import ArtifactError, exclusive_lock, verify_file
from vephormer.data_sources import (
    CHECKOUT,
    DataSources,
    PublicArchive,
    TrackedAsset,
    load_data_sources,
)

DATASET_ASSETS_DIR: Final = CHECKOUT / "assets" / "datasets"
"""Where a checkout may hold the dataset files `data_sources.toml` lists under ``assets``."""

DOWNLOAD_BACKOFF_SEC: Final = (5.0, 15.0, 60.0)
CONNECT_TIMEOUT_SEC: Final = 30.0
READ_TIMEOUT_SEC: Final = 120.0
"""Between two chunks of a download, not for the whole archive."""


@functools.cache
def data_sources() -> DataSources:
    return load_data_sources(CHECKOUT)


def public_root(data_dir: str) -> Path:
    return Path(data_dir) / "public"


def retry_transfer[T](
    attempt: Callable[[], T], *, sleep: Callable[[float], None] = time.sleep
) -> T:
    """Retry transport failures and HTTP 408/429/5xx; a 4xx is the URL's fault and raises."""
    import httpx

    for index in range(len(DOWNLOAD_BACKOFF_SEC) + 1):
        try:
            return attempt()
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            status = (
                error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            )
            transient = status is None or status in (408, 429) or 500 <= status < 600
            if not transient or index == len(DOWNLOAD_BACKOFF_SEC):
                raise
            delay = DOWNLOAD_BACKOFF_SEC[index]
            logger.warning(f"Download failed ({type(error).__name__}); retrying in {delay:g}s")
            sleep(delay)
    raise AssertionError("retry loop exhausted without returning or raising")


def _stream(url: str, partial: Path) -> None:
    import httpx

    timeout = httpx.Timeout(READ_TIMEOUT_SEC, connect=CONNECT_TIMEOUT_SEC)
    with (
        httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response,
        partial.open("wb") as output,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(chunk_size=1 << 20):
            output.write(chunk)


def download(archive: PublicArchive, destination: Path) -> Path:
    """The archive at ``destination``, downloaded where absent and verified either way.

    A file already there that fails its digest is replaced rather than trusted.
    """
    with exclusive_lock(destination.with_name(destination.name + ".lock")):
        if destination.is_file():
            try:
                verify_file(destination, archive.digest)
                return destination
            except ArtifactError:
                logger.warning(f"{destination} fails its pinned digest; downloading it again")
                destination.unlink()
        partial = destination.with_name(destination.name + ".part")
        logger.info(f"Downloading {archive.url} ({archive.size / 1e6:.0f} MB)")
        try:
            retry_transfer(lambda: _stream(archive.url, partial))
        except Exception as error:
            raise ArtifactError(
                f"cannot download {archive.url} ({type(error).__name__}: {error}); "
                f"where the host moved, update data_sources.toml"
            ) from error
        verify_file(partial, archive.digest)
        partial.replace(destination)
        return destination


def _tracked_asset(path: str) -> TrackedAsset:
    assets = data_sources().assets
    if path not in assets:
        raise KeyError(
            f"{path!r} is no tracked dataset file; data_sources.toml lists {sorted(assets)}"
        )
    return assets[path]


def _served_name(path: str, asset: TrackedAsset) -> str:
    match asset.compression:
        case "none":
            return path
        case "xz":
            return path.removesuffix(".xz")
        case unreachable:
            assert_never(unreachable)


def _decompress(stored: bytes, asset: TrackedAsset) -> bytes:
    match asset.compression:
        case "none":
            return stored
        case "xz":
            return lzma.decompress(stored)
        case unreachable:
            assert_never(unreachable)


def dataset_asset(path: str, data_dir: str) -> bytes:
    """The served bytes of the dataset file tracked at ``assets/datasets/<path>``.

    The tracked copy is read where it exists, and a copy that fails its pin
    raises rather than falling back, since the checkout holds it wrongly.
    Where the checkout has no copy, the served file is downloaded to
    ``<data_dir>/public/assets/`` under its served name and verified there.

    Raises:
        ValueError: The tracked copy's served bytes are not the pinned ones.
        ArtifactError: The download failed or is not the pinned file.
    """
    asset = _tracked_asset(path)
    tracked = DATASET_ASSETS_DIR / path
    if tracked.is_file():
        served = _decompress(tracked.read_bytes(), asset)
        found = hashlib.sha256(served).hexdigest()
        if len(served) != asset.source.size or found != asset.source.sha256:
            raise ValueError(
                f"{tracked} holds {len(served)} bytes of sha256 {found}, not the pinned "
                f"{asset.source.size} bytes of {asset.source.sha256}."
            )
        return served
    destination = public_root(data_dir) / "assets" / _served_name(path, asset)
    logger.info(f"{tracked} is absent; reading {asset.source.url}")
    return download(asset.source, destination).read_bytes()
