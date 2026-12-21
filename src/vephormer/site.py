"""What the place a run executes adds to it: where its results are cited from, who hears of them, and what it
need not compute or download again.

A run needs none of it. `LocalSite` keeps everything on this disk and reads every input from its publisher, and
it is the site of a checkout that defines no other. A launch reads the site once (`current_site`) and hands it to
what it runs, so nothing below the entry points reads it. A checkout adds its own as the module `SITE_MODULE`, whose
``SITE`` is a `Site`, so the training code names no repository, bucket, tracker or account.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Final, Protocol, final, runtime_checkable

from vephormer_workbench.run.memo import RemoteTier
from vephormer_workbench.run.run_records import RunProvenance

from vephormer.artifacts import ArchiveLayout
from vephormer.data_sources import CHECKOUT, FileDigest

SITE_MODULE: Final = "vephormer.home"
"""The module a checkout defines its own site in, found by name, so nothing here imports it."""
IDENTITY_FILE: Final = "identity.toml"
"""Where a checkout says whose it is, which only a checkout with a site of its own holds."""


@runtime_checkable
class Tracker(Protocol):
    """One seed's run on a dashboard. Neither method raises, and neither waits without a bound."""

    def log(self, metrics: Mapping[str, float], step: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class ArtifactSource(Protocol):
    """A store of the files `data_sources.toml` pins, each held to its pin."""

    def file(self, relative_path: str, data_dir: str) -> Path: ...

    def archive(
        self, relative_path: str, data_dir: str, pin: FileDigest
    ) -> tuple[ArchiveLayout, Callable[[], Path]]:
        """An archive's file inventory, and what fetches the archive itself."""
        ...


@runtime_checkable
class Site(Protocol):
    @property
    def results(self) -> Path | None:
        """The repository runs are cited from, which a run writes to from a citable commit alone;
        ``None`` where there is none."""
        ...

    @property
    def output_root(self) -> str:
        """The directory a config that names none writes its runs under."""
        ...

    @property
    def artifacts(self) -> ArtifactSource | None:
        """Where the datasets' files are read from; ``None`` for their publishers."""
        ...

    def publish(self, run_dir: Path) -> None:
        """Hand on every complete record under ``run_dir``."""
        ...

    def feature_tier(self) -> RemoteTier | None:
        """The store behind the feature cache, shared between machines."""
        ...

    def open_tracker(
        self,
        *,
        dataset: str,
        arm: str,
        seed: int,
        config: Mapping[str, Any],
        provenance: RunProvenance,
        run_dir: Path,
    ) -> Tracker | None: ...


@final
@dataclass(frozen=True, slots=True)
class LocalSite:
    """This disk alone."""

    results: None = None
    output_root: str = "results"
    artifacts: None = None

    def publish(self, run_dir: Path) -> None:
        """The record is where the run wrote it."""

    def feature_tier(self) -> None:
        return None

    def open_tracker(
        self,
        *,
        dataset: str,
        arm: str,
        seed: int,
        config: Mapping[str, Any],
        provenance: RunProvenance,
        run_dir: Path,
    ) -> None:
        return None


@cache
def current_site() -> Site:
    """This checkout's site, read once a process.

    Raises:
        TypeError: The checkout's module defines no `Site`, or the checkout names its owner and has no module.
    """
    if find_spec(SITE_MODULE) is None:
        if (CHECKOUT / IDENTITY_FILE).is_file():
            raise TypeError(
                f"{CHECKOUT / IDENTITY_FILE} names whose checkout this is, but {SITE_MODULE} is missing, so its runs "
                "would keep to this disk, unpublished"
            )
        return LocalSite()
    found = import_module(SITE_MODULE).SITE
    if not isinstance(found, Site):
        raise TypeError(f"{SITE_MODULE}.SITE is a {type(found).__name__}, which is no Site")
    return found
