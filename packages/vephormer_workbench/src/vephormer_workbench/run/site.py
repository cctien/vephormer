"""What the place a run executes adds to it: where its results are cited from, who hears of them, and what it
need not compute again.

A run needs none of it. `LocalSite` keeps everything on this disk, and it is the site of a checkout that defines
no other. A checkout adds its own as a module the project names, whose ``SITE`` is a `Site` (`find_site`), so the
training code names no repository, bucket, tracker or account, and a launch reads the site once and hands it to
what it runs.

This module imports none of the modules that publish, track, reach a bucket or read a secret, which
`records_site.RecordsSite` composes, so a copy of a project that keeps only its local site carries none of them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Protocol, final, runtime_checkable

from vephormer_workbench.run.memo import RemoteTier
from vephormer_workbench.run.run_records import RunProvenance


@runtime_checkable
class Tracker(Protocol):
    """One seed's run on a dashboard. Neither method raises, and neither waits without a bound."""

    def log(self, metrics: Mapping[str, float], step: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class Site(Protocol):
    @property
    def results(self) -> Path | None:
        """The repository runs are cited from, which a run writes to from a citable commit alone;
        ``None`` where there is none."""
        ...

    @property
    def output_root(self) -> str:
        """The directory, relative to the checkout, that a config naming no output folder writes its runs under."""
        ...

    def publish(self, run_dir: Path) -> None:
        """Hand on every complete record under ``run_dir``; a launch calls it only where it publishes at all."""
        ...

    def feature_tier(self) -> RemoteTier | None:
        """The store behind the memo of costly passes, shared between machines.

        Each call reads the environment anew, provisioning and logging, so a launch calls it once a process.
        """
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
    ) -> Tracker | None:
        """The seed's run on the site's dashboard, ``arm`` its config's stem or the run's name; ``None`` where
        the site keeps none or it did not answer."""
        ...


@final
@dataclass(frozen=True, slots=True)
class LocalSite:
    """This disk alone."""

    results: None = None
    output_root: str = "results"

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
def find_site[S: Site](module: str, owner_file: Path, local: S) -> S:
    """The checkout's site: ``module``'s ``SITE`` where the checkout holds the module, else ``local``; read once a
    process.

    A checkout holding ``owner_file`` says whose it is, so one missing its module is refused rather than run on
    ``local``, whose runs would keep to this disk, unpublished.

    Raises:
        TypeError: The checkout names its owner and holds no ``module``, or the module's ``SITE`` is no `Site`.
    """
    if find_spec(module) is None:
        if owner_file.is_file():
            raise TypeError(
                f"{owner_file} names whose checkout this is, but {module} is missing, so its runs would keep to "
                "this disk, unpublished"
            )
        return local
    found = import_module(module).SITE
    if not isinstance(found, Site):
        raise TypeError(f"{module}.SITE is a {type(found).__name__}, which is no Site")
    return found
