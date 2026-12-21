"""The site a run of this project executes at (`vephormer_workbench.run.site`), with the store of the datasets' pinned files it
may keep, which only this project's data takes.

A run needs none of it. `LOCAL` keeps everything on this disk and reads every input from its publisher, and it is
the site of a checkout that defines no other. A checkout adds its own as the module `SITE_MODULE`, whose ``SITE`` is
a `Site`; a launch reads it once (`current_site`) and hands it to what it runs, so nothing below the entry points
reads it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, final, runtime_checkable

from vephormer_workbench.run import site as run_site
from vephormer_workbench.run.memo import RemoteTier
from vephormer_workbench.run.run_records import RunProvenance
from vephormer_workbench.run.site import LocalSite, Tracker, find_site

from vephormer.artifacts import ArchiveLayout
from vephormer.data_sources import CHECKOUT, FileDigest

SITE_MODULE: Final = "vephormer.home"
"""The module a checkout defines its own site in, found by name, so nothing here imports it."""
IDENTITY_FILE: Final = "identity.toml"
"""Where a checkout says whose it is, which only a checkout with a site of its own holds."""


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
class Site(run_site.Site, Protocol):
    @property
    def artifacts(self) -> ArtifactSource | None:
        """Where the datasets' files are read from; ``None`` for their publishers."""
        ...


@final
@dataclass(frozen=True, slots=True)
class ProjectSite:
    """A site, and the store of the datasets this project reads through it."""

    site: run_site.Site
    artifacts: ArtifactSource | None

    @property
    def results(self) -> Path | None:
        return self.site.results

    @property
    def output_root(self) -> str:
        return self.site.output_root

    def publish(self, run_dir: Path) -> None:
        self.site.publish(run_dir)

    def feature_tier(self) -> RemoteTier | None:
        return self.site.feature_tier()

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
        return self.site.open_tracker(
            dataset=dataset,
            arm=arm,
            seed=seed,
            config=config,
            provenance=provenance,
            run_dir=run_dir,
        )


LOCAL: Final = ProjectSite(LocalSite(), None)
"""This disk alone, every dataset read from its publisher."""


def current_site() -> Site:
    """This checkout's site, read once a process (`vephormer_workbench.run.site.find_site`).

    Raises:
        TypeError: The checkout names its owner and has no site module, or the module's ``SITE`` is no `Site`.
    """
    return find_site(SITE_MODULE, CHECKOUT / IDENTITY_FILE, LOCAL)
