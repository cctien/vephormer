"""What of a project's identity vephormer_workbench reads: the time zone its records are stamped in and the
Trackio Space its seeds report to.

vephormer_workbench holds no identity of its own, so a project hands it in through its declaration
(`commands.declaration.Declaration.identity`), built from wherever the project keeps what reveals who runs
it, and every process of the project reads the same values (`current`).
A project that declares none reveals nobody: its runs are stamped in UTC and track no run.
"""

import zoneinfo
from datetime import datetime
from functools import cache
from importlib.metadata import entry_points
from typing import Final, final

from pydantic import BaseModel, ConfigDict, Field, field_validator

ENTRY_POINT_GROUP: Final = "vephormer_workbench"
ENTRY_POINT_NAME: Final = "project"
"""Where a project registers its declaration (`commands.declaration.load`)."""

DEFAULT_TIME_ZONE: Final = "UTC"


@final
class ProjectIdentity(BaseModel):
    """What of a project's identity vephormer_workbench reads; the defaults reveal nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    time_zone: str = DEFAULT_TIME_ZONE
    """The IANA name of the zone run ids and every record's timestamps are written in
    (`run.run_records.make_timestamp`)."""
    trackio_space: str | None = Field(default=None, min_length=1)
    """The private Hugging Face Space every seed reports to, ``<account>/<name>``
    (`trackio_session`); ``None`` where the project tracks no run."""

    @field_validator("time_zone")
    @classmethod
    def _known_zone(cls, name: str) -> str:
        try:
            zoneinfo.ZoneInfo(name)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"{name!r} is no IANA time zone this machine knows") from error
        return name

    @property
    def zone(self) -> zoneinfo.ZoneInfo:
        return zoneinfo.ZoneInfo(self.time_zone)


def format_timestamp(instant: datetime, zone: zoneinfo.ZoneInfo) -> str:
    """``instant`` as a run id's timestamp: its wall time in ``zone`` suffixed ``_UTC±n``.

    The suffix is whole hours, floored, which is what `run.run_index.run_instant` reads back,
    so a zone whose offset is not a whole number of hours orders its runs only to within that
    fraction.
    """
    local = instant.astimezone(zone)
    utc_offset = local.utcoffset()
    assert utc_offset is not None
    utc_offset_hours = int(utc_offset.total_seconds() // 3600)
    return local.strftime("%Y%m%d_%H%M%S") + f"_UTC{utc_offset_hours:+d}"


@cache
def current() -> ProjectIdentity:
    """The identity of the project whose environment this is, its declaration's, read once a
    process; the defaults where no project registers one, as in vephormer_workbench's own checkout.

    Raises:
        SystemExit: more than one distribution registers a declaration, or what one registers
            carries no `ProjectIdentity`.
    """
    found = entry_points(group=ENTRY_POINT_GROUP, name=ENTRY_POINT_NAME)
    match len(found):
        case 0:
            return ProjectIdentity()
        case 1:
            (point,) = found
        case _:
            named = ", ".join(sorted(point.value for point in found))
            raise SystemExit(f"more than one vephormer_workbench declaration in this environment: {named}")
    identity = getattr(point.load(), "identity", None)
    if not isinstance(identity, ProjectIdentity):
        raise SystemExit(f"{point.value} carries no vephormer_workbench ProjectIdentity")
    return identity
