"""The public sources the datasets are built from, read from ``data_sources.toml`` into frozen models.

The file names each archive's URL, size and SHA-256, the digest of every file built from it, and the served
file each copy under ``assets/datasets/`` holds. It sits at the checkout's root, and this module imports no
torch, so a terminal reads it for free.
"""

import tomllib
from pathlib import Path
from typing import Annotated, Final, Literal, final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

CHECKOUT: Final = Path(__file__).resolve().parents[2]
DATA_SOURCES_FILE: Final = "data_sources.toml"

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


@final
class DataFileError(ValueError):
    """A file at the checkout's root that cannot be read as its schema."""


@final
class FileDigest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    size: int = Field(ge=0)
    sha256: Sha256


@final
class PublicArchive(BaseModel):
    """One archive as its publisher serves it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(pattern=r"^https://")
    size: int = Field(ge=0)
    sha256: Sha256
    license: str = Field(min_length=1)

    @property
    def digest(self) -> FileDigest:
        return FileDigest(size=self.size, sha256=self.sha256)


@final
class HeartSource(BaseModel):
    """HeaRT's archive and the packed files built from it, keyed by the path each is
    stored under, so a pack built on any machine is one file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    archive: PublicArchive
    root: str = Field(min_length=1)
    """The archive's top directory, holding one directory per dataset."""
    artifacts: dict[str, FileDigest] = Field(min_length=1)


type AssetCompression = Literal["none", "xz"]
"""How a tracked copy stores the served bytes: as they are, or xz-compressed."""


@final
class TrackedAsset(BaseModel):
    """A file tracked under ``assets/datasets/`` and the file its publisher
    serves, which the tracked copy holds byte for byte once decompressed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    compression: AssetCompression
    source: PublicArchive
    """The served file; its size and SHA-256 are of the bytes served, never of
    the compressed copy."""


@final
class DataSources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    heart: HeartSource
    ogb: dict[str, PublicArchive] = Field(min_length=1)
    """OGB's original archives by dataset name, the bytes it serves."""
    assets: dict[str, TrackedAsset] = Field(min_length=1)
    """The files under ``assets/datasets/``, by their path there."""

    @field_validator("assets")
    @classmethod
    def _suffix_names_the_compression(
        cls, assets: dict[str, TrackedAsset]
    ) -> dict[str, TrackedAsset]:
        for path, asset in assets.items():
            if (asset.compression == "xz") != path.endswith(".xz"):
                raise ValueError(
                    f"{path}: an xz-compressed copy ends in .xz and no other copy does"
                )
        return assets


def read_frozen[T: BaseModel](path: Path, model: type[T]) -> T:
    try:
        return model.model_validate(tomllib.loads(path.read_text()))
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise DataFileError(f"{path} is malformed: {error}") from error


def load_data_sources(root: Path) -> DataSources:
    path = root / DATA_SOURCES_FILE
    if not path.is_file():
        raise DataFileError(f"{path} is missing; every checkout carries it.")
    return read_frozen(path, DataSources)
