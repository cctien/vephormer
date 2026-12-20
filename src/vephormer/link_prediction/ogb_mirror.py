"""Install original OGB archives and read them without OGB's own downloader.

The archive comes from OGB's host as `data_sources.toml` pins it, or from the
site's own store where it keeps one (`site.ArtifactSource`); either way it is
the same bytes, held to one digest, and OGB parses verified local files.
Raw files and official splits retain their bytes and order. Installations are
keyed by the archive digest and the OGB/PyG/torch processing contract, and are
published only after processing succeeds. Legacy OGB directories are never
trusted implicitly or overwritten. The file lock covers extraction and first
processing; the thread lock protects OGB's temporary torch-load settings.
"""

import csv
import hashlib
import importlib.metadata
import shutil
import stat
import sys
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import final

from vephormer import artifacts
from vephormer.data_sources import FileDigest
from vephormer.public_data import data_sources, download, public_root
from vephormer.site import current_site


@final
@dataclass(frozen=True)
class OgbSource:
    filename: str
    root: str
    split: str
    license: str


OGB_SOURCES = {
    "ogbl-collab": OgbSource("collab.zip", "collab", "time", "ODC-BY"),
    "ogbl-ddi": OgbSource("ddi.zip", "ddi", "target", "CC0-1.0"),
    "ogbl-ppa": OgbSource("ppassoc.zip", "ppassoc", "throughput", "CC0-1.0"),
    "ogbl-citation2": OgbSource("citation-v2.zip", "citation-v2", "time", "ODC-BY"),
}
_OGB_THREAD_LOCK = threading.RLock()
_PROCESSING_REVISION = 1


def public_archive(name: str):
    """The archive's public source, whose URL must end in the file OGB names."""
    sources = data_sources().ogb
    if name not in sources:
        raise artifacts.ArtifactError(
            f"data_sources.toml pins no OGB archive for {name!r}; pinned: {sorted(sources)}"
        )
    archive = sources[name]
    if archive.url.rsplit("/", 1)[-1] != OGB_SOURCES[name].filename:
        raise artifacts.ArtifactError(f"data_sources.toml's {name} URL does not end in its archive")
    return archive


def archive_path(name: str) -> str:
    if name not in OGB_SOURCES:
        raise ValueError(f"unknown OGB dataset {name!r}; implemented: {sorted(OGB_SOURCES)}")
    return f"ogb/{name}/{OGB_SOURCES[name].filename}"


def _metadata(name: str) -> dict[str, str]:
    distribution = importlib.metadata.distribution("ogb")
    with Path(distribution.locate_file("ogb/linkproppred/master.csv")).open() as stream:
        rows = csv.DictReader(stream)
        metadata = {row[""]: row[name] for row in rows}
    source = OGB_SOURCES[name]
    if (
        metadata["version"] != "1"
        or metadata["download_name"] != source.root
        or metadata["split"] != source.split
        or metadata["url"].rsplit("/", 1)[-1] != source.filename
    ):
        raise artifacts.ArtifactError(
            f"installed OGB metadata for {name} disagrees with its source here"
        )
    return metadata


def required_files(name: str) -> set[str]:
    metadata = _metadata(name)
    raw = {"edge", "num-node-list", "num-edge-list"}
    if metadata["has_node_attr"] == "True":
        raw.add("node-feat")
    if metadata["has_edge_attr"] == "True":
        raw.add("edge-feat")
    for key in ("additional node files", "additional edge files"):
        if metadata[key] != "None":
            raw.update(metadata[key].split(","))
    return (
        {f"raw/{name}.csv.gz" for name in raw}
        | {f"split/{metadata['split']}/{split}.pt" for split in ("train", "valid", "test")}
        | {"RELEASE_v1.txt"}
    )


def archive_members(archive: zipfile.ZipFile, root: str) -> dict[str, zipfile.ZipInfo]:
    """Reject paths outside the declared root, links, and duplicate members."""
    members = {}
    seen = set()
    for info in archive.infolist():
        path = info.filename.rstrip("/")
        artifacts.safe_relative_path(path)
        if path in seen:
            raise artifacts.ArtifactError(f"duplicate archive member {path!r}")
        seen.add(path)
        parts = PurePosixPath(path).parts
        mode = info.external_attr >> 16
        if parts[0] != root or stat.S_ISLNK(mode):
            raise artifacts.ArtifactError(f"unexpected archive member {info.filename!r}")
        if info.is_dir():
            continue
        if len(parts) < 2 or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise artifacts.ArtifactError(f"non-regular archive member {info.filename!r}")
        members[str(PurePosixPath(*parts[1:]))] = info
    return members


def inspect_archive(path: Path, name: str) -> artifacts.ArchiveLayout:
    """Read every member to verify ZIP CRCs and compute the extracted-file inventory."""
    source = OGB_SOURCES[name]
    with zipfile.ZipFile(path) as archive:
        members = archive_members(archive, source.root)
        missing = required_files(name) - members.keys()
        if missing:
            raise artifacts.ArtifactError(f"{name} archive lacks required files: {sorted(missing)}")
        digests = {}
        for relative, info in members.items():
            with archive.open(info) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            digests[relative] = FileDigest(size=info.file_size, sha256=digest)
    return artifacts.ArchiveLayout(root=source.root, members=digests)


def extract_archive(path: Path, destination: Path, layout: artifacts.ArchiveLayout) -> None:
    """Extract the exact inventoried tree; no archive-selected path escapes destination."""
    with zipfile.ZipFile(path) as archive:
        members = archive_members(archive, layout.root)
        if members.keys() != layout.members.keys():
            raise artifacts.ArtifactError("archive inventory differs from the pinned manifest")
        for relative, info in members.items():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            artifacts.verify_file(target, layout.members[relative])


def _processing_key() -> str:
    versions = [str(_PROCESSING_REVISION)] + [
        f"{name}={importlib.metadata.version(name)}" for name in ("ogb", "torch-geometric", "torch")
    ]
    return hashlib.sha256("\n".join(versions).encode()).hexdigest()[:16]


def read_local(name: str, root: Path):
    """Use OGB's parser with explicit metadata and its optional version probe disabled.

    Blocking the optional ``outdated`` import prevents its own and OGB's
    background PyPI checks. No OGB module or version is substituted. The two
    torch-load aliases are saved separately so third-party patches survive.
    """
    import functools

    import torch

    metadata = _metadata(name) | {"dir_path": str(root)}
    missing = [path for path in required_files(name) if not (root / path).is_file()]
    if missing:
        raise artifacts.ArtifactError(f"incomplete OGB installation for {name}: {missing}")
    with _OGB_THREAD_LOCK:
        had_outdated = "outdated" in sys.modules
        original_outdated = sys.modules.get("outdated")
        sys.modules["outdated"] = None
        try:
            from ogb.linkproppred import PygLinkPropPredDataset
        finally:
            if had_outdated:
                sys.modules["outdated"] = original_outdated
            else:
                sys.modules.pop("outdated", None)

        @final
        class LocalDataset(PygLinkPropPredDataset):
            def download(self):
                raise artifacts.ArtifactError(
                    f"OGB tried to download {name}; its installed tree is incomplete"
                )

        original_serialization_load = torch.serialization.load
        original_torch_load = torch.load
        torch.serialization.load = functools.partial(
            original_serialization_load, weights_only=False
        )
        torch.load = torch.serialization.load
        try:
            dataset = LocalDataset(name=name, meta_dict=metadata)
            return dataset[0], dataset.get_edge_split()
        finally:
            torch.serialization.load = original_serialization_load
            torch.load = original_torch_load


def _public_archive(name: str, data_dir: str):
    """The archive's layout from OGB's host and what downloads it, the layout read from
    the verified archive once and kept beside it, so an installed dataset
    loads without hashing its archive again."""
    archive = public_archive(name)
    directory = public_root(data_dir) / "ogb" / name
    destination = directory / OGB_SOURCES[name].filename
    layout_path = directory / f"{archive.sha256}.layout.json"
    if not layout_path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        layout = inspect_archive(download(archive, destination), name)
        artifacts.write_json(layout_path, layout)
    layout = artifacts.ArchiveLayout.model_validate_json(layout_path.read_bytes())
    return layout, lambda: download(archive, destination)


def load_ogb(name: str, data_dir: str):
    """Acquire and process one pinned archive, returning its PyG graph and OGB splits."""
    source, digest = current_site().artifacts, public_archive(name).digest
    layout, acquire = (
        _public_archive(name, data_dir)
        if source is None
        else source.archive(archive_path(name), data_dir, digest)
    )
    if layout.root != OGB_SOURCES[name].root:
        raise artifacts.ArtifactError(f"{name}'s archive layout has root {layout.root!r}")
    if not required_files(name) <= layout.members.keys():
        raise artifacts.ArtifactError(f"{name}'s archive layout omits required OGB files")

    parent = Path(data_dir) / "ogb" / "mirror" / name / digest.sha256
    root = parent / _processing_key()
    with artifacts.exclusive_lock(parent / ".lock"):
        if root.is_dir():
            try:
                for path, expected in layout.members.items():
                    artifacts.verify_file(root / path, expected)
                artifacts.verify_file(
                    root / "processed/geometric_data_processed.pt",
                    FileDigest.model_validate_json((root / "processed-digest.json").read_bytes()),
                )
                return read_local(name, root)
            except artifacts.ArtifactError, FileNotFoundError:
                shutil.rmtree(root)

        path = acquire()
        for abandoned in parent.glob(".install-*"):
            if abandoned.is_dir():
                shutil.rmtree(abandoned)
        with tempfile.TemporaryDirectory(prefix=".install-", dir=parent) as staging:
            staged = Path(staging) / "dataset"
            staged.mkdir()
            extract_archive(path, staged, layout)
            graph, splits = read_local(name, staged)
            artifacts.write_json(
                staged / "processed-digest.json",
                artifacts.file_digest(staged / "processed/geometric_data_processed.pt"),
            )
            staged.rename(root)
        return graph, splits
