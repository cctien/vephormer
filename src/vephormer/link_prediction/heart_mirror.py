"""The HeaRT artifacts as this project stores them: the pack, and the fetch.

HeaRT (Li, Shomer, Mao et al., NeurIPS 2023) publishes the Planetoid splits
and node features, and the hard evaluation negatives for all seven Planetoid
and OGBL datasets, as one 880 MB tarball, whose source `data_sources.toml`
names and pins.

The artifacts are stored per file: the tarball is one object, so a Cora run
reading it whole decompresses 880 MB to read 21 MB of it. Here each dataset's
split, features and negatives are separate files, and a run reads only what
its evaluation settings name.
The files are built here from the tarball, once a dataset, unless the site keeps
a store of them (`site.ArtifactSource`), and each is held to the digest
`data_sources.toml` gives it, so the two paths yield the same bytes.

The negatives are stored packed, which is lossless and about five times
smaller. HeaRT corrupts one endpoint at a time -- for a positive ``(s, t)``
the first half of its row fixes ``s`` and varies the target, the second half
fixes ``t`` and varies the source (``heart_negatives/create_heart_negatives.py``
upstream) -- so of the ``2 * K`` int64 stored per positive, ``K`` are two
constants repeated. Storing the two constants and the varying column, in the
narrowest integer type the node count admits, is the whole compression;
`unpack_negatives` reconstructs the published array exactly.
"""

import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Final, Literal, final

import numpy as np
import torch
from jaxtyping import Float, Int
from loguru import logger
from torch import Tensor

from vephormer.artifacts import (
    ArtifactError,
    exclusive_lock,
    file_digest,
    safe_relative_path,
    verify_file,
)
from vephormer.public_data import data_sources, download, public_root
from vephormer.site import ArtifactSource

SplitName = Literal["valid", "test"]

PLANETOID_DATASETS: Final = ("cora", "citeseer", "pubmed")
OGBL_DATASETS: Final = ("ogbl-collab", "ogbl-ddi", "ogbl-ppa", "ogbl-citation2")
SPLITS: Final[tuple[SplitName, ...]] = ("valid", "test")
SPLIT_EDGE_FILES: Final = ("train_pos", "valid_pos", "test_pos", "valid_neg", "test_neg")

_NEGATIVE_HALVES = 2
"""HeaRT corrupts the source in one half of a row and the target in the other,
so a row's negative count must be even for the pack to address the halves."""


@final
class HeartMirrorError(RuntimeError):
    """A fetch or an unpack that cannot yield the published artifact."""


# ---------------------------------------------------------------------------
# The pack
# ---------------------------------------------------------------------------


def negatives_path(dataset_name: str, split: SplitName) -> str:
    return f"heart_negatives/{dataset_name}/{split}.safetensors"


def planetoid_split_path(dataset_name: str) -> str:
    return f"planetoid/{dataset_name}/split.safetensors"


def planetoid_features_path(dataset_name: str) -> str:
    return f"planetoid/{dataset_name}/features.safetensors"


def narrow(values: np.ndarray) -> Tensor:
    """Cast non-negative ids to the narrowest signed integer type holding them.

    Signed rather than unsigned: torch's unsigned types above ``uint8`` are
    limited dtypes that most operations refuse, and the byte width -- which is
    the whole saving -- is the same either way.
    """
    smallest = int(values.min(initial=0))
    if smallest < 0:
        raise HeartMirrorError(f"node ids must be non-negative; found {smallest}.")
    largest = int(values.max(initial=0))
    for dtype in (np.int16, np.int32):
        if largest <= np.iinfo(dtype).max:
            return torch.from_numpy(values.astype(dtype))
    return torch.from_numpy(values.astype(np.int64))


def pack_negatives(samples: np.ndarray) -> dict[str, Tensor]:
    """Pack one published ``(n, K, 2)`` negative array.

    Raises where the row layout is not HeaRT's head-and-tail corruption, since
    the pack stores one endpoint per half and would otherwise silently drop the
    variation it assumed was constant.
    """
    if samples.ndim != 3 or samples.shape[2] != 2:
        raise HeartMirrorError(f"expected negatives of shape (n, K, 2); got {samples.shape}.")
    n_positives, n_negatives, _ = samples.shape
    if n_negatives % _NEGATIVE_HALVES != 0:
        raise HeartMirrorError(f"expected an even negative count per positive; got {n_negatives}.")
    half = n_negatives // _NEGATIVE_HALVES

    fixed_source = samples[:, 0, 0]
    fixed_target = samples[:, -1, 1]
    if not np.array_equal(
        samples[:, :half, 0], np.broadcast_to(fixed_source[:, None], (n_positives, half))
    ):
        raise HeartMirrorError(
            "the first half of a row does not hold one source: the negatives are not in "
            "HeaRT's head-and-tail layout, and packing them would discard real variation."
        )
    if not np.array_equal(
        samples[:, half:, 1], np.broadcast_to(fixed_target[:, None], (n_positives, half))
    ):
        raise HeartMirrorError(
            "the second half of a row does not hold one target: the negatives are not in "
            "HeaRT's head-and-tail layout, and packing them would discard real variation."
        )

    return {
        "fixed_source": narrow(np.ascontiguousarray(fixed_source)),
        "fixed_target": narrow(np.ascontiguousarray(fixed_target)),
        "corrupt_target": narrow(np.ascontiguousarray(samples[:, :half, 1])),
        "corrupt_source": narrow(np.ascontiguousarray(samples[:, half:, 0])),
    }


def unpack_negatives(packed: dict[str, Tensor]) -> Int[Tensor, "n_positives n_negatives 2"]:
    """Reconstruct the published ``(n, K, 2)`` int64 array from its pack."""
    corrupt_target = packed["corrupt_target"]
    corrupt_source = packed["corrupt_source"]
    n_positives, half = corrupt_target.shape
    samples = torch.empty((n_positives, half * _NEGATIVE_HALVES, 2), dtype=torch.long)
    samples[:, :half, 0] = packed["fixed_source"].long().unsqueeze(1)
    samples[:, :half, 1] = corrupt_target.long()
    samples[:, half:, 0] = corrupt_source.long()
    samples[:, half:, 1] = packed["fixed_target"].long().unsqueeze(1)
    return samples


# ---------------------------------------------------------------------------
# Building the packs from the tarball
# ---------------------------------------------------------------------------


def read_edges(path: Path) -> np.ndarray:
    """Read a tab-separated edge list, dropping self-loops as the loader does."""
    pairs = [
        (int(source), int(target))
        for source, target in (line.split("\t") for line in path.read_text().strip().splitlines())
        if int(source) != int(target)
    ]
    return np.asarray(pairs, dtype=np.int64)


def _published_features(feature_path: Path) -> Tensor:
    """HeaRT's ``gnn_feature`` pickle's ``entity_embedding``, read by torch's
    restricted unpickler, which loads tensors and containers and runs no code."""
    return torch.load(feature_path, weights_only=True)["entity_embedding"]


def pack_features(feature_path: Path) -> dict[str, Tensor]:
    """Pack node features, narrowing binary bag-of-words to ``uint8``.

    Cora and CiteSeer carry 0/1 indicators stored as float32, so the cast is
    exact and quarters the object; PubMed's are TF-IDF and stay float32.
    """
    embedding = _published_features(feature_path)
    is_binary = bool(torch.isin(embedding, torch.tensor([0.0, 1.0], dtype=embedding.dtype)).all())
    if is_binary:
        return {"entity_embedding": embedding.to(torch.uint8)}
    return {"entity_embedding": embedding.to(torch.float32)}


def pack_dataset(source_dir: Path, dataset_name: str) -> dict[str, dict[str, Tensor]]:
    """Every pack of one dataset, keyed by its stored path, each checked to
    reconstruct the published array it came from.

    The check is not optional: an unpack that disagrees with its source by one
    entry ranks a positive against the wrong pool and still reports a plausible
    metric.
    """
    packs = {}
    for split in SPLITS:
        samples_path = source_dir / f"heart_{split}_samples.npy"
        if not samples_path.is_file():
            raise HeartMirrorError(f"{samples_path} is missing from the HeaRT extraction.")
        samples = np.asarray(np.load(samples_path, mmap_mode="r"))
        packed = pack_negatives(samples)
        if not np.array_equal(unpack_negatives(packed).numpy(), samples):
            raise HeartMirrorError(
                f"{dataset_name}/{split}: the pack does not reconstruct the published negatives."
            )
        packs[negatives_path(dataset_name, split)] = packed
        del samples

    if dataset_name not in PLANETOID_DATASETS:
        return packs

    edges = {name: read_edges(source_dir / f"{name}.txt") for name in SPLIT_EDGE_FILES}
    split = {name: narrow(values) for name, values in edges.items()}
    for name, tensor in split.items():
        if not torch.equal(tensor.long(), torch.from_numpy(edges[name])):
            raise HeartMirrorError(f"{dataset_name}/{name}: the split does not survive the pack.")
    packs[planetoid_split_path(dataset_name)] = split

    feature_path = source_dir / "gnn_feature"
    features = pack_features(feature_path)
    expected = _published_features(feature_path).to(torch.float32)
    if not torch.equal(features["entity_embedding"].to(torch.float32), expected):
        raise HeartMirrorError(f"{dataset_name}: node features do not survive the pack.")
    packs[planetoid_features_path(dataset_name)] = features
    return packs


def _extract_dataset(tarball: Path, root: str, dataset_name: str, destination: Path) -> Path:
    """Extract the regular files of ``<root>/<dataset_name>/`` alone, refusing
    any other kind of member there, in one streaming pass over the archive."""
    prefix = PurePosixPath(root) / dataset_name
    target = destination / dataset_name
    target.mkdir(parents=True)
    with tarfile.open(tarball, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.parent != prefix:
                continue
            safe_relative_path(member.name)
            if not member.isfile():
                raise HeartMirrorError(f"{tarball}: {member.name} is not a regular file.")
            stream = archive.extractfile(member)
            if stream is None:
                raise HeartMirrorError(f"{tarball}: cannot read {member.name}.")
            with stream, (target / path.name).open("xb") as output:
                shutil.copyfileobj(stream, output, length=1 << 20)
    if not any(target.iterdir()):
        raise HeartMirrorError(f"{tarball} holds no {prefix}/ directory.")
    return target


def public_artifact(relative_path: str, data_dir: str) -> Path:
    """One artifact built from HeaRT's public tarball, with every other pack of
    its dataset, and held to the digest `data_sources.toml` pins."""
    from safetensors.torch import save_file

    source = data_sources().heart
    if relative_path not in source.artifacts:
        raise ArtifactError(
            f"{relative_path!r} is not a HeaRT artifact data_sources.toml pins; "
            f"pinned: {sorted(source.artifacts)}"
        )
    root = public_root(data_dir)
    path = root / relative_path
    dataset_name = PurePosixPath(relative_path).parts[1]
    with exclusive_lock(root / "heart" / f"{dataset_name}.lock"):
        if path.is_file():
            verify_file(path, source.artifacts[relative_path])
            return path
        tarball = download(source.archive, root / "heart" / PurePosixPath(source.archive.url).name)
        with tempfile.TemporaryDirectory(prefix=".build-", dir=root / "heart") as staging:
            extracted = _extract_dataset(tarball, source.root, dataset_name, Path(staging))
            packs = pack_dataset(extracted, dataset_name)
            for relative, pack in packs.items():
                built = Path(staging) / relative
                built.parent.mkdir(parents=True, exist_ok=True)
                save_file(pack, str(built))
                if relative not in source.artifacts:
                    raise ArtifactError(f"data_sources.toml pins no digest for {relative!r}.")
                if file_digest(built) != source.artifacts[relative]:
                    raise ArtifactError(
                        f"{relative} built from {source.archive.url} is not the pinned file "
                        f"({file_digest(built)} against {source.artifacts[relative]})."
                    )
            for relative in packs:
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (Path(staging) / relative).replace(root / relative)
        logger.info(f"{dataset_name}: built {len(packs)} HeaRT artifacts from the public tarball")
        return path


def _artifact(relative_path: str, data_dir: str, artifacts: ArtifactSource | None) -> Path:
    """From the site's own store where it keeps one, else built from the public tarball."""
    return (
        public_artifact(relative_path, data_dir)
        if artifacts is None
        else artifacts.file(relative_path, data_dir)
    )


# ---------------------------------------------------------------------------
# The reads the loaders use
# ---------------------------------------------------------------------------


def load_negatives(
    dataset_name: str, split: SplitName, data_dir: str, *, artifacts: ArtifactSource | None
) -> Int[Tensor, "n_positives n_negatives 2"]:
    """Fetch and reconstruct one split's published hard negatives."""
    from safetensors.torch import load_file

    path = _artifact(negatives_path(dataset_name, split), data_dir, artifacts)
    return unpack_negatives(load_file(path))


def load_negative_positives(
    dataset_name: str, split: SplitName, data_dir: str, *, artifacts: ArtifactSource | None
) -> Int[Tensor, "n_positives 2"]:
    """The positive edge each negative row was generated for.

    The pack stores the two fixed endpoints outright, so this reads two small
    vectors where the published array requires the ``(i, 0, 0)`` and
    ``(i, -1, 1)`` corners of a multi-gigabyte one.
    """
    from safetensors.torch import load_file

    packed = load_file(_artifact(negatives_path(dataset_name, split), data_dir, artifacts))
    return torch.stack((packed["fixed_source"].long(), packed["fixed_target"].long()), dim=1)


def load_planetoid_split(
    dataset_name: str, data_dir: str, *, artifacts: ArtifactSource | None
) -> dict[str, Int[Tensor, "n_edges 2"]]:
    """Fetch one Planetoid dataset's HeaRT split as int64 edge tensors."""
    from safetensors.torch import load_file

    path = _artifact(planetoid_split_path(dataset_name), data_dir, artifacts)
    return {key: value.long() for key, value in load_file(path).items()}


def load_planetoid_features(
    dataset_name: str, data_dir: str, *, artifacts: ArtifactSource | None
) -> Float[Tensor, "n_nodes n_features"]:
    """Fetch one Planetoid dataset's node features as float32.

    Binary bag-of-words features are stored as ``uint8`` and widened here, so
    the caller sees one dtype whatever the pack found worth narrowing.
    """
    from safetensors.torch import load_file

    path = _artifact(planetoid_features_path(dataset_name), data_dir, artifacts)
    features = load_file(path)["entity_embedding"]
    logger.debug(
        f"{dataset_name}: node features {tuple(features.shape)} stored as {features.dtype}"
    )
    return features.to(torch.float32)
