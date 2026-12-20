"""What a run records of the machine it ran on. Torch-free at import."""

import os
import platform
import socket
import subprocess
from functools import cache
from typing import Any

from vephormer_workbench.run.cpu_placement import recorded_placements


def accelerator_info() -> dict[str, Any] | None:
    """What the run's device is, for the record: its kind, index, the host's
    count of them, and the memory one holds. ``None`` on a host with no
    accelerator, and on any failure to interrogate one, since a record must
    not fail over its own provenance block.

    ``kind`` is what tells two machines' records apart -- an arm on ``xpu``
    and the same arm on ``cuda`` are different runs, and a record naming only
    a card model leaves a reader to infer the vendor from it.
    """
    import torch

    try:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None or not torch.accelerator.is_available():
            return None
        index = torch.accelerator.current_device_index()
        free, total = torch.accelerator.get_memory_info(index)
        module = getattr(torch, accelerator.type)
        return {
            "kind": accelerator.type,
            "name": module.get_device_name(index),
            "index": index,
            "count": torch.accelerator.device_count(),
            "total_memory_gib": round(total / 1024**3, 1),
            "free_memory_gib": round(free / 1024**3, 1),
        }
    except Exception:  # noqa: BLE001
        return None


def _cuda_capability(index: int) -> str | None:
    """``sm_XY`` for a CUDA device, ``None`` where it cannot be read -- a
    record must not fail over its own provenance block."""
    import torch

    try:
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:  # noqa: BLE001
        return None
    return f"sm_{major}{minor}"


def _driver_version() -> str | None:
    """The host's NVIDIA driver version as ``nvidia-smi`` reports it, ``None``
    where the tool is absent or answers nothing. The driver is what decides
    whether the wheels' CUDA runs on a card at all -- on a GeForce host it
    must already be at the wheels' CUDA minor -- and is not among what torch
    reports about itself."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    first = out.stdout.strip().splitlines()[:1]
    return first[0].strip() if out.returncode == 0 and first and first[0].strip() else None


@cache
def read_system_info() -> dict[str, Any]:
    """Capture host + accelerator provenance for a run.

    Logged at setup and embedded in both ``provenance.json`` and
    ``results.json`` so runs stay comparable across machines: which box,
    which GPU and compute capability (e.g. ``sm_89`` Ada vs ``sm_120``
    Blackwell), the torch/CUDA stack and the host's driver. Dependency-free (no nvidia-ml)
    and best-effort — any field that can't be read is left out or set to
    ``None`` rather than failing the run.

    Cached for the same reason `run.run_records.resolve_commit` is: the machine a
    run executed on was fixed when it started, and ``results.json`` is
    rewritten after every completed seed, so re-reading would let the two
    records of one run disagree.
    """
    import torch

    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": _driver_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        # The process count of the launch, read as `cluster`
        # reads it, so a record says whether the batch it names was per
        # process or the whole step.
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        # Each process's CPUs and threads, in rank order, null where nothing placed them.
        "cpu_placement": recorded_placements(),
    }
    # Whatever accelerator this is, read through torch's vendor-agnostic
    # surface, so a record written on an Intel machine says what it ran on
    # rather than leaving every field null. `kind` is the field that makes
    # two machines' records comparable: the same arm on ``xpu`` and on
    # ``cuda`` is two runs, and a card name alone leaves a reader to infer
    # which from the model. The process's own device is reported, not device
    # 0, since the driver pinned it.
    info["gpu"] = accelerator_info()
    # A compute capability is CUDA's own and has no counterpart elsewhere, so
    # it rides beside the shared block rather than in it.
    if info["gpu"] is not None and info["gpu"]["kind"] == "cuda":
        capability = _cuda_capability(info["gpu"]["index"])
        if capability is not None:
            info["gpu"]["capability"] = capability
    return info
