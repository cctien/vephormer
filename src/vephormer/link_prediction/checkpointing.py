"""Atomic writes and asynchronous checkpointing.

Split out of ``train_helpers``: this is the one cluster there with a hard
correctness property of its own — every write lands atomically, and the
background saver must be shut down deterministically or it orphans pending
saves and leaks its executor thread.

Layering note: the atomic writers live here rather than in the results module
because the guarantees they make -- atomicity, and an encoding a strict parser
accepts -- are the same ones `save_checkpoint` makes, and stating each
once keeps the two writers from drifting. The results writer imports them from
here; nothing here imports from results.
"""

import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, final

import torch
from loguru import logger
from vephormer_workbench.run.run_records import atomic_write_json
from torch import nn

from vephormer.link_prediction.config import CheckpointConfig


def _unwrap_compiled(module: nn.Module) -> nn.Module:
    """Strip ``torch.compile``'s ``_orig_mod`` wrapper for clean state-dict keys."""
    if hasattr(module, "_orig_mod"):
        # ``_orig_mod`` is the wrapped nn.Module attached by torch.compile.
        # The torch typestub widens the attribute to ``Tensor | Module``,
        # so narrow back here.
        inner = module._orig_mod
        assert isinstance(inner, nn.Module)
        return inner
    return module


def _clone_state_to_cpu(sd: dict) -> dict:
    """Detach and copy every tensor in a state-dict to CPU, non-tensors as-is.

    Required for async-safe checkpointing: the returned dict shares no
    storage with the live module, so concurrent training mutations on GPU
    can't corrupt the snapshot the background thread is about to serialize.
    """
    return {
        k: (v.detach().to("cpu", copy=True) if isinstance(v, torch.Tensor) else v)
        for k, v in sd.items()
    }


def snapshot_states_cpu(modules: dict[str, nn.Module | None]) -> dict[str, dict]:
    """Capture state_dicts and CPU-clone every tensor.

    Pays the GPU→CPU copy synchronously on the calling thread (the same
    cost ``torch.save`` would pay when serializing GPU tensors). Returning
    here lets the background save thread serialize from CPU memory only,
    so the GPU is freed immediately and training can resume during the
    write.
    """
    return {
        name: _clone_state_to_cpu(_unwrap_compiled(m).state_dict())
        for name, m in modules.items()
        if m is not None
    }


def _snapshot_optimizer_state_cpu(optimizer: torch.optim.Optimizer) -> dict:
    """CPU-clone the optimizer state dict for async-safe serialization.

    ``param_groups`` holds the hyper-parameters, no tensors, so only the
    per-parameter ``state`` entries need cloning -- each one a state-dict in
    the same sense `_clone_state_to_cpu` means.
    """
    state = optimizer.state_dict()
    return {
        "state": {pid: _clone_state_to_cpu(ps) for pid, ps in state.get("state", {}).items()},
        "param_groups": state.get("param_groups", []),
    }


def save_checkpoint(
    states: dict[str, dict],
    output_dir: Path,
    name: str,
    metadata: dict[str, Any] | None = None,
    optimizer_state: dict | None = None,
) -> Path:
    """Atomically write a pre-captured checkpoint to ``<output_dir>/<name>.pt``.

    Does no module introspection, so it's safe to invoke from a background
    thread. The caller is responsible for snapshotting state to CPU
    (typically via `snapshot_states_cpu`).

    Atomicity: writes to ``<name>.pt.tmp`` then ``Path.rename``. POSIX
    guarantees same-filesystem rename atomicity, so a Ctrl-C / OOM
    mid-save leaves either the prior file or the new file — never
    half-written.

    JSON sidecar: when ``metadata`` is provided, also writes
    ``<output_dir>/<name>.json`` with the metadata dict. Lets you
    ``grep``/``jq`` across runs to find e.g. the best epoch + valid score
    without ``torch.load``-ing the .pt. Sidecar uses the same atomic
    .tmp-then-rename pattern.

    Payload format (``<name>.pt``)::

        {"states": {<module_name>: state_dict, ...},
         "metadata": {"epoch": int, "seed": int, ...} | None,
         "optimizer": optimizer.state_dict() | None}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"states": states}
    if metadata is not None:
        payload["metadata"] = metadata
    if optimizer_state is not None:
        payload["optimizer"] = optimizer_state
    path = output_dir / f"{name}.pt"
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.rename(path)
    if metadata is not None:
        atomic_write_json(output_dir / f"{name}.json", metadata)
    return path


CHECKPOINT_DIR: Final = "checkpoints"
"""A run directory's checkpoints, below the run directory: the selected
``best_<setting>.pt`` files, the recent ``epoch_*.pt`` files and the resume
point. The machine scripts' `project_checkpoints` names it for their archive, which copies nothing it does not match."""


RESUME_FILE: str = "resume.pt"
"""The seed's resume point under its checkpoint directory, the latest tick's
only; `save_resume_state` writes it and `load_resume_state` reads it."""


def save_resume_state(ckpt_dir: Path, payload: dict[str, Any]) -> Path:
    """Atomically write ``<ckpt_dir>/resume.pt``: the previous resume point
    stands until the new one is complete, so a kill mid-write costs one tick
    and never the seed."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / RESUME_FILE
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.rename(path)
    return path


def load_resume_state(ckpt_dir: Path) -> dict[str, Any] | None:
    """The seed's resume point, or ``None`` where none was written."""
    path = ckpt_dir / RESUME_FILE
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} holds a {type(payload).__name__}, not a resume payload.")
    return payload


def trim_recent_checkpoints(ckpt_dir: Path, keep: int, prefix: str = "epoch_") -> None:
    """Keep only the ``keep`` most-recent ``<prefix>*.pt`` files; delete the
    rest, along with their paired ``<prefix>*.json`` sidecars.

    "Most recent" is decided on the epoch number parsed out of the stem, not
    on the filename's sort order. Those agree only while every epoch has the
    same digit count: `CheckpointSaver.maybe_save_recent` pads to four,
    so at ``train.epochs >= 10000`` ``epoch_10000`` sorts *before*
    ``epoch_9999`` and a lexicographic trim deletes the newest checkpoints
    instead of the oldest. A file whose stem carries no number sorts first
    and so is trimmed before any numbered one.

    No-op when ``keep <= 0``."""
    if keep <= 0 or not ckpt_dir.exists():
        return

    def _epoch(path: Path) -> int:
        m = re.search(r"\d+", path.stem)
        return int(m.group()) if m else -1

    files = sorted(ckpt_dir.glob(f"{prefix}*.pt"), key=_epoch)
    for old in files[:-keep]:
        old.unlink(missing_ok=True)
        old.with_suffix(".json").unlink(missing_ok=True)


@final
@dataclass(frozen=True, slots=True)
class Snapshot:
    """One eval tick's CPU-resident state, captured once and saved many times.

    Model states and optimizer state travel together because they are
    captured together: a tick writes one ``epoch_*.pt`` plus one
    ``best_<setting>.pt`` per setting that improved, and the resume point,
    and every one of those files is cut from the same pair. Splitting them
    let the optimizer clone -- two Adam moments per parameter -- be retaken
    per save, on the training thread and outside the
    `CheckpointSaver.snapshot_time_sec` accounting.

    ``optimizer_state`` is captured where either the epoch files carry it
    (``save_optimizer``) or the resume point does (``resumable``), and
    `CheckpointSaver.maybe_save_recent` and `maybe_save_best` write it into
    their files only under the first.
    """

    states: dict[str, dict]
    optimizer_state: dict | None


@final
class CheckpointSaver:
    """Per-run checkpoint manager with optional background-thread saves.

    Lifecycle::

        saver = CheckpointSaver(cfg, ckpt_dir, optimizer=opt)
        try:
            for epoch in range(...):
                ...
                if eval_step:
                    snap = saver.snapshot(modules)  # None when disabled
                    saver.maybe_save_recent(snap, epoch, metadata=...)
                    for s in active_settings:
                        if new_best[s]:
                            saver.maybe_save_best(snap, s, metadata=...)
        finally:
            saver.shutdown()

    With ``async_save=True`` (default), saves run on a single background
    thread (FIFO order); the trainer pays only the CPU-snapshot cost
    synchronously. ``shutdown()`` joins the thread and re-raises any
    exception from a save (so disk-full / permission errors surface). The
    try/finally is important — without it, a training crash would orphan
    pending saves and leak the executor thread.
    """

    def __init__(
        self,
        cfg: CheckpointConfig,
        ckpt_dir: Path,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.cfg = cfg
        self.ckpt_dir = ckpt_dir
        self.optimizer = optimizer
        self._executor: ThreadPoolExecutor | None = None
        if cfg.enabled and cfg.async_save:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt")
        self._pending: list[Future] = []
        # Cost accounting (seconds). ``snapshot_time_sec`` is wall time
        # spent in the synchronous GPU→CPU copy on the training thread —
        # the unavoidable on-loop cost, model and optimizer state alike.
        # ``async_time_sec`` is total wall time spent in serialization +
        # write on the background thread; safe to read after
        # `shutdown` (every future has completed).
        self.snapshot_time_sec: float = 0.0
        self.async_time_sec: float = 0.0

    def snapshot(self, modules: dict[str, nn.Module | None]) -> Snapshot | None:
        """CPU-snapshot this tick's saveable state, or None when disabled.

        Returning None lets the maybe_save_* calls become cheap no-ops
        without the trainer having to gate them itself. One capture serves
        every file the tick writes — see `Snapshot`."""
        if not self.cfg.enabled:
            return None
        t0 = time.perf_counter()
        snap = Snapshot(
            states=snapshot_states_cpu(modules),
            optimizer_state=(
                _snapshot_optimizer_state_cpu(self.optimizer)
                if self.optimizer is not None and (self.cfg.save_optimizer or self.cfg.resumable)
                else None
            ),
        )
        self.snapshot_time_sec += time.perf_counter() - t0
        return snap

    def maybe_save_recent(
        self,
        snap: Snapshot | None,
        epoch: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if snap is None or self.cfg.keep_recent <= 0:
            return
        self._submit(
            save_checkpoint,
            snap.states,
            self.ckpt_dir,
            f"epoch_{epoch:04d}",
            metadata=metadata,
            optimizer_state=snap.optimizer_state if self.cfg.save_optimizer else None,
        )
        self._submit(trim_recent_checkpoints, self.ckpt_dir, self.cfg.keep_recent)

    def maybe_save_best(
        self,
        snap: Snapshot | None,
        setting: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if snap is None or not self.cfg.save_best:
            return
        self._submit(
            save_checkpoint,
            snap.states,
            self.ckpt_dir,
            f"best_{setting}",
            metadata=metadata,
            optimizer_state=snap.optimizer_state if self.cfg.save_optimizer else None,
        )

    def save_resume(self, payload: dict[str, Any]) -> None:
        """Queue the tick's resume point, after the files of the same tick.

        The payload is the caller's, built from the tick's `Snapshot` and the
        driver's own state; this only orders and times the write."""
        if not self.cfg.enabled or not self.cfg.resumable:
            return
        self._submit(save_resume_state, self.ckpt_dir, payload)

    def shutdown(self) -> None:
        """Join the background thread and re-raise the first save error.

        Idempotent — safe to call from a ``finally`` even if construction
        was no-op (cfg.enabled=False)."""
        first_err: BaseException | None = None
        for fut in self._pending:
            try:
                fut.result()
            except BaseException as e:  # noqa: BLE001
                if first_err is None:
                    first_err = e
                logger.error(f"Checkpoint save failed: {type(e).__name__}: {e}")
        self._pending.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if first_err is not None:
            raise first_err

    def _submit(self, fn, *args, **kwargs) -> None:
        if self._executor is None:
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            self.async_time_sec += time.perf_counter() - t0
            return

        def _timed_run() -> None:
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            # Single-worker executor, so writes to async_time_sec are
            # serialized on the worker thread. The main thread reads only
            # after shutdown() has joined all futures, so no extra lock.
            self.async_time_sec += time.perf_counter() - t0

        self._pending.append(self._executor.submit(_timed_run))
