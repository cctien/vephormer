"""One process or several, told apart once.

A run is one process, or one process per GPU under ``accelerate launch``
(`relaunch` is how ``--gpus N`` gets there). `Cluster` is what the driver
asks which it is and what follows: which rows are this process's, which draws
the main process makes for everyone, when the main process goes first, and how
the model is wrapped. Nothing here computes a feature or reads a config.

What makes several processes one run, each of which some method here carries:

- The batch is the step's, over every process. Each process takes its share
  of the step's ``train.batch_size`` rows (`Cluster.share`), the loss is
  weighted so the averaged gradient is the whole batch's, and every
  training-batch statistic is reduced over the processes, so the process
  count is how a run is executed rather than what it computes; the record
  carries it (``system_info``).
- Every process takes the same number of steps, one share of each of the
  epoch's batches: a process with a batch the others lack waits in its
  gradient reduction for a step they never take.
- A draw that every process must agree on -- an epoch's permutation and its
  batches' order -- is made on the main process and broadcast
  (`Cluster.from_main`, `Cluster.batches_from_main`). Lockstep global streams
  would agree until the first process consumed one draw the others did not,
  and disagree silently from then on.
- A branch taken on what the main process alone reads -- its record on disk,
  its clock -- is decided there and the decision broadcast
  (`Cluster.from_main_object`): another process reading for itself races the
  writer, and one that branches apart from the rest leaves them waiting in a
  collective it never reaches.
- A memoized pass runs on the main process first (`Cluster.main_first`), so
  one process writes the file and the rest read it; an unmemoized pass runs
  on every process at once, each on its own device.
- The record is the main process's alone: the run directory, the log file,
  the history, the tracker, the checkpoints and the publish. The other
  processes evaluate their shards of the eval sets, hand the logits over, and
  take the decision the main process broadcasts after each tick.
- The model is wrapped in ``DistributedDataParallel`` with buffer
  broadcasting off: the model's fixed buffers are identical on every process
  by construction, and DDP would otherwise broadcast them on every forward.
  Every process builds the seed's model from the same seed, and the wrap
  broadcasts the main process's parameters and buffers as it is built; a
  resumed seed's state is the main process's resume point on every process.
  A buffer that training moves -- a batch norm's running statistics -- moves
  by moments reduced over the processes and is taken from the main process
  before anything reads it (`Cluster.sync_buffers`). ``torch.compile`` goes
  outside the wrapper, which is the order dynamo's DDP optimizer expects.
- Each process runs on its own CPUs with a thread a core (`cpu_placement`), decided in the process
  as the cluster is detected and applied again once the communicator is up, since NCCL 2.29's
  initialization leaves the thread that calls it bound to its GPU's NUMA node, where the processes of
  two GPUs of one node then crowd.
- Collectives wait up to `_COLLECTIVE_TIMEOUT`, since the other processes
  wait at a barrier while the main one runs a memoized pass of hours.
"""

import os
import socket
import sys
import tempfile
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, Final, NoReturn, final

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from loguru import logger
from torch import Tensor, nn

from vephormer_workbench.run.cpu_placement import (
    DERIVED_VARIABLE,
    THREADS_VARIABLE,
    Placement,
    ProcessFacts,
    bind,
    oversubscribed,
    persons_threads,
    placement,
    read_host,
    set_placements,
    threads_of_launch,
)

_LAUNCH_MODULE: Final = "accelerate.commands.launch"
"""Run as ``python -m`` from this interpreter rather than as the ``accelerate``
console script, which a non-interactive shell on a remote machine need not
have on its path."""

_COLLECTIVE_TIMEOUT: Final = timedelta(hours=12)
"""How long a collective may wait. The bound is set by `Cluster.main_first`
around a memoized pass: on a miss it can run for hours, and the
other processes sit at the barrier for all of it."""


def world_size_from_env() -> int:
    """The process count the launcher declared, 1 outside a launch."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def unwrap_model(model: nn.Module) -> nn.Module:
    """The module under a ``torch.compile`` wrap and a DDP wrap, in either
    order; the model itself when neither is present."""
    inner = model
    while True:
        if hasattr(inner, "_orig_mod"):
            inner = inner._orig_mod
            continue
        if isinstance(inner, nn.parallel.DistributedDataParallel):
            inner = inner.module
            continue
        assert isinstance(inner, nn.Module)
        return inner


def _place_process(rank: int, processes: int) -> Placement | None:
    """Places this process (`cpu_placement.placement`): its threads kept to its CPUs, and torch's
    pool and the pools of libraries not yet loaded sized to its threads. ``None``, and said, where the
    host's facts or its CPUs cannot be had, which fails no run."""
    try:
        chosen = placement(
            read_host(processes), ProcessFacts(rank, processes, persons_threads(os.environ))
        )
        bind(chosen.cpus, "every")
    except Exception as error:  # noqa: BLE001
        logger.warning(f"process {rank} is not placed on its CPUs: {type(error).__name__}: {error}")
        return None
    torch.set_num_threads(chosen.threads)
    if chosen.asked is None:
        os.environ[THREADS_VARIABLE] = os.environ[DERIVED_VARIABLE] = str(chosen.threads)
    crowded = oversubscribed(chosen.asked or chosen.threads, len(os.sched_getaffinity(0)))
    if crowded is not None:
        logger.warning(f"process {rank}: {crowded}")
    return chosen


@final
class Cluster:
    """This process's place among the run's processes.

    Built by `Cluster.detect` under a launcher and `Cluster.single`
    everywhere else -- the test suite, a notebook, one GPU -- where every
    method is the identity it reads as.
    """

    def __init__(
        self, accelerator: Accelerator | None, placements: Sequence[Placement] = ()
    ) -> None:
        self._accelerator = accelerator
        self._placements = tuple(placements)

    @classmethod
    def single(cls) -> Cluster:
        return cls(None)

    @classmethod
    def detect(cls) -> Cluster:
        """One process unless the launcher's environment says otherwise, each placed on its CPUs
        (`cpu_placement`)."""
        own = _place_process(
            int(os.environ.get("LOCAL_RANK", "0")),
            int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))),
        )
        if world_size_from_env() <= 1:
            chosen = () if own is None else (own,)
            set_placements(chosen)
            return cls(None, chosen)
        accelerator = Accelerator(
            kwargs_handlers=[
                DistributedDataParallelKwargs(
                    broadcast_buffers=False, find_unused_parameters=False
                ),
                InitProcessGroupKwargs(timeout=_COLLECTIVE_TIMEOUT),
            ]
        )
        # The first collective, which builds the communicator and may move this thread.
        gathered: list[Placement | None] = [None] * accelerator.num_processes
        dist.all_gather_object(gathered, own)
        if own is not None:
            bind(own.cpus, "own")
        crowded = oversubscribed(torch.get_num_threads(), len(os.sched_getaffinity(0)))
        if crowded is not None:
            logger.warning(f"process {accelerator.process_index}: {crowded}")
        chosen = tuple(one for one in gathered if one is not None)
        set_placements(chosen)
        return cls(accelerator, chosen)

    @property
    def world_size(self) -> int:
        return 1 if self._accelerator is None else self._accelerator.num_processes

    @property
    def rank(self) -> int:
        return 0 if self._accelerator is None else self._accelerator.process_index

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device | None:
        """The device the launcher assigned this process, ``None`` for a single
        process, whose device is the config's.

        A CPU is named without the index the launcher gives it, since
        ``torch.load`` refuses ``cpu:0`` as a ``map_location``."""
        if self._accelerator is None:
            return None
        assigned = self._accelerator.device
        return torch.device("cpu") if assigned.type == "cpu" else assigned

    def place(self, configured: torch.device) -> torch.device:
        """The device this process runs on: the configured one for a single
        process, and the one the launcher assigned otherwise, pinned as the
        process's current device so a bare ``cuda`` elsewhere resolves to it.

        Raises:
            RuntimeError: the launcher assigned a device of another kind than
                the configured one -- a CPU config launched onto GPUs is a
                mistake rather than a placement.
        """
        assigned = self.device
        if assigned is None:
            return configured
        if assigned.type != configured.type:
            raise RuntimeError(
                f"device {configured} is configured but this process was launched onto {assigned}."
            )
        if assigned.type != "cpu" and assigned.index is not None:
            torch.accelerator.set_device_index(assigned.index)
        return assigned

    def describe(self) -> str:
        placed = "".join(
            f"; process {rank}: {chosen.text()}" for rank, chosen in enumerate(self._placements)
        )
        if self._accelerator is None:
            return f"one process{placed}"
        return (
            f"process {self.rank} of {self.world_size} on {self.device} "
            f"({self._accelerator.distributed_type.value}, {dist.get_backend()}){placed}"
        )

    # -- rows -----------------------------------------------------------------

    def shard_sizes(self, n: int) -> list[int]:
        """How ``n`` rows split into contiguous shards, one per process: the
        first ``n % world_size`` shards carry one row more."""
        base, extra = divmod(n, self.world_size)
        return [base + (1 if r < extra else 0) for r in range(self.world_size)]

    def shard(self, n: int) -> tuple[int, int]:
        """This process's ``[lo, hi)`` of ``n`` rows under `shard_sizes`."""
        sizes = self.shard_sizes(n)
        lo = sum(sizes[: self.rank])
        return lo, lo + sizes[self.rank]

    def gather_rows(self, local: Tensor, sizes: Sequence[int]) -> Tensor:
        """The rows every process holds, concatenated in process order, where
        process ``r`` holds ``sizes[r]`` of them.

        Each part is padded to the largest, gathered on the process's own
        device, and trimmed back by the sizes every process knows; the result
        is on ``local``'s device.
        """
        if local.size(0) != sizes[self.rank]:
            raise ValueError(
                f"process {self.rank} holds {local.size(0)} rows where its share is "
                f"{sizes[self.rank]}."
            )
        if self._accelerator is None:
            return local
        comm = self._accelerator.device
        padded = torch.zeros((max(sizes), *local.shape[1:]), dtype=local.dtype, device=comm)
        padded[: local.size(0)] = local
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
        parts = [part[:size] for part, size in zip(gathered, sizes, strict=True)]
        return torch.cat(parts).to(local.device)

    def gather_ragged(self, local: Tensor) -> Tensor:
        """The rows every process holds, concatenated in process order, where
        each holds however many it holds: `gather_rows`, after a gather of the
        counts."""
        if self._accelerator is None:
            return local
        counts = self.gather_rows(torch.tensor([local.size(0)]), [1] * self.world_size)
        return self.gather_rows(local, counts.tolist())

    def all_gather_rows(self, local: Tensor, n_total: int) -> Tensor:
        """The rows every process holds, concatenated in process order, where
        each holds its `shard` of ``n_total``."""
        return self.gather_rows(local, self.shard_sizes(n_total))

    def share(self, rows: Tensor) -> Tensor:
        """This process's contiguous `shard` of one step's ``rows``; on one
        process, ``rows`` itself.

        Raises:
            ValueError: the share is empty. A process with no row would still
                have to take the step's forward and backward for the collectives
                inside them.
        """
        lo, hi = self.shard(rows.numel())
        if hi == lo:
            raise ValueError(
                f"a step of {rows.numel()} row(s) leaves process {self.rank} of "
                f"{self.world_size} nothing to train on."
            )
        return rows[lo:hi]

    # -- agreement --------------------------------------------------------------

    def from_main(self, draw: Callable[[], Tensor]) -> Tensor:
        """``draw()`` as the main process made it, on every process.

        The draw is made once, on the main process, and its shape, dtype and
        values are broadcast; the other processes make no draw at all, so
        their random streams are not consumed by it. A draw on the host
        arrives on the host, and one on the main process's device arrives on
        each process's own.
        """
        if self._accelerator is None:
            return draw().contiguous()
        comm = self._accelerator.device
        # One object in the list on every process: the list's length is itself
        # a collective, and a longer one on the main process mismatches.
        if self.is_main:
            # Contiguous before it goes out: NCCL refuses a strided view -- a
            # transposed draw, say -- where gloo, which the CPU tests run on,
            # accepts one.
            value = draw().contiguous()
            spec: list[Any] = [(tuple(value.shape), value.dtype, value.device.type)]
            dist.broadcast_object_list(spec, src=0, device=comm)
            dist.broadcast(value.to(comm), src=0)
            return value
        spec = [None]
        dist.broadcast_object_list(spec, src=0, device=comm)
        shape, dtype, home = spec[0]
        received = torch.empty(shape, dtype=dtype, device=comm)
        dist.broadcast(received, src=0)
        return received if home == comm.type else received.to(home)

    def batches_from_main(self, draw: Callable[[], list[Tensor]]) -> list[Tensor]:
        """``draw()`` as the main process made it, on every process: a list of
        one-dimensional tensors, such as an epoch's batches of row indices.

        Sent as one concatenation and its lengths, so a list of any length
        costs two broadcasts; `from_main` says where each arrives.
        """
        if self._accelerator is None:
            return draw()
        batches = draw() if self.is_main else []
        lengths = self.from_main(lambda: torch.tensor([batch.numel() for batch in batches]))
        joined = self.from_main(lambda: torch.cat(batches))
        return batches if self.is_main else list(joined.split(lengths.tolist()))

    def from_main_object(self, value: Any) -> Any:
        """A picklable value as the main process holds it, on every process."""
        if self._accelerator is None:
            return value
        spec = [value if self.is_main else None]
        dist.broadcast_object_list(spec, src=0, device=self._accelerator.device)
        return spec[0]

    def from_main_call[T](self, read: Callable[[], T]) -> T:
        """``read()`` as the main process returned it, on every process.

        For a decision read off state the main process alone writes -- a
        record on disk -- that every process must branch on alike. A process
        reading it for itself races the writer, and one that reads before the
        write takes a branch the others do not and leaves them waiting in a
        collective it never reaches. What the main process raises is raised on
        every process, as a `RuntimeError` naming it on the others, so none is
        left waiting for a value that is not coming.
        """
        if self._accelerator is None:
            return read()
        if not self.is_main:
            failure, value = self.from_main_object(None)
            if failure is not None:
                raise RuntimeError(f"the main process raised {failure}")
            return value
        try:
            value = read()
        except Exception as error:
            self.from_main_object((f"{type(error).__name__}: {error}", None))
            raise
        self.from_main_object((None, value))
        return value

    def reduce_sum(self, values: Tensor) -> Tensor:
        """The elementwise sum over processes, on every process."""
        if self._accelerator is None:
            return values
        summed = values.detach().to(self._accelerator.device).clone()
        dist.all_reduce(summed)
        return summed.to(values.device)

    def barrier(self) -> None:
        """Torch's own barrier rather than the accelerator's, which names CUDA
        device ids and so fails on the gloo backend the CPU tests run on."""
        if self._accelerator is not None:
            dist.barrier()

    @contextmanager
    def main_first(self) -> Generator[None]:
        """The main process runs the block, then the rest run it.

        For a block that fills a memo: the main process misses and writes,
        the others hit. A block that is not memoized runs serially under this
        and should not be under it.
        """
        if not self.is_main:
            self.barrier()
        yield
        if self.is_main:
            self.barrier()

    # -- the model ----------------------------------------------------------------

    def wrap_model(self, model: nn.Module) -> nn.Module:
        """The model under DDP where there is more than one process. The model
        stays on the device it was built on."""
        if self._accelerator is None:
            return model
        wrapped = self._accelerator.prepare_model(model, device_placement=False)
        assert isinstance(wrapped, nn.Module)
        return wrapped

    @contextmanager
    def no_sync(self, model: nn.Module) -> Generator[None]:
        """Defer the gradient reduction across a backward -- a step's
        micro-batches but its last -- so the averaged gradient crosses the
        processes once. The identity on one process, and for a model whose
        wraps hold no DDP."""
        inner = model
        while hasattr(inner, "_orig_mod"):
            inner = inner._orig_mod
        if isinstance(inner, nn.parallel.DistributedDataParallel):
            with inner.no_sync():
                yield
            return
        yield

    def sync_parameters(self, model: nn.Module) -> None:
        """Every process takes the main process's parameters, after a
        re-initialization the wrapper did not see."""
        if self._accelerator is None:
            return
        for parameter in model.parameters():
            dist.broadcast(parameter.data, src=0)

    def sync_buffers(self, model: nn.Module) -> None:
        """Every process takes the main process's buffers.

        For a buffer training moves, a batch norm's running statistics: with
        buffer broadcasting off, each process's copy is moved by that process,
        from moments reduced over all of them, and whatever reads it -- an
        evaluation, a parameter average, a checkpoint -- must read the main
        process's, which is the one recorded, whatever rounding a process's own
        update took.
        """
        if self._accelerator is None:
            return
        for buffer in model.buffers():
            dist.broadcast(buffer.data, src=0)

    def release_models(self) -> None:
        """Forget the models `wrap_model` wrapped so far.

        The launcher's accelerator keeps a reference to every model it
        prepares, so a driver that wraps a fresh model per seed would
        otherwise keep every earlier seed's alive on the device.
        """
        if self._accelerator is not None:
            self._accelerator.free_memory()

    def close(self) -> None:
        if self._accelerator is not None and dist.is_initialized():
            dist.destroy_process_group()


_LOCAL_HOST: Final = "127.0.0.1"


@contextmanager
def local_rendezvous() -> Generator[int]:
    """A port for processes on this host to meet at, held for the block by a store this process binds at
    port 0, so no other process can take it between its choice and the processes' joining.
    A port probed free and released is free only at the probe and only on the probe's address, whereas
    a process group's listeners hold ports on the address the host's name resolves to, so concurrent
    launches on one host collide with ``EADDRINUSE``.
    The processes join as the store's clients (`local_environment`)."""
    store = dist.TCPStore(_LOCAL_HOST, 0, is_master=True, wait_for_workers=False)
    yield store.port


def local_environment(rank: int, world: int, port: int) -> dict[str, str]:
    """The variables an ``env://`` process group reads to join `local_rendezvous`'s store at ``port``,
    every rank its client, since torch hosts no store of its own where ``TORCHELASTIC_USE_AGENT_STORE``
    names ``MASTER_ADDR:MASTER_PORT``."""
    return {
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(world),
        "MASTER_ADDR": _LOCAL_HOST,
        "MASTER_PORT": str(port),
        "TORCHELASTIC_USE_AGENT_STORE": str(True),
    }


def spawn_local(worker: Callable[..., None], *args: Any, processes: int = 2) -> None:
    """Run ``worker(rank, processes, port, *args)`` in each of ``processes`` spawned processes, ``port``
    `local_rendezvous`'s, which `local_environment` points a process group at."""
    with local_rendezvous() as port:
        mp.spawn(worker, args=(processes, port, *args), nprocs=processes, join=True)


def _free_port() -> int:
    """A port free on every address, as the launch's store binds it: a port free on
    ``127.0.0.1`` alone may be held on another, as a process group's listeners hold
    theirs on the address the host's name resolves to, and the store's bind then fails
    with ``EADDRINUSE``. It is free at the probe only, the launcher binding it a moment
    later, since no store outlives `relaunch`'s ``exec``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", 0))
        return int(probe.getsockname()[1])


def relaunch(processes: int, module: str, args: Sequence[str]) -> NoReturn:
    """Replace this process with ``accelerate launch`` running ``module`` as
    ``processes`` processes, one GPU each, with ``args`` as each one's
    command line.

    Called by an entry point that was asked for several GPUs and finds itself
    outside a launch; the processes it starts see ``WORLD_SIZE`` and do not
    call this again. The rendezvous port is picked free here rather than left
    at the launcher's fixed default, which two queues on one machine would
    otherwise contend for.
    """
    available = torch.accelerator.device_count()
    if processes > available:
        raise RuntimeError(
            f"--gpus {processes} on a host with {available} visible accelerator(s); "
            "CUDA_VISIBLE_DEVICES or ZE_AFFINITY_MASK may be narrowing them."
        )
    argv = [
        sys.executable,
        "-m",
        _LAUNCH_MODULE,
        "--num_processes",
        str(processes),
        "--num_machines",
        "1",
        "--multi_gpu",
        "--main_process_port",
        str(_free_port()),
        "--mixed_precision",
        "no",
        "--dynamo_backend",
        "no",
        "--module",
        module,
        *args,
    ]
    # The processes' thread pools are sized as their libraries are imported, before a process places
    # itself, and the launcher would set one thread where nothing is said.
    if persons_threads(os.environ) is None:
        threads = str(threads_of_launch(read_host(processes), processes))
        os.environ[THREADS_VARIABLE] = os.environ[DERIVED_VARIABLE] = threads
    # NVLink SHARP binds multicast memory through the host's fabric manager, which
    # some NVSwitch hosts cannot do, and NCCL then fails its first
    # collective with CUDA error 401. A step's gradients are tens of megabytes,
    # an all-reduce NVLS would not measurably speed, so it is off unless asked for.
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    # Inductor's default cache, /tmp/torchinductor_<user>, is shared by every
    # launch on the machine, and a launch after a killed one dies reading the
    # entries it left half written. A cache per launch, under the port that is
    # already unique to it, costs one compile and leaves nothing to clean by hand.
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR",
        os.path.join(
            tempfile.gettempdir(),
            f"torchinductor_launch_{argv[argv.index('--main_process_port') + 1]}",
        ),
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, argv)
