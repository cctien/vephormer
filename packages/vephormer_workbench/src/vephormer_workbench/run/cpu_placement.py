"""Which CPUs each process of a run runs on, and how many threads it starts, decided once.

`placement` is the decision, a pure function of what the host is (`HostFacts`) and which of the run's
processes asks (`ProcessFacts`); the rest of the module reads the facts and carries the decision out.
The process decides for itself rather than its launcher, since a launcher knows neither the affinity
the process ends up with nor, where it starts several, how they split what it exports: a thread count
exported for a run is taken whole by each of its processes, and a library may narrow a process to one
NUMA node after it started, which leaves the threads of two processes on the CPUs of one.

The rule:

- A host's accelerators divide its usable physical cores evenly, each taking the free cores of its own
  NUMA node first and then those nearest to it. Every run on the host divides it alike and an
  accelerator runs one run, so two runs' processes never share a core and no run needs to be told of
  another.
- A process takes the cores of its accelerator's share, every hardware thread of them as its affinity
  and one thread a core, since two threads of a dense kernel on one core wait on one set of vector units.
- Usable is what the process's affinity, and so its cpuset, holds when it asks, and no more threads than
  its part of a CPU quota pays for.
- Where no accelerator is seen, the run's processes divide the host between them, and where the launcher
  knows a division the process cannot see, it declares it (`HOST_SLOTS_VARIABLE`).
- ``OMP_NUM_THREADS`` set by a person is taken as it is, up to the CPUs the process may run on, past
  which more threads only wait on one another; one a launcher derived says so (`DERIVED_VARIABLE`) and
  decides nothing here, being for code that does not place itself.

Nothing here fails a run: what cannot be read is left out of the division, and said.
"""

import contextlib
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal, final

THREADS_VARIABLE: Final = "OMP_NUM_THREADS"

DERIVED_VARIABLE: Final = "VEPHORMER_WORKBENCH_THREADS_DERIVED"
"""Set to `THREADS_VARIABLE`'s value by whatever derived it, so it reads as no person's choice."""

HOST_SLOTS_VARIABLE: Final = "VEPHORMER_WORKBENCH_HOST_SLOTS"
"""``<slot>[,<slot>...]/<slots>``: the slots of the host's division this run's processes hold, in rank
order, for a launcher that divides a host by what the process cannot see; ``0/1`` gives the run
everything it may use."""


@final
@dataclass(frozen=True, slots=True)
class Cpu:
    """A logical CPU, the physical core it is a hardware thread of, and its NUMA node."""

    index: int
    core: int
    node: int


type SlotSource = Literal["devices", "declared", "processes"]
"""What a host is divided by: its accelerators, a launcher's declaration, or, knowing neither, the
run's own processes."""


@final
@dataclass(frozen=True, slots=True)
class HostSlots:
    """A host's division: each slot's NUMA node, ``None`` where unknown, and the slots the run holds,
    in its processes' order."""

    nodes: tuple[int | None, ...]
    held: tuple[int, ...]
    source: SlotSource


@final
@dataclass(frozen=True, slots=True)
class HostFacts:
    cpus: tuple[Cpu, ...]
    distances: Mapping[tuple[int, int], int]
    """Between NUMA nodes, as the firmware states them; a pair left out is equally far as any."""
    usable: frozenset[int]
    quota: float | None
    """The CPUs' worth of time a control group pays for, ``None`` where it sets no limit."""
    slots: HostSlots


@final
@dataclass(frozen=True, slots=True)
class ProcessFacts:
    rank: int
    """Among the run's processes on this host."""
    processes: int
    threads: int | None
    """A person's thread count, ``None`` where nothing but a launcher set one."""


@final
@dataclass(frozen=True, slots=True)
class Placement:
    cpus: tuple[int, ...]
    cores: int
    nodes: tuple[int, ...]
    threads: int
    source: SlotSource
    slots: int
    """How many ways the host was divided."""
    usable: int
    """The CPUs the process might have run on."""
    asked: int | None
    """A person's thread count, where one was set."""

    def text(self) -> str:
        chosen = "" if self.asked is None else ", OMP_NUM_THREADS's own"
        if self.asked is not None and self.asked > self.threads:
            chosen = f" where OMP_NUM_THREADS asks for {self.asked}, past the CPUs it may run on"
        return (
            f"{self.threads} thread(s){chosen} on CPUs {cpu_list(self.cpus)} "
            f"({self.cores} core(s) of NUMA node(s) {','.join(map(str, self.nodes))}; "
            f"one of {self.slots} share(s) of the host by its {self.source}, {self.usable} CPUs usable)"
        )

    def record(self) -> dict[str, Any]:
        """What a run's record keeps."""
        return asdict(self) | {"cpus": cpu_list(self.cpus), "nodes": list(self.nodes)}


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


def core_shares(
    cores: Sequence[tuple[int, int]],
    slot_nodes: Sequence[int | None],
    distances: Mapping[tuple[int, int], int],
) -> list[tuple[int, ...]]:
    """The cores of each slot, of ``cores`` given as ``(core, node)``: an even share each, the slot's
    own node's free cores first, then the nearest nodes', slots in order and cores in order, and the
    cores an even division leaves over to the slots still nearest them. More slots than cores take one
    core each, shared in turn."""
    if len(slot_nodes) > len(cores):
        return [(cores[slot % len(cores)][0],) for slot in range(len(slot_nodes))]
    share = len(cores) // len(slot_nodes)
    free = sorted(cores)
    taken: list[list[int]] = [[] for _ in slot_nodes]

    def take(slot: int, node: int | None, count: int) -> None:
        nearest = sorted(
            (0 if node in (None, at) else distances.get((node, at), _FAR), core, at)
            for core, at in free
        )[:count]
        for _, core, at in nearest:
            taken[slot].append(core)
            free.remove((core, at))

    for slot, node in enumerate(slot_nodes):
        local = sum(at == node for _, at in free)
        take(slot, node, min(local, share) if node is not None else 0)
    for slot, node in enumerate(slot_nodes):
        take(slot, node, share - len(taken[slot]))
    for slot in range(len(free)):
        take(slot, slot_nodes[slot], 1)
    return [tuple(sorted(own)) for own in taken]


_FAR: Final = 1 << 16


def _split(items: Sequence[int], rank: int, parts: int) -> tuple[int, ...]:
    """The ``rank``-th of ``parts`` contiguous parts, one item shared in turn where there are fewer."""
    if len(items) < parts:
        return (items[rank % len(items)],)
    base, extra = divmod(len(items), parts)
    start = rank * base + min(rank, extra)
    return tuple(items[start : start + base + (1 if rank < extra else 0)])


def placement(host: HostFacts, process: ProcessFacts) -> Placement:
    """Where one process runs and how many threads it starts (the module docstring)."""
    usable = [cpu for cpu in host.cpus if cpu.index in host.usable]
    if not usable:
        usable = [Cpu(index, index, 0) for index in sorted(host.usable)]
    node_of_core = {cpu.core: cpu.node for cpu in usable}
    shares = core_shares(sorted(node_of_core.items()), host.slots.nodes, host.distances)
    slots = len(host.slots.nodes)
    held = host.slots.held
    if len(held) == process.processes:
        cores = shares[held[process.rank]]
        parts = float(slots)
    else:
        # Several processes a slot, or fewer than the slots the run holds: they divide its slots.
        whole = sorted({core for slot in held for core in shares[slot]})
        cores = _split(whole, process.rank, process.processes)
        parts = slots * process.processes / len(held)
    cpus = tuple(sorted(cpu.index for cpu in usable if cpu.core in set(cores)))
    paid = len(cores) if host.quota is None else max(1, int(host.quota / parts))
    threads = min(len(cores), paid) if process.threads is None else min(process.threads, len(cpus))
    return Placement(
        cpus=cpus,
        cores=len(cores),
        nodes=tuple(sorted({node_of_core[core] for core in cores})),
        threads=threads,
        source=host.slots.source,
        slots=slots,
        usable=len(usable),
        asked=process.threads,
    )


def threads_of_launch(host: HostFacts, processes: int) -> int:
    """The least thread count any of a launch's ``processes`` is placed with, for the environment they
    start under, whose libraries size their pools by it as they are imported."""
    return min(
        placement(host, ProcessFacts(rank, processes, None)).threads for rank in range(processes)
    )


def persons_threads(environment: Mapping[str, str]) -> int | None:
    """The thread count a person set: `THREADS_VARIABLE` where nothing derived it."""
    value = environment.get(THREADS_VARIABLE, "")
    if value == environment.get(DERIVED_VARIABLE, "") or not value.isdecimal() or int(value) < 1:
        return None
    return int(value)


# ---------------------------------------------------------------------------
# The facts
# ---------------------------------------------------------------------------


def parse_cpu_list(text: str) -> tuple[int, ...]:
    """``0-3,8`` as its indices, as the kernel writes a CPU list."""
    found: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        found.extend(range(int(first), int(last or first) + 1))
    return tuple(found)


def cpu_list(cpus: Sequence[int]) -> str:
    """Indices as the kernel writes a CPU list."""
    parts: list[str] = []
    ordered = sorted(set(cpus))
    start = 0
    for at in range(1, len(ordered) + 1):
        if at < len(ordered) and ordered[at] == ordered[at - 1] + 1:
            continue
        first, last = ordered[start], ordered[at - 1]
        parts.append(str(first) if first == last else f"{first}-{last}")
        start = at
    return ",".join(parts)


def declared_slots(value: str) -> HostSlots | None:
    """`HOST_SLOTS_VARIABLE`'s value, ``None`` where it declares nothing that reads as a division."""
    held, _, total = value.partition("/")
    parts = held.split(",")
    if not total.isdecimal() or not all(part.isdecimal() for part in parts):
        return None
    slots = tuple(int(part) for part in parts)
    if int(total) < 1 or max(slots) >= int(total):
        return None
    return HostSlots((None,) * int(total), slots, "declared")


@final
@dataclass(frozen=True, slots=True)
class HostDevice:
    """An NVIDIA GPU the host shows, as ``nvidia-smi`` lists it, with its NUMA node."""

    index: int
    uuid: str
    name: str
    node: int | None


def visible_devices(
    devices: Sequence[HostDevice], environment: Mapping[str, str]
) -> tuple[int, ...] | None:
    """The positions in ``devices`` of those a process under ``environment`` sees, in its own order;
    ``None`` where that cannot be told: a partition of a GPU, or an index into GPUs of several kinds
    under CUDA's fastest-first order."""
    listed = environment.get("CUDA_VISIBLE_DEVICES")
    if listed is None:
        return tuple(range(len(devices)))
    by_index = {device.index: at for at, device in enumerate(devices)}
    ordered = (
        environment.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
        or len({device.name for device in devices}) == 1
    )
    found: list[int] = []
    for part in (one.strip() for one in listed.split(",") if one.strip()):
        if part.isdecimal() and ordered and int(part) in by_index:
            found.append(by_index[int(part)])
            continue
        named = [at for at, device in enumerate(devices) if device.uuid.startswith(part)]
        if part.startswith("GPU-") and len(named) == 1:
            found.append(named[0])
            continue
        return None
    return tuple(found) or None


def device_slots(devices: Sequence[HostDevice], environment: Mapping[str, str]) -> HostSlots | None:
    held = visible_devices(devices, environment) if devices else None
    if held is None:
        return None
    return HostSlots(tuple(device.node for device in devices), held, "devices")


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def read_cpus(root: Path) -> tuple[Cpu, ...]:
    """The host's CPUs under ``root``, ``/sys``: a core is numbered by its first hardware thread, since
    the kernel numbers cores a socket."""
    nodes = {
        index: int(node.name.removeprefix("node"))
        for node in root.glob("devices/system/node/node[0-9]*")
        for index in parse_cpu_list(_read(node / "cpulist") or "")
    }
    online = parse_cpu_list(_read(root / "devices/system/cpu/online") or "")
    cpus = []
    for index in online:
        siblings = parse_cpu_list(
            _read(root / f"devices/system/cpu/cpu{index}/topology/thread_siblings_list")
            or str(index)
        )
        cpus.append(Cpu(index, min(siblings, default=index), nodes.get(index, 0)))
    return tuple(cpus)


def read_distances(root: Path) -> dict[tuple[int, int], int]:
    nodes = sorted(
        int(path.name.removeprefix("node")) for path in root.glob("devices/system/node/node[0-9]*")
    )
    return {
        (node, other): int(distance)
        for node in nodes
        for other, distance in zip(
            nodes,
            (_read(root / f"devices/system/node/node{node}/distance") or "").split(),
            strict=False,
        )
    }


def read_devices(root: Path) -> list[HostDevice]:
    """The NVIDIA GPUs the host shows, none where it has no ``nvidia-smi`` or it does not answer."""
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return []
    devices = []
    for line in listed.stdout.splitlines() if listed.returncode == 0 else []:
        fields = [field.strip() for field in line.split(",", 3)]
        if len(fields) != 4 or not fields[0].isdecimal():
            return []
        # The PCI domain has eight digits there and four in sysfs.
        node = (
            _read(root / "bus/pci/devices" / fields[2][-12:].lower() / "numa_node") or ""
        ).strip()
        devices.append(
            HostDevice(
                int(fields[0]), fields[1], fields[3], int(node) if node.isdecimal() else None
            )
        )
    return devices


def read_quota(root: Path, own: str) -> float | None:
    """The tightest CPU quota of the process's control group and those above it, in CPUs; ``own`` is
    ``/proc/self/cgroup``."""
    quotas: list[float] = []
    for line in own.splitlines():
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        unified = hierarchy == "0" and not controllers
        if not unified and "cpu" not in controllers.split(","):
            continue
        base = root / "fs/cgroup" if unified else root / "fs/cgroup/cpu"
        group = Path(path.strip().lstrip("/"))
        for part in (group, *group.parents):
            at = base / part
            if unified:
                fields = (_read(at / "cpu.max") or "").split()
            else:
                fields = [
                    (_read(at / "cpu.cfs_quota_us") or "").strip(),
                    (_read(at / "cpu.cfs_period_us") or "").strip(),
                ]
            if len(fields) == 2 and fields[0].isdecimal() and fields[1].isdecimal():
                quotas.append(int(fields[0]) / int(fields[1]))
    return min(quotas, default=None)


def read_host(processes: int, environment: Mapping[str, str] | None = None) -> HostFacts:
    """The host as this process finds it; its division is the launcher's declaration where there is
    one, else its accelerators, else the run's ``processes``."""
    environment = os.environ if environment is None else environment
    root = Path("/sys")
    slots = declared_slots(environment.get(HOST_SLOTS_VARIABLE, ""))
    if slots is None:
        slots = device_slots(read_devices(root), environment)
    if slots is None:
        slots = HostSlots((None,) * processes, tuple(range(processes)), "processes")
    return HostFacts(
        cpus=read_cpus(root),
        distances=read_distances(root),
        usable=frozenset(os.sched_getaffinity(0)),
        quota=read_quota(root, _read(Path("/proc/self/cgroup")) or ""),
        slots=slots,
    )


# ---------------------------------------------------------------------------
# Carrying it out
# ---------------------------------------------------------------------------


def bind(cpus: Sequence[int], threads: Literal["every", "own"]) -> None:
    """Keeps this process to ``cpus``: every thread it has, or the calling one alone, whose affinity
    each thread it starts after inherits. A thread that ended since, or a CPU no longer its, is left."""
    tasks = [0] if threads == "own" else [int(task) for task in os.listdir("/proc/self/task")]
    for task in tasks:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(task, cpus)


def oversubscribed(threads: int, cpus: int) -> str | None:
    """What to say of a process starting more threads than the CPUs it may run on, ``None`` of one
    that does not."""
    if threads <= cpus:
        return None
    return (
        f"{threads} threads on {cpus} CPU(s) this process may run on: they wait on one another at "
        f"every parallel region, and the CPU passes take many times as long"
    )


_placements: list[Placement] = []


def set_placements(chosen: Sequence[Placement]) -> None:
    """Keeps the run's placements, its processes' in rank order, for its record."""
    _placements[:] = chosen


def recorded_placements() -> list[dict[str, Any]] | None:
    """The run's placements as its record keeps them, ``None`` for a process nothing placed."""
    return [chosen.record() for chosen in _placements] or None
