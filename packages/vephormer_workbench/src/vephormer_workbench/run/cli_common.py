"""What both task CLIs do before they differ.

The two entry points differ in exactly two things: the schema they build and
the driver they call. Everything around that -- loading the YAML layers,
merging dot overrides, reading a finished run's own record as a valid
input, naming the arm, wiring the log sink -- is one
procedure, and a second copy of it is a second place for the record-reload
path to rot without either pipeline's tests noticing.
"""

import atexit
import faulthandler
import os
import sys
import threading
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, NoReturn

from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf

EXTENDS_KEY: Final = "extends"
"""The key a config names its bases with, relative to its own directory: one
path, or a list merged left to right beneath the config itself.

Composition, not configuration: it says where the rest of this config is, so
it is resolved and removed before anything is validated and never reaches a
run record -- which holds the resolved config, and so stays a single self-
contained layer that reloads with no base to find.

It names fragments only, so a config is abstract or final as a class is: a
fragment is extended and never launched, an arm launched and never extended.
An arm that others built on would be a base whose every edit silently edits
them while its own record says it was one experiment. The bases one config
lists set disjoint keys, so their order decides nothing, and the config's own
body may override any of them.

Explicit ``--config`` layers compose on top without either rule: they are a
launch's ad-hoc overrides, a finished run's record among them, not a corpus.
"""

FRAGMENT_KEY: Final = "fragment"
"""The key a fragment declares itself with, ``fragment: true``: a layer
carrying what arms share, which is not itself an arm, and the only kind of
layer `EXTENDS_KEY` may name.

A fragment may carry a whole config, so it may validate as one; the marker
is what keeps it from being launched. It is read off the last layer
given and removed before anything is validated, as `EXTENDS_KEY` is, so a run
record never carries it.
"""

DEFINITIONS_KEY: Final = "defs"
"""The top-level key holding named values that other keys interpolate, as
``features: ${defs.walks}``, so one fragment can define a value -- a walk
inventory -- that fragments of different trunks place where each trunk reads it.

Composition, like `EXTENDS_KEY`: the interpolations are resolved and the key is
removed before anything is validated, so a run record holds the placed values
and no definition. A definition is a key like any other under the merge, so two
bases defining the same name clash as two bases setting one field do.
"""

CONCAT_RESOLVER: Final = "concat"
"""The interpolation that joins lists, ``${concat:${defs.base},${defs.walks}}``:
a merge replaces a list whole, so a list built from two fragments' parts is
spelled where it is placed."""

OUTPUT_DIR_KEY: Final = "output_dir"
"""The key naming where a run's directory is made, which a config file may leave to its launch
(`with_output_dir`)."""

_MAX_EXTENDS_DEPTH: Final = 8
"""Bound on a chain, so a cycle is a message rather than a recursion error."""


def _concat(*parts: ListConfig | list[Any]) -> list[Any]:
    """The parts' elements in order, each part a list: a node, or a literal such as an
    ``oc.select`` default's ``[]``."""
    joined: list[Any] = []
    for part in parts:
        if isinstance(part, ListConfig):
            joined.extend(OmegaConf.to_container(part, resolve=True))
            continue
        if not isinstance(part, list):
            raise TypeError(f"`{CONCAT_RESOLVER}` joins lists, got {type(part).__name__}.")
        joined.extend(part)
    return joined


if not OmegaConf.has_resolver(CONCAT_RESOLVER):
    OmegaConf.register_resolver(CONCAT_RESOLVER, _concat, annotation_validation="off")


def _read(config: Path, read: dict[Path, DictConfig | ListConfig]) -> DictConfig | ListConfig:
    """A layer's parsed body, read once per resolution and keyed by its
    resolved path.

    A layer is consulted four times while a config resolves -- for its own
    `EXTENDS_KEY`, for its `FRAGMENT_KEY` marker, for the disjointness check
    over a config's bases, and for the merge -- and OmegaConf parses YAML in
    pure Python, so re-reading dominates what resolving costs. Reading once
    also makes a resolution one consistent view of the tree rather than four.
    ``OmegaConf.merge`` copies its operands, so the shared body is not
    mutated by the merges it feeds.
    """
    resolved = config.resolve()
    if resolved not in read:
        read[resolved] = OmegaConf.load(resolved)
    return read[resolved]


def _expand(
    config: Path, read: dict[Path, DictConfig | ListConfig], seen: tuple[Path, ...] = ()
) -> list[Path]:
    """A config's layers, bases first: each base's own layers in the order
    ``extends`` lists them, then the config itself."""
    resolved = config.resolve()
    if resolved in seen:
        chain = " -> ".join(str(layer) for layer in (*seen, resolved))
        raise ValueError(f"`{EXTENDS_KEY}` forms a cycle: {chain}")
    if len(seen) >= _MAX_EXTENDS_DEPTH:
        raise ValueError(
            f"`{EXTENDS_KEY}` nests deeper than {_MAX_EXTENDS_DEPTH} from {seen[0]}; "
            "a base carries what its arms share, not another chain."
        )
    loaded = _read(config, read)
    named = OmegaConf.select(loaded, EXTENDS_KEY)
    if named is None:
        return [config]
    bases = [str(named)] if isinstance(named, str) else [str(base) for base in named]
    if not bases:
        raise ValueError(f"{config}: `{EXTENDS_KEY}` is an empty list; leave the key out.")
    expansions: list[tuple[Path, list[Path]]] = []
    for base in bases:
        parent = (config.parent / base).resolve()
        if not parent.is_file():
            raise ValueError(f"{config}: `{EXTENDS_KEY}` names {base!r}, which is not a file.")
        if not _is_fragment(parent, read):
            raise ValueError(
                f"{config}: `{EXTENDS_KEY}` names {base!r}, which is an arm; move what the two "
                f"share into a fragment (`{FRAGMENT_KEY}: true`) and extend that."
            )
        expansions.append((parent, _expand(parent, read, (*seen, resolved))))
    layers = [layer for _, expanded in expansions for layer in expanded]
    if len(set(layers)) != len(layers):
        repeated = sorted({str(layer) for layer in layers if layers.count(layer) > 1})
        raise ValueError(
            f"{config}: `{EXTENDS_KEY}` reaches {repeated} more than once; a layer merges once, "
            "so name each base in one place."
        )
    owners: dict[str, Path] = {}
    for parent, expanded in expansions:
        for key in _leaf_keys(
            OmegaConf.to_container(
                OmegaConf.merge(*(_read(layer, read) for layer in expanded)), resolve=False
            )
        ):
            clash = next((owned for owned in owners if _overlaps(owned, key)), None)
            if clash is not None:
                raise ValueError(
                    f"{config}: bases {owners[clash]} and {parent} both set {clash!r}; the bases "
                    "one config lists set disjoint keys, so their order decides nothing."
                )
            owners[key] = parent
    return [*layers, config]


def _leaf_keys(layer: object, prefix: str = "") -> list[str]:
    """The dotted paths a merged layer sets, a list or a scalar being a leaf.

    Read unresolved: a base may interpolate a definition another base supplies."""
    if not isinstance(layer, dict):
        return [prefix]
    return [
        leaf
        for key in layer
        if prefix or key not in (EXTENDS_KEY, FRAGMENT_KEY)
        for leaf in _leaf_keys(layer[key], f"{prefix}.{key}" if prefix else str(key))
    ]


def _overlaps(first: str, second: str) -> bool:
    """Whether two dotted paths set the same value, one containing the other."""
    return first == second or first.startswith(f"{second}.") or second.startswith(f"{first}.")


def _is_fragment(config: Path, read: dict[Path, DictConfig | ListConfig]) -> bool:
    """Whether a layer declares itself a fragment; any value but ``true``
    is refused, since a layer that is an arm leaves the key out."""
    value = OmegaConf.select(_read(config, read), FRAGMENT_KEY)
    if value is None:
        return False
    if value is not True:
        raise ValueError(
            f"{config}: `{FRAGMENT_KEY}` must be true where present, got {value!r}; "
            "a layer that is an arm leaves the key out."
        )
    return True


def resolve_config_dict(configs: Sequence[Path], overrides: Sequence[str]) -> dict[str, Any]:
    """The config a run will be built from: the layers, then the dot overrides.

    Layers merge left to right, each one overriding the keys it names and
    leaving the rest, so a recipe file can carry what a group of arms share and
    each arm's file carry only what makes it that arm. Mappings merge key by
    key; a list or a scalar is replaced whole, which is what a feature
    inventory and a trunk's ``blocks`` want -- a per-element merge would leave
    an arm unable to shorten either, and would carry a base's blocks into a
    trunk they do not belong to.

    A layer that names an `EXTENDS_KEY` brings its bases in under itself
    first, in the order it lists them, so a shipped arm is one ``--config``
    however many files it is written across, and explicit layers compose on
    top of that. A base must be a fragment, the bases one layer lists must set
    disjoint keys (`EXTENDS_KEY`), and a file reached twice is refused. A layer
    marked with `FRAGMENT_KEY` may not be the last: it is a fragment, and the
    arm is whatever extends it.

    A finished run's own ``<run_dir>/config.json`` is a valid input here, alone
    or as the first layer: reproducing a run means pointing at its record, not
    hand-editing it first.

    A value under `DEFINITIONS_KEY` is placed wherever a key interpolates it
    and then dropped, and `CONCAT_RESOLVER` joins lists, so a fragment can define
    a list that fragments of different shapes each place, whole or beside their
    own entries.

    ``source_config_stem`` is filled from the *last* layer's basename when the
    merged config leaves it unset: the last layer is the one that makes this
    arm the arm it is, where the earlier ones are the recipe it shares. A
    reloaded record's own stem, and an arm label passed down by ``train-queue``,
    both win over it.
    """
    if not configs:
        raise ValueError("no config given; a run needs at least one config file.")
    for layer in configs:
        if not layer.is_file():
            raise ValueError(f"no such config: {layer}")

    read: dict[Path, DictConfig | ListConfig] = {}
    layers = [expanded for layer in configs for expanded in _expand(layer, read)]
    if _is_fragment(layers[-1], read):
        raise ValueError(
            f"{layers[-1]} is a fragment (`{FRAGMENT_KEY}: true`), not an arm; launch a config "
            "that extends it, or give one as a later layer."
        )
    merged = OmegaConf.merge(
        *(_read(layer, read) for layer in layers),
        OmegaConf.from_dotlist(list(overrides)),
    )
    resolved = OmegaConf.to_container(merged, resolve=True)
    where = " + ".join(str(layer) for layer in layers)
    if not isinstance(resolved, dict):
        raise TypeError(f"{where} must hold a mapping at top level, got {type(resolved).__name__}.")
    resolved.pop(EXTENDS_KEY, None)
    resolved.pop(FRAGMENT_KEY, None)
    resolved.pop(DEFINITIONS_KEY, None)

    if len(layers) > 1:
        # Debug, not info: a queue resolves every arm in its pre-flight, and one
        # line per arm would bury the transcript a person is actually watching.
        logger.debug(f"Layered config: {where}")

    # A top-level key that is not a name never reaches a schema field, and the
    # way to get one is YAML 1.1 reading a bare `on`/`off`/`yes`/`no` as a
    # boolean. Say that, rather than letting `**` raise about keyword arguments.
    named = {key: value for key, value in resolved.items() if isinstance(key, str)}
    if len(named) != len(resolved):
        unnamed = [key for key in resolved if not isinstance(key, str)]
        raise TypeError(
            f"{where}: top-level keys must be names, got {unnamed}. YAML 1.1 reads a "
            "bare on/off/yes/no as a boolean, so quote such a key."
        )

    # Before construction: the models are frozen, so a stem cannot be filled in
    # afterwards.
    if named.get("source_config_stem") is None:
        named["source_config_stem"] = configs[-1].stem
    return named


def with_output_dir(raw: Mapping[str, Any], folder: str) -> dict[str, Any]:
    """A resolved config (`resolve_config_dict`) with ``folder`` as its `OUTPUT_DIR_KEY` where its layers and
    overrides name none.

    The folder is where the checkout keeps the runs, the launch's to say rather than a config file's, so one file
    writes into a private checkout's results repository and into a public copy's own folder alike; a record already
    holds the folder it wrote to, which a reload keeps.
    """
    return {OUTPUT_DIR_KEY: folder, **raw}


EXIT_GRACE_SEC: Final = 120.0
"""How long the exit handlers may take once an entry point has returned."""

TEARDOWN_SEC: Final = 300.0
"""How long a teardown step may take once a run's record is complete (`bounded_teardown`)."""

_WATCHDOG_SLACK_SEC: Final = 60.0
"""How long past a Python-level bound the GIL-free watchdog waits before it ends the process."""


def _arm_watchdog(timeout_sec: float) -> None:
    """End the process with status 1 after ``timeout_sec``, every thread's stack printed first.

    `faulthandler`'s timer is a C thread that needs no GIL, so it fires where a native call that
    hangs holding the GIL -- a collective spinning on a peer that is gone -- stops every Python
    timer and join from ever running again.
    """
    faulthandler.dump_traceback_later(timeout_sec, exit=True)


def bounded_teardown(step: Callable[[], object], timeout_sec: float = TEARDOWN_SEC) -> bool:
    """Run a teardown ``step`` for at most ``timeout_sec``, and say whether it finished.

    For what follows a complete record -- a distributed process group's destroy above all, which
    waits on every peer and can spin at full CPU for hours on a GPU it still holds where one peer
    is gone or wedged. The step runs on a daemon thread, so one that outlasts the bound is
    abandoned there and ends with the process, which `bounded_exit` ends; an error in it is logged
    and reads as unfinished. A step that hangs holding the GIL would hold the join with it, so a
    GIL-free watchdog ends the process with status 1, every stack printed, a minute past the bound.
    """
    failed: list[BaseException] = []

    def run() -> None:
        try:
            step()
        except BaseException as error:  # noqa: BLE001 - reported by the caller's thread below
            failed.append(error)

    _arm_watchdog(timeout_sec + _WATCHDOG_SLACK_SEC)
    worker = threading.Thread(target=run, name="bounded-teardown", daemon=True)
    worker.start()
    worker.join(timeout_sec)
    faulthandler.cancel_dump_traceback_later()
    if worker.is_alive():
        logger.warning(
            f"teardown {getattr(step, '__qualname__', step)!r} still running after "
            f"{timeout_sec:.0f} s; abandoned, the process ends without it"
        )
        return False
    if failed:
        logger.opt(exception=failed[0]).warning("teardown failed; the process ends without it")
        return False
    return True


def bounded_exit(entry: Callable[[], object], grace_sec: float = EXIT_GRACE_SEC) -> NoReturn:
    """Run a console script's `entry`, then end the process with its status.

    Everything a run owes -- its record, its resume point, its publish -- is written
    before the entry point returns, and what follows is teardown only. The
    interpreter's own teardown can crash or wedge after the last line of Python: a
    compiled graph driver on an Intel GPU machine segfaulted there in two runs of three, the same
    under an explicit shutdown of the compile workers or a freed device, and never
    when the process ended itself. So this runs the registered exit handlers -- log
    sinks, worker pools, temporary directories -- then ends the process with
    `os._exit`, skipping the native destructors; a daemon timer ends it anyway if a
    handler outlasts `grace_sec`, and a GIL-free watchdog a minute later where a handler
    hangs holding the GIL, which stops the timer too. An uncaught error's traceback and a
    `SystemExit`'s message are printed first, as the interpreter would have. A teardown
    inside the entry point that can wedge, a process group's destroy, goes through
    `bounded_teardown`, since nothing here bounds the entry point itself. For console
    scripts only: a test calling the entry point in-process would be ended with it.
    """
    status = 1
    try:
        entry()
        status = 0
    except SystemExit as stop:
        match stop.code:
            case None:
                status = 0
            case int(code):
                status = code
            case message:
                print(message, file=sys.stderr)
    except BaseException:  # noqa: BLE001 - the process's last boundary: report, then end with status 1
        traceback.print_exc()

    def end() -> NoReturn:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)

    timer = threading.Timer(grace_sec, end)
    timer.daemon = True
    timer.start()
    _arm_watchdog(grace_sec + _WATCHDOG_SLACK_SEC)
    try:
        atexit._run_exitfuncs()
    except BaseException:  # noqa: BLE001 - a failing exit handler must not keep the process alive
        traceback.print_exc()
    end()
