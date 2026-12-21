"""collect: sinter-style collection with an adaptive batch scheduler.

sinter.collect gives each worker process one task at a time. collect
keeps a pool of workers and hands out short batches (about batch_seconds of
work each), always to the task with the most estimated work left per worker
already on it. Workers move freely between tasks: the tasks with the most
work left get workers first and get the most of them, cheap tasks fill the
gaps, and all tasks tend to finish together.

Every task is sampled with GraphSim (SinterAdapter) and decoded with the
decoder you name: any of sinter's built-in decoders, or your own
sinter.Decoder. Results are sinter.TaskStats, and the checkpoint is a sinter
CSV, so sinter's plotting and CSV tools work on them.
"""

from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import queue
import secrets
import tempfile
import time
import traceback
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sinter
import stim

from ._loss import Decoder
from ._sampler import DECODER_PREFIX, SinterAdapter, detector_error_model

__all__ = ["collect"]

_MASK64 = (1 << 64) - 1


# ---- Decoders ----------------------------------------------------------------


def _resolve_samplers(
    names: Sequence[str],
    custom_decoders: Mapping[str, Any],
    sampler_options: dict[str, Any],
) -> dict[str, tuple[str, sinter.Sampler]]:
    """Map each requested name to (name recorded in the stats, sampler).

    A built-in decoder name ("pymatching", "fusion_blossom", ...) or a
    sinter.Decoder in custom_decoders is sampled with GraphSim and recorded as
    "graphsim+<name>". A sinter.Sampler in custom_decoders runs as it is,
    under its own name.
    """
    out: dict[str, tuple[str, sinter.Sampler]] = {}
    for name in names:
        if name in out:
            continue
        base = name.removeprefix(DECODER_PREFIX)
        entry = custom_decoders.get(name, custom_decoders.get(base))
        if isinstance(entry, sinter.Sampler):
            out[name] = (name, entry)
        elif isinstance(entry, sinter.Decoder):
            out[name] = (
                DECODER_PREFIX + base,
                SinterAdapter(entry, **sampler_options),
            )
        elif entry is not None:
            raise TypeError(
                f"custom_decoders[{name!r}] is a {type(entry).__name__}, not a sinter.Decoder or sinter.Sampler."
            )
        elif base in sinter.BUILT_IN_DECODERS:
            out[name] = (
                DECODER_PREFIX + base,
                SinterAdapter(base, **sampler_options),
            )
        else:
            built_in = ", ".join(sorted(sinter.BUILT_IN_DECODERS))
            raise ValueError(
                f"Unknown decoder {name!r}: not one of sinter's built-in decoders ({built_in}) "
                f"and not in custom_decoders ({', '.join(sorted(custom_decoders)) or 'empty'})."
            )
    return out


# ---- Parent-side task state --------------------------------------------------


@dataclass
class _TaskState:
    task: sinter.Task
    strong_id: str
    decoder: str  # as recorded in the stats
    sampler_key: str  # key into the resolved samplers
    label: str
    max_shots: int | None
    max_errors: int | None
    shots: int = 0
    errors: int = 0
    discards: int = 0
    seconds: float = 0.0
    custom_counts: Counter = field(default_factory=Counter)
    inflight_shots: int = 0
    inflight_batches: int = 0
    batches: int = 0
    completed: bool = False
    run_shots: int = 0  # taken in this run, not loaded from a checkpoint
    started_at: float | None = None  # monotonic time of its first dispatch
    finished_at: float | None = None  # monotonic time it completed

    @property
    def seconds_per_shot(self) -> float:
        # A neutral prior, used only until the first batch comes back.
        return self.seconds / self.shots if self.shots > 0 and self.seconds > 0 else 1.0

    def estimated_remaining_shots(self) -> int:
        """Shots until the first stopping limit is reached, estimated."""
        candidates = []
        if self.max_shots is not None:
            candidates.append(max(0, self.max_shots - self.shots))
        if self.max_errors is not None:
            errors_left = max(0, self.max_errors - self.errors)
            # Smoothed (Jeffreys) error rate, finite before the first error.
            rate = (self.errors + 0.5) / (self.shots + 1.0)
            candidates.append(math.ceil(errors_left / rate))
        return min(candidates)

    def is_complete(self) -> bool:
        return (self.max_shots is not None and self.shots >= self.max_shots) or (
            self.max_errors is not None and self.errors >= self.max_errors
        )

    def estimated_remaining_seconds(self) -> float:
        remaining = max(0, self.estimated_remaining_shots() - self.inflight_shots)
        return remaining * self.seconds_per_shot

    def stats(self) -> sinter.TaskStats:
        return sinter.TaskStats(
            strong_id=self.strong_id,
            decoder=self.decoder,
            json_metadata=self.task.json_metadata,
            shots=self.shots,
            errors=self.errors,
            discards=self.discards,
            seconds=self.seconds,
            custom_counts=Counter(self.custom_counts),
        )


def _min_optional(*values: int | None) -> int | None:
    present = [int(v) for v in values if v is not None]
    return min(present) if present else None


def _label(metadata: Any, index: int) -> str:
    if isinstance(metadata, dict) and metadata:
        preferred = ["d", "distance", "p", "noise", "rounds"]
        keys = [k for k in preferred if k in metadata] + [
            k for k in metadata if k not in preferred
        ]
        return ", ".join(f"{k}={metadata[k]}" for k in keys[:4])
    return f"task {index}"


def _prepare_states(
    tasks: Sequence[sinter.Task],
    decoders: Sequence[str] | None,
    samplers: Mapping[str, tuple[str, sinter.Sampler]],
    max_shots: int | None,
    max_errors: int | None,
) -> list[_TaskState]:
    states: list[_TaskState] = []
    seen: set[tuple[str, str]] = set()
    for index, original in enumerate(tasks):
        circuit = original.circuit
        if circuit is None:
            circuit = stim.Circuit.from_file(original.circuit_path)
        names = (
            list(decoders)
            if decoders is not None
            else [original.decoder or "pymatching"]
        )
        options = original.collection_options
        task_max_shots = _min_optional(max_shots, options.max_shots)
        task_max_errors = _min_optional(max_errors, options.max_errors)
        if task_max_shots is None and task_max_errors is None:
            raise ValueError(
                f"Task {index} has no stopping limit: set max_shots and/or max_errors."
            )
        # sinter's strong_id needs the detector error model, so build it once
        # here, the way sinter.collect does, and send it to the workers.
        dem = original.detector_error_model or detector_error_model(circuit)
        for name in names:
            recorded, _ = samplers[name]
            task = sinter.Task(
                circuit=circuit,
                decoder=recorded,
                detector_error_model=dem,
                postselection_mask=original.postselection_mask,
                postselected_observables_mask=original.postselected_observables_mask,
                json_metadata=original.json_metadata,
                collection_options=sinter.CollectionOptions(
                    max_shots=task_max_shots, max_errors=task_max_errors
                ),
            )
            strong_id = task.strong_id()
            if (strong_id, recorded) in seen:
                raise ValueError(
                    f"Task {index} with decoder {recorded!r} appears twice."
                )
            seen.add((strong_id, recorded))
            states.append(
                _TaskState(
                    task=task,
                    strong_id=strong_id,
                    decoder=recorded,
                    sampler_key=name,
                    label=f"{_label(original.json_metadata, index)} {recorded}",
                    max_shots=task_max_shots,
                    max_errors=task_max_errors,
                )
            )
    return states


# ---- Checkpoints -------------------------------------------------------------

# Seconds between checkpoints while collecting. collect also writes one when it
# stops, so only a killed process loses work, and at most this much.
_CHECKPOINT_SECONDS = 10.0


def _load_checkpoint(path: Path, states: list[_TaskState]) -> None:
    by_key = {(s.strong_id, s.decoder): s for s in states}
    for row in sinter.read_stats_from_csv_files(path):
        state = by_key.get((row.strong_id, row.decoder))
        if state is None:
            continue
        state.shots += row.shots
        state.errors += row.errors
        state.discards += row.discards
        state.seconds += row.seconds
        state.custom_counts.update(row.custom_counts)


def _save_checkpoint(path: Path, states: list[_TaskState]) -> None:
    """Write every task's totals as a sinter CSV, replacing the file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            f.write(sinter.CSV_HEADER + "\n")
            for state in states:
                if state.shots:
                    f.write(state.stats().to_csv_line() + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


# ---- Workers -----------------------------------------------------------------


def _cgroup_cpu_limit(proc: Path, sys_fs: Path) -> float | None:
    """CPUs' worth of time the Linux cgroup quota allows, or None without one."""
    try:
        lines = (proc / "self" / "cgroup").read_text().splitlines()
    except OSError:
        return None
    limits: list[float] = []
    for line in lines:
        hierarchy, controllers, group = line.split(":", 2)
        if hierarchy == "0" and not controllers:  # cgroup v2
            root, files = sys_fs, ("cpu.max",)
        elif "cpu" in controllers.split(","):  # cgroup v1
            root, files = sys_fs / "cpu", ("cpu.cfs_quota_us", "cpu.cfs_period_us")
        else:
            continue
        # A parent's quota binds its children. In a container the group's path
        # may not exist under the mount, and only the root can be read.
        parts = Path(group.lstrip("/")).parts
        for depth in range(len(parts), -1, -1):
            directory = root.joinpath(*parts[:depth])
            try:
                quota, period = " ".join(
                    (directory / f).read_text() for f in files
                ).split()
                if quota != "max" and int(quota) > 0:
                    limits.append(int(quota) / int(period))
            except (OSError, ValueError):
                pass
    return min(limits, default=None)


def _available_cpus(
    proc: Path = Path("/proc"), sys_fs: Path = Path("/sys/fs/cgroup")
) -> int:
    """CPUs this process may use: its affinity, and on Linux its cgroup quota."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13: affinity, PYTHON_CPU_COUNT
        cpus = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    cpus = cpus or 1
    limit = _cgroup_cpu_limit(proc, sys_fs)
    return cpus if limit is None else max(1, min(cpus, math.ceil(limit)))


def _worker_seed(base: int, worker_id: int, task_index: int, generation: int) -> int:
    x = base
    for part in (worker_id, task_index, generation):
        x = (x ^ (part + 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9 & _MASK64
        x ^= x >> 31
    return x


def _worker_loop(
    worker_id: int,
    job_queue: Any,
    result_queue: Any,
    tasks: list[sinter.Task],
    samplers: list[sinter.Sampler],
    cache_limit: int,
    base_seed: int | None,
) -> None:
    cache: OrderedDict[int, sinter.CompiledSampler] = OrderedDict()
    generations: Counter = Counter()

    def compiled(task_index: int) -> sinter.CompiledSampler:
        if task_index in cache:
            cache.move_to_end(task_index)
            return cache[task_index]
        sampler = samplers[task_index]
        if base_seed is not None and isinstance(sampler, SinterAdapter | Decoder):
            # A distinct stream for each worker, task and recompilation.
            sampler = copy.copy(sampler)
            sampler.seed = _worker_seed(
                base_seed, worker_id, task_index, generations[task_index]
            )
        generations[task_index] += 1
        cache[task_index] = sampler.compiled_sampler_for_task(tasks[task_index])
        while len(cache) > cache_limit:
            cache.popitem(last=False)
        return cache[task_index]

    while True:
        job = job_queue.get()
        if job is None:
            return
        task_index, shots = job
        try:
            start = time.monotonic()
            stats = compiled(task_index).sample(shots)
            result_queue.put(
                {
                    "kind": "result",
                    "worker_id": worker_id,
                    "task_index": task_index,
                    "requested_shots": shots,
                    "shots": int(stats.shots),
                    "errors": int(stats.errors),
                    "discards": int(stats.discards),
                    "seconds": float(stats.seconds) or time.monotonic() - start,
                    "custom_counts": dict(stats.custom_counts),
                }
            )
        except BaseException:
            result_queue.put(
                {
                    "kind": "error",
                    "worker_id": worker_id,
                    "task_index": task_index,
                    "traceback": traceback.format_exc(),
                }
            )


# ---- Scheduling --------------------------------------------------------------

# A worker passes over a task it has compiled only for one with more than
# 1 / _STICKINESS times as much work left per worker.
_STICKINESS = 0.5


def _choose_task(
    states: Sequence[_TaskState], rows: Sequence[int], cached: Sequence[int]
) -> int | None:
    """The task in rows for a worker that has the tasks in cached compiled.

    The most estimated work left per worker already on it: big tasks get more
    workers, without starving the small ones. Compiling costs time, so a worker
    stays with a compiled task unless another is far ahead of it.
    """
    candidates = [
        i
        for i in rows
        if not states[i].completed
        and states[i].estimated_remaining_shots() > states[i].inflight_shots
    ]
    if not candidates:
        return None

    def work(i: int) -> float:
        return states[i].estimated_remaining_seconds() / (
            1 + states[i].inflight_batches
        )

    def priority(i: int) -> tuple[float, int, int]:
        return (work(i), -states[i].inflight_batches, -states[i].batches)

    best = max(candidates, key=priority)
    compiled = [i for i in candidates if i in cached]
    if compiled:
        own = max(compiled, key=priority)
        if work(own) >= _STICKINESS * work(best):
            return own
    return best


# ---- Progress bars -----------------------------------------------------------


# Column colours from btop's default theme (cpu, mem, net and proc panels).
_THEME = {
    "header": "bold #eeeeee",
    "label": "#cccccc",
    "shots": "#50f095",  # cpu panel green
    "errors": "#e8555a",  # proc panel red
    "speed": "#dcd179",  # mem panel yellow
    "eta": "#8f87e8",  # net panel violet
    "workers": "#f2e266",
    "spinner": "#50f095",
    "done": "#50f095",
}


def _bar(fraction: float) -> Any:
    """rich's thin progress bar, filling the width it is given."""
    from rich.progress_bar import ProgressBar

    return ProgressBar(total=1.0, completed=fraction)


def _hms(seconds: float | None) -> str:
    if seconds is None:
        return "-:--:--"
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def _metadata_text(metadata: Any) -> str:
    """json_metadata for the table, without d, which has its own column."""
    if isinstance(metadata, dict):
        return ", ".join(f"{k}={v}" for k, v in metadata.items() if k != "d")
    return "" if metadata is None else str(metadata)


def _metadata_d(metadata: Any) -> str:
    if isinstance(metadata, dict) and "d" in metadata:
        return str(metadata["d"])
    return ""


_HOLD_SECONDS = 0.25


def _run_order(states: Sequence[_TaskState]) -> list[int]:
    """Task indices in the order they run.

    Tasks with the same parameters (everything in json_metadata but d) run
    together, one per distance, smallest distance first. Groups keep the order
    they first appear in.
    """
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(states):
        metadata = s.task.json_metadata
        rest = (
            sorted((k, repr(v)) for k, v in metadata.items() if k != "d")
            if isinstance(metadata, dict)
            else []
        )
        groups.setdefault(repr(rest), []).append(i)

    def by_distance(i: int) -> tuple[int, float, int]:
        d = _metadata_d(states[i].task.json_metadata)
        try:
            return (0, float(d), i)
        except ValueError:
            return (1, 0.0, i)

    order: list[int] = []
    for members in groups.values():
        order.extend(sorted(members, key=by_distance))
    return order


class _Window:
    """The tasks on screen, in run order: at most num_workers, and only these run.

    A finished task keeps its row, with a check mark, for _HOLD_SECONDS. Then
    it leaves, and the next task in run order takes its place.
    """

    def __init__(self, states: Sequence[_TaskState], num_workers: int = 1):
        self.states = states
        self.size = max(1, num_workers)
        self.order = _run_order(states)
        # Task numbers, 1 to the number of tasks, in run order.
        self.number = {i: n for n, i in enumerate(self.order, 1)}
        self.rows: list[int] = []
        self._next = 0
        self._holds: dict[int, float] = {}
        self.advance(time.monotonic())

    def advance(self, now: float) -> None:
        for i in list(self.rows):
            if self.states[i].completed:
                until = self._holds.setdefault(i, now + _HOLD_SECONDS)
                if now >= until:
                    self.rows.remove(i)
        while len(self.rows) < self.size and self._next < len(self.order):
            i = self.order[self._next]
            self._next += 1
            if not self.states[i].completed:
                self.rows.append(i)


class _Bars:
    """A live table: a row for each task on screen, then a Total row.

    Columns: Task (its number in run order), d from the task's json_metadata
    (blank without one), a spinner (a green check once the task is done), a
    bar, "xN" when N workers share the task, logical errors, shots taken, the
    task's elapsed time, time left, and the rest of the task's json_metadata
    (with the decoder, when there is more than one).

    The Total row's time left estimates the whole run. A task not yet started
    is assumed to take as long as the average finished task with its d, or,
    before any has finished, as many seconds per shot as the started tasks
    with its d have taken.

    The table is laid out again at every refresh, so it follows the
    terminal's width, and its columns only grow, so numbers stay put.

    A bar counts shots against the task's estimated total (its shots so far
    plus the estimate of what's left), so a task that stops at max_errors
    still fills its bar when it finishes.
    """

    def __init__(
        self,
        states: list[_TaskState],
        num_workers: int = 1,
        console: Any = None,
        window: _Window | None = None,
    ):
        from rich.live import Live
        from rich.spinner import Spinner

        self.states = states
        self.num_workers = num_workers
        self.window = window if window is not None else _Window(states, num_workers)
        self.start = time.monotonic()
        show_decoder = len({s.decoder for s in states}) > 1
        self.labels = [
            ", ".join(
                x
                for x in (
                    _metadata_text(s.task.json_metadata),
                    show_decoder and s.decoder,
                )
                if x
            )
            or s.decoder
            for s in states
        ]
        self.ds = [_metadata_d(s.task.json_metadata) for s in states]
        self.spinners = [Spinner("dots", style=_THEME["spinner"]) for _ in states]
        self.total_spinner = Spinner("dots", style=_THEME["spinner"])
        self.finished = False
        self.widths: dict[Any, int] = {}
        self.live = Live(
            get_renderable=self.render,
            console=console,
            refresh_per_second=20,
            redirect_stdout=False,
            redirect_stderr=False,
        )

    def __enter__(self) -> _Bars:
        self.live.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.finished = exc[0] is None
        self.live.refresh()
        self.live.__exit__(*exc)

    def update(self) -> None:
        # The table is built from the task states at each refresh.
        pass

    def _row_values(self, s: _TaskState) -> dict[str, Any]:
        left = 0 if s.completed else max(1, s.estimated_remaining_shots())
        rate = s.shots / s.seconds if s.shots and s.seconds > 0 else None
        if s.completed:
            eta = 0.0
        elif rate is None:
            eta = None
        else:
            # At the pace of the workers on it now (one, if none are).
            eta = left / rate / max(1, s.inflight_batches)
        return {
            "shots": s.shots,
            "total": s.shots + left,
            "errors": s.errors,
            "eta": eta,
            "workers": s.inflight_batches,
        }

    def _remaining_seconds(self, i: int) -> float | None:
        """Worker seconds left on task i, or None before there is any basis."""
        s = self.states[i]
        if s.completed:
            return 0.0
        if s.shots > 0 and s.seconds > 0:
            return s.estimated_remaining_seconds()
        d = self.ds[i]
        same_d = [j for j in range(len(self.states)) if self.ds[j] == d]
        finished = [
            self.states[j].seconds
            for j in same_d
            if self.states[j].completed and self.states[j].seconds > 0
        ]
        if finished:
            return sum(finished) / len(finished)
        started = [
            j for j in same_d if self.states[j].shots > 0 and self.states[j].seconds > 0
        ]
        if not started:
            started = [
                j
                for j in range(len(self.states))
                if self.states[j].shots > 0 and self.states[j].seconds > 0
            ]
        if not started:
            return None
        rate = sum(self.states[j].seconds_per_shot for j in started) / len(started)
        return s.estimated_remaining_shots() * rate

    def _eta(self) -> float | None:
        """Wall-clock seconds left for the whole run, or None."""
        left = [
            self._remaining_seconds(i)
            for i, s in enumerate(self.states)
            if not s.completed
        ]
        if None in left:
            return None
        return sum(left) / self.num_workers

    def render(self):
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        table = Table(
            box=None,
            padding=(0, 1),
            collapse_padding=True,
            pad_edge=False,
            header_style=_THEME["header"],
            expand=True,
        )
        table.add_column("task", justify="right", no_wrap=True, style=_THEME["label"])
        table.add_column("d", justify="right", no_wrap=True, style=_THEME["label"])
        table.add_column("", width=1, no_wrap=True)
        table.add_column("progress", ratio=1, min_width=8, no_wrap=True)
        table.add_column("", width=3, no_wrap=True, style=_THEME["workers"])
        table.add_column(
            "errors", justify="right", no_wrap=True, style=_THEME["errors"]
        )
        table.add_column("total", justify="right", no_wrap=True, style=_THEME["shots"])
        table.add_column(
            "elapsed", justify="right", no_wrap=True, style=_THEME["speed"]
        )
        table.add_column("eta", justify="right", no_wrap=True, style=_THEME["eta"])
        table.add_column(
            "metadata",
            style=_THEME["label"],
            no_wrap=True,
            overflow="ellipsis",
            max_width=60,
        )

        def mark(finished: bool, spinner: Any):
            return Text("✓", style=_THEME["done"]) if finished else spinner

        for i in self.window.rows:
            s = self.states[i]
            v = self._row_values(s)
            if s.started_at is None:
                elapsed = None
            else:
                elapsed = (s.finished_at or now) - s.started_at
            table.add_row(
                f"{self.window.number[i]}/{len(self.states)}",
                self.ds[i],
                mark(s.completed, self.spinners[i].render(now)),
                _bar(v["shots"] / v["total"] if v["total"] else 1.0),
                f"x{v['workers']}" if v["workers"] > 1 else "",
                f"{v['errors']:,}",
                f"{v['shots']:,}",
                _hms(elapsed) if elapsed is not None else "",
                _hms(v["eta"]),
                self.labels[i],
            )

        rows = [self._row_values(s) for s in self.states]
        done = sum(v["shots"] for v in rows)
        all_done = all(s.completed for s in self.states)
        if self.window.rows:
            table.add_section()
        finished = sum(s.completed for s in self.states)
        table.add_row(
            "total",
            "",
            mark(all_done, self.total_spinner.render(now)),
            _bar(finished / len(self.states)),
            "",
            f"{sum(s.errors for s in self.states):,}",
            f"{done:,}",
            _hms(now - self.start),
            _hms(0.0 if all_done else self._eta()),
            f"{finished} / {len(self.states)} tasks done",
            style="bold",
        )
        # Columns only grow, so numbers don't jump left and right.
        for column in table.columns:
            if column.ratio or column.width or column.header == "metadata":
                continue
            cells = [len(c) if isinstance(c, str) else 0 for c in column._cells]
            width = max([len(str(column.header)), *cells])
            key = column.header or id(column)
            self.widths[key] = max(self.widths.get(key, 0), width)
            column.min_width = self.widths[key]
        return table


class _NoBars:
    def __enter__(self) -> _NoBars:
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def update(self) -> None:
        pass


# ---- Public API --------------------------------------------------------------


def collect(
    tasks: Sequence[sinter.Task],
    *,
    decoders: Sequence[str] | None = None,
    custom_decoders: Mapping[str, sinter.Decoder | sinter.Sampler] | None = None,
    num_workers: int | None = None,
    max_shots: int | None = None,
    max_errors: int | None = None,
    batch_seconds: float = 0.5,
    initial_batch_size: int = 1_000,
    max_batch_shots: int = 100_000,
    cache_tasks_per_worker: int = 4,
    seed: int | None = None,
    checkpoint_path: str | os.PathLike[str] | None = None,
    resume: bool = True,
    start_method: str | None = None,
    print_progress: bool = True,
    count_detection_events: bool = False,
    count_observable_error_combos: bool = False,
) -> list[sinter.TaskStats]:
    """Sample tasks with GraphSim, decode them, and return sinter.TaskStats.

    Args:
        tasks: sinter.Task objects, with a circuit or a circuit_path.
        decoders: Decoders to run on every task, e.g.
            ``["pymatching", "fusion_blossom"]``. Each is one of sinter's
            built-in decoders or a name in custom_decoders. Without it, each
            task's own decoder is used, or pymatching. The stats record a
            decoder ``d`` as ``"graphsim+d"``, so they don't mix with Stim's
            in the same CSV.
        custom_decoders: Your own decoders by name: sinter.Decoder objects,
            sampled with GraphSim, or whole sinter.Sampler objects. They must
            be importable (defined in a module, not in the script or notebook
            you run), because worker processes import them.
        num_workers: Worker processes. Defaults to the number of CPUs this
            process may use (its CPU affinity and, on Linux, its cgroup
            quota).
        max_shots: Shots per task and decoder. A task's
            collection_options can lower it.
        max_errors: Logical errors per task and decoder. A task's
            collection_options can lower it.
        batch_seconds: Aim for batches that take about this long, once a
            task's speed is known. Short batches let workers switch tasks
            often.
        initial_batch_size: Shots in a task's first batches.
        max_batch_shots: Most shots in one batch, which bounds memory.
        cache_tasks_per_worker: Compiled samplers each worker keeps. A worker
            prefers these tasks, so it rarely compiles one twice.
        seed: Base seed. With a seed, each worker and task gets its own
            stream derived from it. The batches still depend on timing, so
            runs are not repeatable shot for shot.
        checkpoint_path: A sinter CSV, written every few seconds while
            collecting and when collect returns or raises. A killed process
            loses at most the last few seconds.
        resume: Start from the totals in checkpoint_path, if it exists.
        start_method: multiprocessing start method ("spawn", "fork", ...).
            Defaults to the platform's.
        print_progress: Show progress bars.
        count_detection_events: As in sinter.
        count_observable_error_combos: As in sinter.

    Returns:
        One sinter.TaskStats per task and decoder.
    """
    tasks = list(tasks)
    if not tasks:
        return []
    if num_workers is None:
        num_workers = _available_cpus()
    if num_workers < 1:
        raise ValueError("num_workers must be at least 1.")
    if batch_seconds <= 0 or initial_batch_size < 1 or max_batch_shots < 1:
        raise ValueError(
            "batch_seconds, initial_batch_size and max_batch_shots must be positive."
        )

    custom = dict(custom_decoders or {})
    names = (
        list(decoders)
        if decoders is not None
        else [t.decoder or "pymatching" for t in tasks]
    )
    samplers = _resolve_samplers(
        names,
        custom,
        {
            "count_detection_events": count_detection_events,
            "count_observable_error_combos": count_observable_error_combos,
        },
    )
    states = _prepare_states(tasks, decoders, samplers, max_shots, max_errors)

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    resumed = checkpoint is not None and resume and checkpoint.exists()
    if resumed:
        _load_checkpoint(checkpoint, states)
        if seed is not None:
            # Don't replay the streams of the run being resumed.
            seed = (int(seed) + secrets.randbits(64)) & _MASK64
    for state in states:
        state.completed = state.is_complete()

    window = _Window(states, num_workers)
    bars = _Bars(states, num_workers, window=window) if print_progress else _NoBars()
    if all(s.completed for s in states):
        if checkpoint is not None:
            _save_checkpoint(checkpoint, states)
        with bars:
            pass
        return [s.stats() for s in states]

    ctx = mp.get_context(start_method)
    result_queue = ctx.Queue()
    job_queues = [ctx.Queue(maxsize=1) for _ in range(num_workers)]
    assignments: list[int | None] = [None] * num_workers
    cache_limit = max(1, cache_tasks_per_worker)
    caches: list[list[int]] = [[] for _ in range(num_workers)]
    worker_tasks = [s.task for s in states]
    worker_samplers = [samplers[s.sampler_key][1] for s in states]
    processes = [
        ctx.Process(
            target=_worker_loop,
            args=(
                i,
                job_queues[i],
                result_queue,
                worker_tasks,
                worker_samplers,
                cache_limit,
                seed,
            ),
            name=f"adaptive-collect-{i}",
            daemon=True,
        )
        for i in range(num_workers)
    ]
    for p in processes:
        p.start()

    def dispatch(worker_id: int) -> bool:
        cached = caches[worker_id]
        index = _choose_task(states, window.rows, cached)
        if index is None:
            assignments[worker_id] = None
            return False
        s = states[index]
        if s.started_at is None:
            s.started_at = time.monotonic()
        remaining = s.estimated_remaining_shots() - s.inflight_shots
        if s.shots > 0 and s.seconds > 0:
            size = max(1, int(s.shots / s.seconds * batch_seconds))
        else:
            size = initial_batch_size
        # Grow at most to the shots taken so far (doubling the total), so an
        # early estimate made from few errors can't send a huge batch.
        size = min(size, max(initial_batch_size, s.shots))
        size = max(1, min(size, max_batch_shots, remaining))
        s.inflight_shots += size
        s.inflight_batches += 1
        assignments[worker_id] = index
        # The worker's cache, least recently used first, as _worker_loop keeps it.
        if index in cached:
            cached.remove(index)
        cached.append(index)
        del cached[:-cache_limit]
        job_queues[worker_id].put((index, size))
        return True

    saved_at = -math.inf  # monotonic time of the last checkpoint
    try:
        with bars:
            window.advance(time.monotonic())
            outstanding = sum(dispatch(i) for i in range(num_workers))
            while outstanding or window.rows or not all(s.completed for s in states):
                try:
                    # A short wait keeps the bars' timers and etas moving.
                    result = result_queue.get(timeout=0.05)
                except queue.Empty:
                    # Finished rows leave after their hold; idle workers take the next task.
                    window.advance(time.monotonic())
                    for w in range(num_workers):
                        if assignments[w] is None and dispatch(w):
                            outstanding += 1
                    bars.update()
                    dead = [
                        (i, p.exitcode)
                        for i, p in enumerate(processes)
                        if p.exitcode not in (None, 0)
                    ]
                    if dead:
                        raise RuntimeError(f"Worker processes exited: {dead}") from None
                    continue
                worker_id = result["worker_id"]
                if result["kind"] == "error":
                    raise RuntimeError(
                        f"Worker {worker_id} failed on {states[result['task_index']].label}:\n{result['traceback']}"
                    )
                s = states[result["task_index"]]
                s.inflight_shots = max(0, s.inflight_shots - result["requested_shots"])
                s.inflight_batches = max(0, s.inflight_batches - 1)
                s.shots += result["shots"]
                s.errors += result["errors"]
                s.discards += result["discards"]
                s.seconds += result["seconds"]
                s.custom_counts.update(result["custom_counts"])
                s.batches += 1
                s.run_shots += result["shots"]
                was_completed = s.completed
                s.completed = s.is_complete()
                if s.completed and not was_completed:
                    s.finished_at = time.monotonic()
                assignments[worker_id] = None
                outstanding -= 1
                if (
                    checkpoint is not None
                    and time.monotonic() - saved_at >= _CHECKPOINT_SECONDS
                ):
                    _save_checkpoint(checkpoint, states)
                    saved_at = time.monotonic()
                window.advance(time.monotonic())
                outstanding += dispatch(worker_id)
                bars.update()
    finally:
        # Save first, on success, errors and Ctrl+C alike: stopping the
        # workers takes a while, and a second Ctrl+C could cut it short.
        try:
            if checkpoint is not None:
                _save_checkpoint(checkpoint, states)
        finally:
            # Workers finish their current short batch, then read the stop marker.
            for q in job_queues:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            for p in processes:
                p.join(timeout=max(2.0, 4 * batch_seconds))
                if p.is_alive():
                    p.terminate()
                    p.join()
            for q in job_queues:
                q.close()
            result_queue.close()

    return [s.stats() for s in states]
