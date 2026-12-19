"""adaptive_collect: sinter-style collection with an adaptive batch scheduler.

sinter.collect gives each worker process one task at a time. adaptive_collect
keeps a pool of workers and hands out short batches (about batch_seconds of
work each), always to the task with the most estimated work left per worker
already on it. Workers move freely between tasks: the tasks with the most
work left get workers first and get the most of them, cheap tasks fill the
gaps, and all tasks tend to finish together.

Every task is sampled with GraphSim (GraphSimSampler) and decoded with the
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

from ._sampler import DECODER_PREFIX, GraphSimSampler, detector_error_model

__all__ = ["adaptive_collect"]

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
                GraphSimSampler(entry, **sampler_options),
            )
        elif entry is not None:
            raise TypeError(
                f"custom_decoders[{name!r}] is a {type(entry).__name__}, not a sinter.Decoder or sinter.Sampler."
            )
        elif base in sinter.BUILT_IN_DECODERS:
            out[name] = (
                DECODER_PREFIX + base,
                GraphSimSampler(base, **sampler_options),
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
        if base_seed is not None and isinstance(sampler, GraphSimSampler):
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


# ---- Progress bars -----------------------------------------------------------


# btop's default theme: the panel colours (cpu, mem, net, proc) and the
# green-yellow-red meter gradient.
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
    "track": "#3a3a3a",
}
_GRADIENT = [(0x50, 0xF0, 0x95), (0xF2, 0xE2, 0x66), (0xFA, 0x1E, 0x1E)]


def _gradient(x: float) -> str:
    """btop's meter colour at x in [0, 1]: green, then yellow, then red."""
    x = min(max(x, 0.0), 1.0) * (len(_GRADIENT) - 1)
    i = min(int(x), len(_GRADIENT) - 2)
    t = x - i
    a, b = _GRADIENT[i], _GRADIENT[i + 1]
    r, g, bl = (round(a[k] + (b[k] - a[k]) * t) for k in range(3))
    return f"#{r:02x}{g:02x}{bl:02x}"


class _Meter:
    """A bar that fills the width it is given, coloured like btop's meters."""

    def __init__(self, fraction: float):
        self.fraction = fraction

    def __rich_console__(self, console, options):
        from rich.segment import Segment
        from rich.style import Style

        width = max(1, options.max_width)
        filled = round(self.fraction * width)
        for i in range(width):
            if i < filled:
                yield Segment("■", Style(color=_gradient(i / max(1, width - 1))))
            else:
                yield Segment("■", Style(color=_THEME["track"]))

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement

        return Measurement(8, options.max_width)


def _hms(seconds: float | None) -> str:
    if seconds is None:
        return "-:--:--"
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def _metadata_keys(states: list[_TaskState]) -> list[str]:
    preferred = ["d", "distance", "p", "noise", "rounds"]
    keys: list[str] = []
    for s in states:
        if isinstance(s.task.json_metadata, dict):
            keys += [k for k in s.task.json_metadata if k not in keys]
    return [k for k in preferred if k in keys] + [k for k in keys if k not in preferred]


class _Bars:
    """A live table: a row for all tasks, then one per unfinished task.

    Columns are the tasks' json_metadata keys (d, p, ...), the decoder when
    there is more than one, a bar, "xN" when N workers share the task, shots
    done out of the estimated total, logical errors, speed and time left. A
    task's row goes away when it finishes. The table is laid out again at
    every refresh, so it follows the terminal's width.

    A bar counts shots against the task's estimated total (its shots so far
    plus the estimate of what's left), so a task that stops at max_errors
    still fills its bar when it finishes.
    """

    def __init__(
        self, states: list[_TaskState], num_workers: int = 1, console: Any = None
    ):
        from rich.live import Live
        from rich.spinner import Spinner

        self.states = states
        self.num_workers = num_workers
        self.start = time.monotonic()
        self.keys = _metadata_keys(states)
        self.show_decoder = len({s.decoder for s in states}) > 1 or not self.keys
        self.spinners = [
            Spinner("dots", style=_THEME["spinner"]) for _ in range(len(states) + 1)
        ]
        self.finished = False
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
            "rate": rate,
            "eta": eta,
            "work_left": None if rate is None else left / rate,
            "workers": s.inflight_batches,
        }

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
        table.add_column("", width=1, no_wrap=True)
        for key in self.keys:
            table.add_column(
                key, style=_THEME["label"], no_wrap=True, overflow="ellipsis"
            )
        if self.show_decoder:
            table.add_column(
                "decoder", style=_THEME["label"], no_wrap=True, overflow="ellipsis"
            )
        table.add_column("progress", ratio=1, min_width=8, no_wrap=True)
        table.add_column("", width=3, no_wrap=True, style=_THEME["workers"])
        table.add_column("shots", justify="right", no_wrap=True, style=_THEME["shots"])
        table.add_column(
            "errors", justify="right", no_wrap=True, style=_THEME["errors"]
        )
        table.add_column(
            "shots/s", justify="right", no_wrap=True, style=_THEME["speed"]
        )
        table.add_column("eta", justify="right", no_wrap=True, style=_THEME["eta"])

        rows = [(i, s, self._row_values(s)) for i, s in enumerate(self.states)]
        done = sum(v["shots"] for _, _, v in rows)
        total = sum(v["total"] for _, _, v in rows)
        run_shots = sum(s.run_shots for s in self.states)
        elapsed = now - self.start
        work = [v["work_left"] for _, s, v in rows if not s.completed]
        eta = None if None in work else sum(work) / self.num_workers
        busy = sum(s.inflight_batches for s in self.states)
        all_done = all(s.completed for s in self.states)

        def spinner(i: int, finished: bool):
            return (
                Text("✓", style=_THEME["done"])
                if finished
                else self.spinners[i].render(now)
            )

        label = Text("all", style=_THEME["header"])
        first = [label] + [""] * (len(self.keys) - 1 + self.show_decoder)
        table.add_row(
            spinner(0, all_done),
            *first,
            _Meter(done / total if total else 1.0),
            f"x{busy}" if busy > 1 else "",
            f"{done:,}/{total:,}",
            f"{sum(s.errors for s in self.states):,}",
            f"{run_shots / elapsed:,.0f}" if run_shots and elapsed > 0 else "?",
            _hms(0.0 if all_done else eta),
            end_section=True,
        )
        for i, s, v in rows:
            if s.completed:
                continue
            meta = (
                s.task.json_metadata if isinstance(s.task.json_metadata, dict) else {}
            )
            cells = [str(meta.get(k, "")) for k in self.keys]
            if self.show_decoder:
                cells.append(s.decoder)
            table.add_row(
                spinner(i + 1, False),
                *cells,
                _Meter(v["shots"] / v["total"] if v["total"] else 1.0),
                f"x{v['workers']}" if v["workers"] > 1 else "",
                f"{v['shots']:,}/{v['total']:,}",
                f"{v['errors']:,}",
                f"{v['rate']:,.0f}" if v["rate"] else "?",
                _hms(v["eta"]),
            )
        return table


class _NoBars:
    def __enter__(self) -> _NoBars:
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def update(self) -> None:
        pass


# ---- Public API --------------------------------------------------------------


def adaptive_collect(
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
        num_workers: Worker processes. Defaults to the number of CPUs.
        max_shots: Shots per task and decoder. A task's
            collection_options can lower it.
        max_errors: Logical errors per task and decoder. A task's
            collection_options can lower it.
        batch_seconds: Aim for batches that take about this long, once a
            task's speed is known. Short batches let workers switch tasks
            often.
        initial_batch_size: Shots in a task's first batches.
        max_batch_shots: Most shots in one batch, which bounds memory.
        cache_tasks_per_worker: Compiled samplers each worker keeps.
        seed: Base seed. With a seed, each worker and task gets its own
            stream derived from it. The batches still depend on timing, so
            runs are not repeatable shot for shot.
        checkpoint_path: A sinter CSV written after every batch.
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
    num_workers = num_workers or os.cpu_count() or 1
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

    bars = _Bars(states, num_workers) if print_progress else _NoBars()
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
                max(1, cache_tasks_per_worker),
                seed,
            ),
            name=f"adaptive-collect-{i}",
            daemon=True,
        )
        for i in range(num_workers)
    ]
    for p in processes:
        p.start()

    def choose_task() -> int | None:
        candidates = [
            i
            for i, s in enumerate(states)
            if not s.completed and s.estimated_remaining_shots() > s.inflight_shots
        ]
        if not candidates:
            return None
        # Most estimated work left per worker already on it: big tasks get
        # more workers, without starving the small ones.
        return max(
            candidates,
            key=lambda i: (
                states[i].estimated_remaining_seconds()
                / (1 + states[i].inflight_batches),
                -states[i].inflight_batches,
                -states[i].batches,
            ),
        )

    def dispatch(worker_id: int) -> bool:
        index = choose_task()
        if index is None:
            assignments[worker_id] = None
            return False
        s = states[index]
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
        job_queues[worker_id].put((index, size))
        return True

    try:
        with bars:
            outstanding = sum(dispatch(i) for i in range(num_workers))
            while outstanding:
                try:
                    # A short wait keeps the bars' speeds and etas moving.
                    result = result_queue.get(timeout=0.05)
                except queue.Empty:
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
                s.completed = s.is_complete()
                assignments[worker_id] = None
                outstanding -= 1
                if checkpoint is not None:
                    _save_checkpoint(checkpoint, states)
                outstanding += dispatch(worker_id)
                bars.update()
    except KeyboardInterrupt:
        if checkpoint is not None:
            _save_checkpoint(checkpoint, states)
        raise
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

    if checkpoint is not None:
        _save_checkpoint(checkpoint, states)
    return [s.stats() for s in states]
