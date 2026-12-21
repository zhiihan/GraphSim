"""Tests for graphsim: GraphSim's frame sampler in sinter."""

import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest
import sinter
import stim

import graphsim

pytest.importorskip("pymatching")

from graphsim._sinter import _adaptive
from graphsim._sinter._adaptive import (
    _available_cpus,
    _choose_task,
    _prepare_states,
    _resolve_samplers,
)
from graphsim.circuit import SinterAdapter, collect, sinter_decoders


def surface_code(p=0.006, distance=3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p,
    )


def test_bit_packed_matches_bools():
    c = graphsim.Circuit(str(surface_code()))
    det, obs = c.compile_detector_sampler(seed=4).sample(
        1000, separate_observables=True
    )
    pdet, pobs = c.compile_detector_sampler(seed=4).sample(
        1000, separate_observables=True, bit_packed=True
    )
    assert pdet.dtype == np.uint8 and pdet.shape == (1000, (c.num_detectors + 7) // 8)
    assert np.array_equal(pdet, np.packbits(det, axis=1, bitorder="little"))
    assert np.array_equal(pobs, np.packbits(obs, axis=1, bitorder="little"))
    m = c.compile_sampler(seed=4)
    rows = m.sample(100)
    packed = c.compile_sampler(seed=4).sample(100, bit_packed=True)
    assert np.array_equal(packed, np.packbits(rows, axis=1, bitorder="little"))


def logical_errors(sampler, task, shots):
    stats = sampler.compiled_sampler_for_task(task).sample(shots)
    assert stats.shots == shots
    return stats.errors


def test_pymatching_matches_stim_then_decode():
    task = sinter.Task(circuit=surface_code())
    shots = 200_000
    ours = logical_errors(SinterAdapter("pymatching"), task, shots)
    # Sinter's own sampler: Stim, then the same decoder.
    decoder = sinter.BUILT_IN_DECODERS["pymatching"]
    d, o = task.circuit.compile_detector_sampler(seed=1).sample(
        shots, separate_observables=True
    )
    compiled = decoder.compile_decoder_for_dem(
        dem=task.circuit.detector_error_model(decompose_errors=True)
    )
    pred = compiled.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(d, axis=1, bitorder="little")
    )
    theirs = int(
        np.any(pred != np.packbits(o, axis=1, bitorder="little"), axis=1).sum()
    )
    sigma = np.sqrt(ours + theirs)
    assert abs(ours - theirs) <= 5 * sigma


class ZeroDecoder(sinter.Decoder):
    """Always predicts no observable flips: errors = raw observable flips."""

    def compile_decoder_for_dem(self, *, dem):
        return ZeroCompiled(dem.num_observables)


class ZeroCompiled(sinter.CompiledDecoder):
    def __init__(self, num_obs):
        self.num_bytes = (num_obs + 7) // 8

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        return np.zeros(
            (bit_packed_detection_event_data.shape[0], self.num_bytes), dtype=np.uint8
        )


class ZeroFileDecoder(sinter.Decoder):
    """The same, through sinter's file interface only."""

    def decode_via_files(
        self,
        *,
        num_shots,
        num_dets,
        num_obs,
        dem_path,
        dets_b8_in_path,
        obs_predictions_b8_out_path,
        tmp_dir,
    ):
        assert (
            pathlib.Path(dem_path).exists() and pathlib.Path(dets_b8_in_path).exists()
        )
        np.zeros(num_shots * ((num_obs + 7) // 8), dtype=np.uint8).tofile(
            obs_predictions_b8_out_path
        )


@pytest.mark.parametrize("decoder", [ZeroDecoder(), ZeroFileDecoder(), "vacuous"])
def test_any_decoder_plugs_in(decoder):
    # Every decoder that predicts nothing fails exactly when the observable
    # flipped, about as often as the raw observable flip rate.
    task = sinter.Task(circuit=surface_code())
    shots = 20_000
    errors = logical_errors(SinterAdapter(decoder), task, shots)
    _, obs = (
        graphsim.Circuit(str(task.circuit))
        .compile_detector_sampler(seed=1)
        .sample(shots, separate_observables=True)
    )
    expected = obs.any(axis=1).sum()
    assert abs(errors - expected) <= 5 * np.sqrt(2 * expected)


def test_decoders_names():
    names = sinter_decoders(["pymatching", "vacuous"], extra={"zero": ZeroDecoder()})
    assert set(names) == {"graphsim+pymatching", "graphsim+vacuous", "graphsim+zero"}
    assert all(isinstance(d, sinter.Sampler) for d in names.values())


def test_unknown_decoder():
    with pytest.raises(ValueError, match="Unknown sinter decoder"):
        SinterAdapter("not_a_decoder")
    with pytest.raises(TypeError):
        SinterAdapter(3)


def test_counts_and_postselection():
    circuit = surface_code(0.02)
    task = sinter.Task(
        circuit=circuit,
        postselection_mask=np.packbits(
            np.arange(circuit.num_detectors) < 4, bitorder="little"
        ),
    )
    sampler = SinterAdapter(
        "pymatching", count_detection_events=True, count_observable_error_combos=True
    )
    stats = sampler.compiled_sampler_for_task(task).sample(5000)
    assert stats.shots == 5000
    assert 0 < stats.discards < 5000
    assert stats.custom_counts["detectors_checked"] == 5000 * circuit.num_detectors
    assert stats.custom_counts["detection_events"] > 0
    assert (
        sum(
            v
            for k, v in stats.custom_counts.items()
            if k.startswith("obs_mistake_mask=")
        )
        == stats.errors
    )


def test_collect_with_workers():
    # sinter sends the sampler to worker processes, so it must pickle.
    stats = sinter.collect(
        num_workers=2,
        tasks=[sinter.Task(circuit=surface_code(), json_metadata={"d": 3})],
        decoders=["graphsim+pymatching"],
        custom_decoders=sinter_decoders(),
        max_shots=20_000,
    )
    assert len(stats) == 1
    assert stats[0].decoder == "graphsim+pymatching"
    assert stats[0].shots >= 20_000
    assert 0 < stats[0].errors < stats[0].shots / 10


def surface_tasks():
    return [
        sinter.Task(circuit=surface_code(p, d), json_metadata={"d": d, "p": p})
        for d in (3, 5)
        for p in (0.004, 0.008)
    ]


def test_collect_matches_sinter_collect():
    tasks = surface_tasks()
    ours = collect(
        tasks,
        decoders=["pymatching"],
        num_workers=2,
        max_shots=40_000,
        seed=5,
        print_progress=False,
    )
    theirs = sinter.collect(
        num_workers=2, tasks=tasks, decoders=["pymatching"], max_shots=40_000
    )
    assert [s.decoder for s in ours] == ["graphsim+pymatching"] * 4
    by_meta = {(t.json_metadata["d"], t.json_metadata["p"]): t for t in theirs}
    for s in ours:
        t = by_meta[s.json_metadata["d"], s.json_metadata["p"]]
        assert s.shots == 40_000 and t.shots >= 40_000
        rate, ref = s.errors / s.shots, t.errors / t.shots
        sigma = np.sqrt(rate / s.shots + ref / t.shots)
        assert abs(rate - ref) <= 5 * sigma


def test_collect_stops_at_max_errors():
    stats = collect(
        surface_tasks()[:2],
        num_workers=2,
        max_shots=10_000_000,
        max_errors=200,
        initial_batch_size=200,
        print_progress=False,
    )
    for s in stats:
        assert 200 <= s.errors < 400
        assert s.shots < 10_000_000


def test_collect_resumes_from_checkpoint(tmp_path):
    path = tmp_path / "stats.csv"
    tasks = surface_tasks()[:2]
    kwargs = dict(num_workers=2, print_progress=False, checkpoint_path=path)
    first = collect(tasks, max_shots=5_000, **kwargs)
    saved = sinter.read_stats_from_csv_files(path)
    assert sorted(s.shots for s in saved) == [5_000, 5_000]
    second = collect(tasks, max_shots=12_000, **kwargs)
    assert [s.shots for s in second] == [12_000, 12_000]
    for a, b in zip(first, second, strict=True):
        assert b.errors >= a.errors
    # Nothing left to do: no workers start and the totals come back as they are.
    third = collect(tasks, max_shots=12_000, **kwargs)
    assert [(s.strong_id, s.shots, s.errors) for s in third] == [
        (s.strong_id, s.shots, s.errors) for s in second
    ]


@pytest.mark.parametrize("start_method", [None, "spawn"])
def test_collect_custom_decoders(start_method):
    # A sinter.Decoder is sampled with GraphSim; a sinter.Sampler runs as it is.
    stats = collect(
        surface_tasks()[:1],
        decoders=["zero", "vacuous", "my_sampler"],
        custom_decoders={
            "zero": ZeroDecoder(),
            "my_sampler": SinterAdapter(ZeroDecoder()),
        },
        start_method=start_method,
        num_workers=2,
        max_shots=5_000,
        print_progress=False,
    )
    assert [s.decoder for s in stats] == [
        "graphsim+zero",
        "graphsim+vacuous",
        "my_sampler",
    ]
    assert all(s.shots == 5_000 for s in stats)
    with pytest.raises(ValueError, match="Unknown decoder"):
        collect(surface_tasks()[:1], decoders=["nope"], max_shots=10)


def test_collect_progress_bars():
    from rich.console import Console

    from graphsim._sinter._adaptive import (
        _Bars,
        _prepare_states,
        _resolve_samplers,
        _run_order,
    )

    samplers = _resolve_samplers(["pymatching"], {}, {})
    states = _prepare_states(surface_tasks(), ["pymatching"], samplers, 1000, None)
    states[0].shots, states[0].errors = 400, 7
    states[0].inflight_batches = 3
    states[0].started_at = time.monotonic() - 150
    states[1].shots, states[1].completed = 1000, True
    # Run order: one of each distance per parameter, smallest distance first.
    order = _run_order(states)
    assert [states[i].task.json_metadata for i in order] == [
        {"d": 3, "p": 0.004},
        {"d": 5, "p": 0.004},
        {"d": 3, "p": 0.008},
        {"d": 5, "p": 0.008},
    ]
    for width in (150, 70):  # the table fits the terminal
        console = Console(width=width, record=True, force_terminal=False)
        with _Bars(states, num_workers=3, console=console):
            pass
        lines = console.export_text().splitlines()
        assert max(len(line) for line in lines) <= width
        header = lines[0].split()
        assert header == [
            "task",
            "d",
            "progress",
            "errors",
            "total",
            "elapsed",
            "eta",
            "metadata",
        ]
        assert "shots/s" not in lines[0]
        # The completed task (states[1]) has no row.
        assert len(lines) == 5  # header, three tasks on screen, Total
        assert lines[-1].split()[0] == "total"
        # d=3, p=0.004 is task 1: 7 errors, 400 shots, 3 workers.
        row = lines[1].split()
        assert row[0] == "1/4" and row[4:7] == ["x3", "7", "400"]
        assert row[-1] == "p=0.004"


def test_adaptive_window_holds_finished_rows():
    from graphsim._sinter._adaptive import _prepare_states, _resolve_samplers, _Window

    samplers = _resolve_samplers(["pymatching"], {}, {})
    states = _prepare_states(surface_tasks(), ["pymatching"], samplers, 1000, None)
    window = _Window(states, num_workers=2)
    assert len(window.rows) == 2
    first, second = window.rows
    states[first].completed = True
    now = 100.0
    window.advance(now)
    assert window.rows == [first, second]  # the check mark is held
    window.advance(now + 0.1)
    assert window.rows == [first, second]
    window.advance(now + 0.3)  # held for 250 ms: now the next task comes in
    assert second in window.rows and first not in window.rows
    assert len(window.rows) == 2
    assert len(window.rows) <= window.size


def test_worker_seeds_leave_your_own_samplers_alone():
    """collect gives each worker its own stream, but only for GraphSim's samplers."""
    import queue

    from graphsim._sinter._adaptive import _worker_loop

    class Compiled(sinter.CompiledSampler):
        def sample(self, shots):
            return sinter.AnonTaskStats(shots=shots, seconds=1.0)

    class Sampler(sinter.Sampler):
        seed = 7

        def compiled_sampler_for_task(self, task):
            seeds.append(self.seed)
            return Compiled()

    class Ours(SinterAdapter):
        def compiled_sampler_for_task(self, task):
            seeds.append(self.seed)
            return Compiled()

    seeds = []
    for sampler in (Sampler(), Ours(seed=7)):
        jobs = queue.Queue()
        jobs.put((0, 10))
        jobs.put(None)
        _worker_loop(0, jobs, queue.Queue(), surface_tasks()[:1], [sampler], 4, 123)
    assert seeds[0] == 7 and seeds[1] != 7


def test_circuit_side_does_not_load_the_loss_side():
    code = (
        "import sys, graphsim.circuit; "
        "assert not [m for m in sys.modules if m.startswith('graphsim._sinter._loss')]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_available_cpus_follows_cgroup_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 16, raising=False)
    proc, sys_fs = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (sys_fs / "a" / "b").mkdir(parents=True)
    # No /proc (Windows, macOS): affinity only.
    assert _available_cpus(tmp_path / "none", sys_fs) == 16

    # v2: the tightest quota from the group up to the root, rounded up.
    (proc / "self" / "cgroup").write_text("0::/a/b\n")
    (sys_fs / "a" / "b" / "cpu.max").write_text("max 100000\n")
    assert _available_cpus(proc, sys_fs) == 16
    (sys_fs / "a" / "cpu.max").write_text("250000 100000\n")
    assert _available_cpus(proc, sys_fs) == 3

    # v1, in a container where the group's path isn't mounted.
    (proc / "self" / "cgroup").write_text("4:cpu,cpuacct:/docker/abc\n")
    (sys_fs / "cpu").mkdir()
    (sys_fs / "cpu" / "cpu.cfs_quota_us").write_text("50000\n")
    (sys_fs / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert _available_cpus(proc, sys_fs) == 1
    (sys_fs / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert _available_cpus(proc, sys_fs) == 16


def test_choose_task_stays_with_compiled_tasks():
    tasks = [sinter.Task(circuit=surface_code(p)) for p in (0.001, 0.002)]
    samplers = _resolve_samplers(["pymatching"], {}, {})
    states = _prepare_states(tasks, ["pymatching"], samplers, 1000, None)
    for s, shots in zip(states, (400, 100), strict=True):
        s.shots, s.seconds = shots, shots / 100
    # Work left: 6 s and 9 s.
    assert _choose_task(states, [0, 1], []) == 1
    assert _choose_task(states, [0, 1], [0]) == 0
    states[0].shots, states[0].seconds = 800, 8.0  # 2 s: now far behind
    assert _choose_task(states, [0, 1], [0]) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_collect_throttles_checkpoints(tmp_path, monkeypatch, fails):
    saved = []
    save = _adaptive._save_checkpoint

    def counting_save(path, states):
        saved.append(sum(s.shots for s in states))
        save(path, states)
        if fails and len(saved) == 1:

            def boom(self, now):
                raise KeyboardInterrupt

            monkeypatch.setattr(_adaptive._Window, "advance", boom)

    monkeypatch.setattr(_adaptive, "_save_checkpoint", counting_save)
    monkeypatch.setattr(_adaptive, "_CHECKPOINT_SECONDS", 1e9)
    path = tmp_path / "stats.csv"
    kwargs = dict(
        tasks=[sinter.Task(circuit=surface_code(0.005))],
        num_workers=2,
        max_shots=20_000,
        print_progress=False,
        checkpoint_path=path,
    )
    if fails:
        with pytest.raises(KeyboardInterrupt):
            collect(**kwargs)
    else:
        collect(**kwargs)
    # One after the first batch, one on the way out, however many batches.
    assert len(saved) == 2
    assert sum(s.shots for s in sinter.read_stats_from_csv_files(path)) == saved[-1]
