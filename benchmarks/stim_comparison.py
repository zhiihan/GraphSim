"""Time GraphSim against Stim on Clifford circuits, and measure their memory.

Draws the charts in docs/states/comparing-with-stim.md. Three kinds of circuit on n qubits:

- local: six layers of nearest-neighbor CZs on a line with a few single-qubit
  gates, so every qubit keeps a small degree;
- random: 3n CZs between random pairs, which makes the graph dense;
- complete: one CZ on every pair, which gives the graph with the most edges.

All end by measuring every fourth qubit and have no noise. Three ways to run them:

- circuit: the whole circuit in one call, ``Circuit.simulate_shot`` (which also
  returns the final register) against ``TableauSimulator.do_circuit``;
- api: one Python method call per gate or measurement, ``GraphRegister`` against
  ``TableauSimulator``, including making the simulator. Stim is timed twice: measuring
  with one ``measure_many`` call, and with one ``measure`` call per qubit, which
  reworks the whole tableau every time;
- sampling: ``sample(10_000, bit_packed=True)`` on each library's compiled frame
  sampler. Compiling it is not timed.

The first two run GraphSim with the default CZ and with fast CZ
(``set_default_fast_cphase``). Sampling does not use the graph, so it has one line.

Every point runs in a new process. The time is the best of three, or a single run if
that takes over a minute. The memory comes from one more run under memray: the most
that is allocated at once, from parsing the circuit (and compiling the sampler) to the
end of the run. The circuit's text and the Python list of calls exist before that and
don't count. ``measure`` needs as much memory as ``measure_many``, so Stim's memory is
only measured with the second.

The results depend on the machine. Measuring everything takes about 25 minutes and up
to 10 GB of memory, so the results are kept in stim-comparison.csv, and
--redraw draws from that.

    uv run --with matplotlib --with memray python benchmarks/stim_comparison.py [OUT_DIR] [--redraw]

OUT_DIR defaults to docs/images/states.
"""

import argparse
import csv
import multiprocessing
import random
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import memray
import stim

import graphsim

SIZES = (100, 200, 400, 800, 1600, 3200, 6400, 12800)
# The same axes on every panel, so that they can be compared by eye.
XLIM, YLIM = (75, 17_000), (0.02, 2_000_000)
MEMORY_YLIM = (0.005, 20_000)
SHOTS = 10_000
# Panels, from left to right.
KINDS = {
    "local": "local circuits (small degree)",
    "random": "random pairs (dense graph)",
    "complete": "all pairs (complete graph)",
}
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#12936a", "#8a8a8a"
# The lines of each chart: name in the CSV file, label and style.
LINES = {
    "circuit": {
        "graphsim": ("GraphSim", "o-", BLUE),
        "graphsim_fast": ("GraphSim, fast CZ", "^-", GREEN),
        "stim": ("Stim tableau", "s--", ORANGE),
    },
    "api": {
        "graphsim": ("GraphRegister", "o-", BLUE),
        "graphsim_fast": ("GraphRegister, fast CZ", "^-", GREEN),
        "stim": ("TableauSimulator, measure_many()", "s--", ORANGE),
        "stim_measure": ("TableauSimulator, measure()", "d:", GREY),
    },
    "sampling": {
        "graphsim": ("GraphSim", "o-", BLUE),
        "stim": ("Stim", "s--", ORANGE),
    },
}
TITLES = {
    "circuit": "Circuit Simulation",
    "api": "API Simulation",
    "sampling": "Frame Sampling",
}
YLABELS = {
    "circuit": "time for one circuit (ms)",
    "api": "time for one circuit (ms)",
    "sampling": f"time for {SHOTS:,} shots (ms)",
}
FILES = {
    "circuit": "stim-comparison.png",
    "api": "stim-comparison-api.png",
    "sampling": "stim-comparison-sampling.png",
}


def circuit_text(n, kind, seed=0):
    rng = random.Random(seed)
    gates = ["S", "H", "SQRT_X"]
    lines = ["H " + " ".join(map(str, range(n)))]
    if kind == "local":
        for layer in range(6):
            lines += [f"CZ {q} {q + 1}" for q in range(layer % 2, n - 1, 2)]
            lines += [
                f"{rng.choice(gates)} {q}" for q in range(n) if rng.random() < 0.3
            ]
    elif kind == "complete":
        lines += [
            "CZ " + " ".join(f"{a} {b}" for b in range(a + 1, n)) for a in range(n - 1)
        ]
    else:
        for _ in range(3 * n):
            a, b = rng.sample(range(n), 2)
            lines += [f"CZ {a} {b}", f"{rng.choice(gates)} {rng.randrange(n)}"]
    lines.append("M " + " ".join(map(str, range(0, n, 4))))
    return "\n".join(lines)


def circuit_run(text, line):
    """Parse a circuit, and return a function that runs it whole."""
    if line == "stim":
        s = stim.Circuit(text)
        return lambda: stim.TableauSimulator().do_circuit(s)
    g = graphsim.Circuit(text)
    return lambda: g.simulate_shot(seed=1)


def sampling_run(text, line):
    """Compile a circuit's frame sampler, and return a function that samples it."""
    circuit = (stim if line == "stim" else graphsim).Circuit(text)
    sampler = circuit.compile_sampler(seed=1)
    return lambda: sampler.sample(SHOTS, bit_packed=True)


def api_run(n, kind, line):
    """A function that makes one method call per gate, the same for each simulator."""
    if kind == "complete":

        def apply_gates(gates):
            for q in range(n):
                gates["H"](q)
            cz = gates["CZ"]
            for a in range(n - 1):
                for b in range(a + 1, n):
                    cz(a, b)

    else:
        calls = []
        for text in circuit_text(n, kind).splitlines()[:-1]:
            name, *targets = text.split()
            targets = [int(t) for t in targets]
            step = 2 if name == "CZ" else 1
            calls += [
                (name, targets[i : i + step]) for i in range(0, len(targets), step)
            ]

        def apply_gates(gates):
            for name, targets in calls:
                gates[name](*targets)

    def run_graphsim():
        reg = graphsim.GraphRegister(n, seed=1)
        apply_gates({"H": reg.H, "S": reg.S, "SQRT_X": reg.SQRT_X, "CZ": reg.CZ})
        for q in range(0, n, 4):
            reg.measure(q)

    def run_stim():
        sim = stim.TableauSimulator(seed=1)
        sim.set_num_qubits(n)
        apply_gates({"H": sim.h, "S": sim.s, "SQRT_X": sim.sqrt_x, "CZ": sim.cz})
        if line == "stim":
            sim.measure_many(*range(0, n, 4))
        else:
            for q in range(0, n, 4):
                sim.measure(q)

    return run_stim if line.startswith("stim") else run_graphsim


def best_ms(run):
    times = []
    while len(times) < 3 and (not times or times[0] < 60):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def peak_mb(setup):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.bin"
        with memray.Tracker(path, file_format=memray.FileFormat.AGGREGATED_ALLOCATIONS):
            setup()()
        return memray.FileReader(path).metadata.peak_memory / 2**20


def prepare(chart, n, kind, line):
    """A function that sets up the run and returns it."""
    if chart == "api":
        run = api_run(n, kind, line)
        return lambda: run
    text = circuit_text(n, kind)
    make = circuit_run if chart == "circuit" else sampling_run
    return lambda: make(text, line)


def measure_point(point):
    """Time one point and measure its memory."""
    chart, kind, line, n = point
    graphsim.set_default_fast_cphase(line == "graphsim_fast")
    setup = prepare(chart, n, kind, line)
    ms = f"{best_ms(setup()):.3f}"
    mb = "" if line == "stim_measure" else f"{peak_mb(setup):.4f}"
    print(*point, ms, mb, flush=True)
    return (*point, ms, mb)


def measure_all(path):
    points = [
        (chart, kind, line, n)
        for n in reversed(SIZES)  # the slowest first
        for chart in ("api", "circuit", "sampling")
        for line in reversed(LINES[chart])
        for kind in KINDS
    ]
    # Parsing the largest complete graph takes several GB, so do those one at a time.
    big = [p for p in points if p[0] != "api" and p[1] == "complete" and p[3] > 6400]
    rest = [p for p in points if p not in big]
    context = multiprocessing.get_context("spawn")
    rows = []
    # Three at a time ran as fast as one on a machine with four cores.
    for workers, group in ((3, rest), (1, big)):
        with context.Pool(workers, maxtasksperchild=1) as pool:
            rows += pool.imap_unordered(measure_point, group, chunksize=1)
    rows.sort()
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("chart", "circuit", "line", "qubits", "ms", "peak_mb"))
        writer.writerows(rows)


def draw_panel(ax, rows, chart, kind, column):
    for line, (label, style, color) in LINES[chart].items():
        points = sorted(
            (int(r["qubits"]), float(r[column]))
            for r in rows
            if (r["chart"], r["circuit"], r["line"]) == (chart, kind, line)
            and r[column]
        )
        if not points:
            continue
        if column == "peak_mb":
            label = label.removesuffix(", measure_many()")
        ax.plot(*zip(*points, strict=True), style, color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*(YLIM if column == "ms" else MEMORY_YLIM))
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    print("wrote", path)


def draw_times(chart, rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, (kind, title) in zip(axes, KINDS.items(), strict=True):
        draw_panel(ax, rows, chart, kind, "ms")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("qubits")
    axes[0].set_ylabel(YLABELS[chart])
    fig.suptitle(TITLES[chart], fontsize=13, y=1.02)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=len(LINES[chart]),
        frameon=False,
    )
    fig.subplots_adjust(top=0.8)
    save(fig, out / FILES[chart])


def draw_memory(rows, out):
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), sharex=True, sharey=True)
    for row, chart in zip(axes, LINES, strict=True):
        for ax, kind in zip(row, KINDS, strict=True):
            draw_panel(ax, rows, chart, kind, "peak_mb")
        row[0].set_ylabel(f"{TITLES[chart]}\npeak memory (MB)")
        row[0].legend(loc="upper left", frameon=False, fontsize=8)
    for ax, title in zip(axes[0], KINDS.values(), strict=True):
        ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("qubits")
    fig.suptitle("Peak Memory", fontsize=13, y=0.94)
    save(fig, out / "stim-comparison-memory.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", nargs="?", type=Path, default="docs/images/states")
    parser.add_argument("--redraw", action="store_true", help="use the saved results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "stim-comparison.csv"
    if not args.redraw:
        measure_all(path)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for chart in LINES:
        draw_times(chart, rows, out)
    draw_memory(rows, out)


if __name__ == "__main__":
    main()
