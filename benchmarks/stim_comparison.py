"""Time GraphSim against Stim's tableau simulator on random Clifford circuits.

Draws the two charts in docs/states/simulation.md. Three kinds of circuit on n
qubits:

- local: six layers of nearest-neighbor CZs on a line with a few single-qubit
  gates, so every qubit keeps a small degree;
- random: 3n CZs between random pairs, which makes the graph dense;
- complete: one CZ on every pair, which gives the graph with the most edges.

All end by measuring every fourth qubit. GraphSim runs with the default CZ and with
fast CZ (``set_default_fast_cphase``). Each time is the best of three, and depends on
the machine.

- stim-comparison.png times whole circuits: ``Circuit.simulate_shot`` (which also
  returns the final register) against ``TableauSimulator.do_circuit``.
- stim-comparison-api.png times one Python method call per gate or measurement:
  ``GraphRegister`` against ``TableauSimulator``, including making the simulator.
  Stim is timed twice: measuring with one ``measure_many`` call, and with one
  ``measure`` call per qubit, which reworks the whole tableau every time.

    uv run --with matplotlib python benchmarks/stim_comparison.py [OUT_DIR]

OUT_DIR defaults to docs/images/states.
"""

import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import stim

import graphsim

# The same axes on every panel, so that they can be compared by eye.
XLIM, YLIM = (75, 35_000), (0.02, 5_000)
TITLES = {
    "local": "local circuits (small degree)",
    "random": "random pairs (dense graph)",
    "complete": "all pairs (complete graph)",
}
# Stim's time for one measure call per qubit grows eightfold per doubling.
MAX_SINGLE_MEASURE = 1600

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images/states")
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#12936a", "#8a8a8a"
SIZES = {
    "local": (100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600),
    # GraphSim's time grows up to eightfold per doubling here, so stop earlier.
    "random": (100, 200, 400, 800, 1600, 3200),
    # Here the circuit itself has n(n - 1)/2 CZs.
    "complete": (100, 200, 400, 800, 1600),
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


def best(f, reps=3):
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def best_graphsim(f, fast):
    graphsim.set_default_fast_cphase(fast)
    try:
        return best(f)
    finally:
        graphsim.set_default_fast_cphase(False)


def circuit_runs(n, kind):
    """Run a whole circuit in each simulator."""
    text = circuit_text(n, kind)
    g, s = graphsim.Circuit(text), stim.Circuit(text)
    return (
        lambda: g.simulate_shot(seed=1),
        lambda: stim.TableauSimulator().do_circuit(s),
    )


def api_runs(n, kind):
    """Make the same method calls, one per gate or measurement, on each simulator."""
    calls = []
    for line in circuit_text(n, kind).splitlines():
        name, *targets = line.split()
        targets = [int(t) for t in targets]
        step = 2 if name == "CZ" else 1
        calls += [(name, targets[i : i + step]) for i in range(0, len(targets), step)]

    def run_graphsim():
        reg = graphsim.GraphRegister(n, seed=1)
        methods = {
            "H": reg.H,
            "S": reg.S,
            "SQRT_X": reg.SQRT_X,
            "CZ": reg.CZ,
            "M": reg.measure,
        }
        for name, targets in calls:
            methods[name](*targets)

    def run_stim(many):
        sim = stim.TableauSimulator(seed=1)
        sim.set_num_qubits(n)
        methods = {
            "H": sim.h,
            "S": sim.s,
            "SQRT_X": sim.sqrt_x,
            "CZ": sim.cz,
            "M": sim.measure,
        }
        for name, targets in calls:
            if many and name == "M":
                break
            methods[name](*targets)
        if many:
            sim.measure_many(*range(0, n, 4))

    return run_graphsim, lambda: run_stim(True), lambda: run_stim(False)


def draw(runs, filename, ylabel, names):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, kind in zip(axes, SIZES, strict=True):
        sizes = SIZES[kind]
        times = [[] for _ in names]
        for n in sizes:
            run_graphsim, *run_stim = runs(n, kind)
            times[0].append(best_graphsim(run_graphsim, fast=False))
            times[1].append(best_graphsim(run_graphsim, fast=True))
            times[2].append(best(run_stim[0]))
            if len(run_stim) > 1 and n <= MAX_SINGLE_MEASURE:
                times[3].append(best(run_stim[1]))
            row = [f"{t[-1] * 1e3:.2f}" for t in times if len(t) == len(times[0])]
            print(kind, n, "ms:", ", ".join(row))
        styles = (("o-", BLUE), ("^-", GREEN), ("s--", ORANGE), ("d:", GREY))
        for t, (style, color), name in zip(times, styles, names, strict=False):
            ax.plot(
                sizes[: len(t)], [1e3 * x for x in t], style, color=color, label=name
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_title(TITLES[kind], fontsize=10)
        ax.set_xlabel("qubits")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    if len(names) > 3:  # too long to fit beside the lines
        handles = axes[0].get_legend_handles_labels()
        fig.legend(*handles, loc="upper center", ncol=2, frameon=False)
        fig.subplots_adjust(top=0.76)
    else:
        axes[0].legend(frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=140, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / filename)


def main():
    draw(
        circuit_runs,
        "stim-comparison.png",
        "time for one circuit (ms)",
        ("GraphSim", "GraphSim, fast CZ", "Stim tableau"),
    )
    draw(
        api_runs,
        "stim-comparison-api.png",
        "time for one circuit (ms)",
        (
            "GraphRegister",
            "GraphRegister, fast CZ",
            "TableauSimulator, measure_many()",
            "TableauSimulator, measure()",
        ),
    )


if __name__ == "__main__":
    main()
