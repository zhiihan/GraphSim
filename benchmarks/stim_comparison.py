"""Time GraphSim against Stim's tableau simulator on random Clifford circuits.

Draws the chart in docs/states/simulation.md. Two kinds of circuit on n qubits:

- local: six layers of nearest-neighbor CZs on a line with a few single-qubit
  gates, so every qubit keeps a small degree;
- random: 3n CZs between random pairs, which makes the graph dense.

Both end by measuring every fourth qubit. GraphSim runs ``Circuit.simulate_shot``
(which also returns the final register), with the default CZ and with fast CZ
(``set_default_fast_cphase``), and Stim runs ``TableauSimulator.do_circuit``;
each is timed three times and the best kept. The times depend on the machine.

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

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images/states")
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#12936a"
SIZES = {
    "local": (100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600),
    # GraphSim's time grows up to eightfold per doubling here, so stop earlier.
    "random": (100, 200, 400, 800, 1600, 3200),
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


def best_graphsim(circuit, fast):
    graphsim.set_default_fast_cphase(fast)
    try:
        return best(lambda: circuit.simulate_shot(seed=1))
    finally:
        graphsim.set_default_fast_cphase(False)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
    titles = {
        "local": "local circuits (small degree)",
        "random": "random pairs (dense graph)",
    }
    for ax, kind in zip(axes, ("local", "random"), strict=True):
        ours, fast, theirs = [], [], []
        for n in SIZES[kind]:
            text = circuit_text(n, kind)
            g, s = graphsim.Circuit(text), stim.Circuit(text)
            ours.append(best_graphsim(g, fast=False))
            fast.append(best_graphsim(g, fast=True))
            theirs.append(best(lambda s=s: stim.TableauSimulator().do_circuit(s)))
            print(
                kind,
                n,
                f"graphsim {ours[-1] * 1e3:.2f} ms, fast CZ {fast[-1] * 1e3:.2f} ms, "
                f"stim {theirs[-1] * 1e3:.2f} ms",
            )
        sizes = SIZES[kind]
        ax.plot(sizes, [1e3 * t for t in ours], "o-", color=BLUE, label="GraphSim")
        ax.plot(
            sizes,
            [1e3 * t for t in fast],
            "^-",
            color=GREEN,
            label="GraphSim, fast CZ",
        )
        ax.plot(
            sizes, [1e3 * t for t in theirs], "s--", color=ORANGE, label="Stim tableau"
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titles[kind], fontsize=10)
        ax.set_xlabel("qubits")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("time per circuit (ms)")
    axes[0].legend(frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / "stim-comparison.png", dpi=140, bbox_inches="tight", facecolor="white"
    )
    print("wrote", OUT / "stim-comparison.png")


if __name__ == "__main__":
    main()
