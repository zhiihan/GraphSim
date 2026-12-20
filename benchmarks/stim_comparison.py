"""Time GraphSim against Stim's tableau simulator on random Clifford circuits.

Draws the chart in docs/states/simulation.md. Two kinds of circuit on n qubits:

- local: six layers of nearest-neighbor CZs on a line with a few single-qubit
  gates, so every qubit keeps a small degree;
- random: 3n CZs between random pairs, which makes the graph dense.

Both end by measuring every fourth qubit. GraphSim runs ``Circuit.simulate_shot``
(which also returns the final register), Stim runs
``TableauSimulator.do_circuit``; each is timed three times and the best kept.
The times depend on the machine.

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
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
SIZES = (100, 200, 400, 800, 1600, 3200)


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


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    titles = {
        "local": "local circuits (small degree)",
        "random": "random pairs (dense graph)",
    }
    for ax, kind in zip(axes, ("local", "random"), strict=True):
        ours, theirs = [], []
        for n in SIZES:
            text = circuit_text(n, kind)
            g, s = graphsim.Circuit(text), stim.Circuit(text)
            ours.append(best(lambda g=g: g.simulate_shot(seed=1)))
            theirs.append(best(lambda s=s: stim.TableauSimulator().do_circuit(s)))
            print(
                kind,
                n,
                f"graphsim {ours[-1] * 1e3:.2f} ms, stim {theirs[-1] * 1e3:.2f} ms",
            )
        ax.plot(SIZES, [1e3 * t for t in ours], "o-", color=BLUE, label="GraphSim")
        ax.plot(
            SIZES, [1e3 * t for t in theirs], "s--", color=ORANGE, label="Stim tableau"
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
