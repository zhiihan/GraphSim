"""Reproduce Fig. 9b of Bell, Pettersson and Paesani, PRX Quantum 4, 020328 (2023).

Logical fusion of two copies of the graph codes of their Fig. 5(d) (optimized for
arbitrary-basis measurement, n = 4 to 9 code qubits; n = 4 is the pentagon), with
50% physical fusions and per-photon loss l. A fusion is lost unless both photons
arrive (probability (1 - l)^2), as in the paper.

- Adaptive (solid): FusionDecoder(method="bell_fixed_pair").
- Transversal (dashed): FusionDecoder(method="transversal"), failure bases
  re-optimized at every loss rate, as the paper does.
- Boosted (dotted): max over m of (1 - 2^-m) (1 - l)^(2^m), Ref. [36] of the paper.

The graphs were read off Fig. 5(d) of the paper. Fusion success with identical
codes, fused pairwise in XX/ZZ with X, Y or Z failure, is the same for locally
equivalent graphs, so the minimum-edge representatives drawn there serve.

Run from the repository root:

    uv run --with matplotlib python benchmarks/fusion_bell_fig9b.py [OUT_DIR]

It writes fusion_fig9b.csv and fusion_fig9b.png to OUT_DIR (default
docs/images/fusion-decoding) and prints our numbers next to values read off
the published figure.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import graphsim

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images/fusion-decoding")


def code_from_named_edges(edges, input_name="I"):
    names = sorted({v for e in edges for v in e}, key=lambda v: (v != input_name, v))
    index = {v: i for i, v in enumerate(names)}
    return graphsim.GraphCode.from_edges([(index[a], index[b]) for a, b in edges], 0)


# Fig. 5(d) of the paper; "I" is the input (orange) vertex.
FIG5D = {
    4: [("I", "a"), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "I")],
    5: [("I", "a"), ("I", "b"), ("a", "c"), ("c", "d"), ("d", "b"), ("d", "e")],
    6: [
        ("I", "T"),
        ("I", "R"),
        ("T", "L"),
        ("L", "C"),
        ("C", "R"),
        ("L", "BL"),
        ("BL", "BR"),
        ("BR", "R"),
    ],
    7: [
        ("TL", "TR"),
        ("TL", "L"),
        ("TL", "C"),
        ("TR", "C"),
        ("TR", "R"),
        ("L", "I"),
        ("R", "I"),
        ("C", "I"),
        ("L", "BL"),
        ("R", "BR"),
        ("BL", "BR"),
        ("C", "BL"),
        ("C", "BR"),
    ],
    8: [
        ("T", "UL"),
        ("T", "UR"),
        ("T", "C"),
        ("UL", "L"),
        ("UR", "R"),
        ("L", "I"),
        ("R", "I"),
        ("C", "I"),
        ("C", "BL"),
        ("C", "BR"),
        ("L", "BL"),
        ("R", "BR"),
        ("BL", "BR"),
    ],
    9: [
        ("I", "B"),
        ("I", "C"),
        ("I", "M"),
        ("A", "B"),
        ("A", "L"),
        ("A", "M"),
        ("D", "C"),
        ("D", "R"),
        ("D", "M"),
        ("B", "BL"),
        ("C", "BR"),
        ("B", "R"),
        ("C", "L"),
        ("L", "M"),
        ("R", "M"),
        ("M", "BL"),
        ("M", "BR"),
        ("BL", "BR"),
    ],
}

# Adaptive curves read off the published Fig. 9b (pixel positions of the solid lines), for comparison.
PAPER_ADAPTIVE = {
    0.001: {4: 0.93, 5: 0.968, 6: 0.986, 7: 0.989, 8: 0.991, 9: 0.997},
    0.01: {4: 0.92, 5: 0.945, 7: 0.981, 8: 0.993, 9: 0.99},
    0.05: {5: 0.829, 6: 0.885, 7: 0.929, 8: 0.953, 9: 0.937},
    0.1: {7: 0.829, 8: 0.855, 9: 0.84},
}
# Quoted in the text: adaptive 0.86 at 10% loss, > 0.99 at 1%; transversal > 0.8 at 5%, > 0.95 at 1%.

LOSSES = np.logspace(-3, 0, 31)[:-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, edges in FIG5D.items():
        code = code_from_named_edges(edges)
        assert code.n == n
        adaptive = graphsim.FusionDecoder(code, p_fail=0.5, method="bell_fixed_pair")
        for loss in LOSSES:
            eta = 1 - loss
            transversal = graphsim.FusionDecoder(
                code, p_fail=0.5, method="transversal", transmission=eta
            )
            rows.append(
                {
                    "n": n,
                    "loss": float(loss),
                    "adaptive": adaptive.success_probability(eta),
                    "transversal": transversal.success_probability(eta),
                }
            )
        print(f"n = {n} done", flush=True)
    with open(OUT / "fusion_fig9b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nAdaptive, ours vs read off the paper's figure:")
    for loss, paper in PAPER_ADAPTIVE.items():
        for n, p in paper.items():
            code = code_from_named_edges(FIG5D[n])
            ours = graphsim.FusionDecoder(
                code, p_fail=0.5, method="bell_fixed_pair"
            ).success_probability(1 - loss)
            print(
                f"  loss {loss:<6} n = {n}: ours {ours:.3f}, paper {p:.3f}, diff {ours - p:+.3f}"
            )

    fig, ax = plt.subplots(figsize=(5, 3.8))
    colors = plt.cm.plasma(np.linspace(0.9, 0, len(FIG5D)))
    for color, n in zip(colors, FIG5D, strict=True):
        sub = [r for r in rows if r["n"] == n]
        x = [r["loss"] for r in sub]
        ax.plot(x, [r["adaptive"] for r in sub], "-", color=color, label=str(n))
        ax.plot(x, [r["transversal"] for r in sub], "--", color=color)
    boosted = [
        max((1 - 0.5**m) * (1 - loss) ** (2**m) for m in range(1, 9)) for loss in LOSSES
    ]
    ax.plot(LOSSES, boosted, "k:", label="boosted")
    ax.set_xscale("log")
    ax.set_xlabel("Physical loss")
    ax.set_ylabel("Logical fusion success prob.")
    ax.legend(
        title="n (solid adaptive, dashed transversal)",
        fontsize=8,
        title_fontsize=8,
        loc="lower left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fusion_fig9b.png", dpi=150)
    print(f"\nWrote {OUT / 'fusion_fig9b.png'} and {OUT / 'fusion_fig9b.csv'}")


if __name__ == "__main__":
    main()
