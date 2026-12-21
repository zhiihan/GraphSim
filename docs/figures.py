"""Draw the figures in the documentation.

Every figure is computed from GraphSim itself, with fixed seeds, so rerunning
this script gives the same pictures. Run from the repository root:

    uv run --with matplotlib python docs/figures.py [OUT_DIR]

OUT_DIR defaults to docs/images. (The frame-sampler figures come from
benchmarks/frame_sampler_statistics.py.)
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import graphsim

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK = "#191919"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": INK,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def circle(n, radius=None, start=-90):
    """Positions in cells on a circle, first vertex on top."""
    radius = radius or max(0.5, n / (2 * math.pi))
    return [
        (
            radius * math.cos(math.radians(start + 360 * i / n)),
            radius * math.sin(math.radians(start + 360 * i / n)),
        )
        for i in range(n)
    ]


def draw_graph(ax, reg, title, **kwargs):
    graphsim.draw(reg, ax, **kwargs)
    ax.set_title(title, fontsize=10, color=INK)


def cluster(n):
    reg = graphsim.GraphRegister(n)
    for q in range(n):
        reg.H(q)
    for q in range(n - 1):
        reg.CZ(q, q + 1)
    return reg


def measurement_figure():
    """A 5-qubit cluster state before and after measuring its middle qubit."""
    reg = cluster(5)
    pos = [(0.6 * i, 0.0) for i in range(5)]  # closer than a cell, so nodes read larger
    # two figures of one row each: the cluster with its Z measurement, then Y and X
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.2))
    draw_graph(axes[0], reg, "cluster state", positions=pos)
    r = reg.copy()
    r.measure(2, force=0, basis="Z")
    draw_graph(axes[1], r, "after measuring qubit 2 in Z", positions=pos, mark=[2])
    save(fig, "graphregister/measurement.png")
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.2))
    for ax, basis in zip(axes, "YX", strict=True):
        r = reg.copy()
        r.measure(2, force=0, basis=basis)
        draw_graph(
            ax, r, f"after measuring qubit 2 in {basis}", positions=pos, mark=[2]
        )
    save(fig, "graphregister/measurement-yx.png")


def local_complement_figure():
    """The same state drawn as two graphs: local complementation with VOPs."""
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    pos = [(0.0, 0.0), (0.0, -1.0), (-0.87, 0.5), (0.87, 0.5)]
    reg = graphsim.GraphRegister(4)
    for q in range(4):
        reg.H(q)
    for leaf in (1, 2, 3):
        reg.CZ(0, leaf)
    draw_graph(axes[0], reg, "star graph", positions=pos)
    other = reg.copy()
    other.lc_rewrite(0)
    draw_graph(axes[1], other, "after lc_rewrite(0)", positions=pos)
    assert reg.canonical_key() == other.canonical_key()
    save(fig, "graphregister/local-complementation.png")


def canonical_figure():
    """Two registers in the same state, and the canonical form they share."""
    circuit = graphsim.Circuit("H 0 1 2 3\nCZ 0 1 1 2 2 3\nS 1\nH 1\nCZ 1 3\nH 2")
    reg = circuit.simulate_shot(seed=0).register
    canon = reg.canonical_form()
    other = reg.copy()
    other.lc_rewrite(1)
    assert other.canonical_key() == reg.canonical_key()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    pos = circle(4, start=-135)
    draw_graph(axes[0], reg, "as simulated", positions=pos)
    draw_graph(axes[1], other, "after lc_rewrite(1)", positions=pos)
    draw_graph(axes[2], canon, "canonical_form()", positions=pos)
    save(fig, "canonical/same-state.png")


def code_figure():
    """The [[5, 1, 3]] code's graph and the pentagon code's."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    pos5 = [*circle(5), (0.0, 0.0)]
    reg = graphsim.GraphRegister(6)
    for v in range(6):
        reg.H(v)
    for i in range(5):
        reg.CZ(i, (i + 1) % 5)
        reg.CZ(5, i)
    draw_graph(
        axes[0],
        graphsim.GraphCode(reg, inputs=[5]),
        "[[5, 1, 3]]: input 5 joined to all",
        positions=pos5,
        labels="index",
    )
    pent = graphsim.GraphRegister(5)
    for v in range(5):
        pent.H(v)
    for v in range(5):
        pent.CZ(v, (v + 1) % 5)
    draw_graph(
        axes[1],
        graphsim.GraphCode(pent, inputs=[0]),
        "pentagon code: input 0",
        positions=circle(5),
        labels="index",
    )
    save(fig, "graphcode/codes.png")


def circuit_columns(circuit, nqubits):
    """Cells of a circuit diagram, one list per qubit, from a GraphCode encoder.

    Reads the circuit's text: ``H``, ``RX`` (the |+> labels), ``CZ`` pairs, ``MX``
    and the classical feedback ``CX``/``CZ`` ``rec[-1]``.
    """
    labels = [r"$|+\rangle$"] * nqubits
    columns = []  # each a dict: qubit -> cell
    meter = None
    for line in str(circuit).splitlines():
        name, *args = line.split()
        if name == "H":
            columns.append({int(a): ("gate", "$H$") for a in args})
            labels[int(args[0])] = r"$|\phi\rangle$"
        elif name == "CZ" and args[0] != "rec[-1]":
            for a, b in zip(args[::2], args[1::2], strict=True):
                lo, hi = sorted((int(a), int(b)))
                columns.append({lo: ("ctrl", hi - lo), hi: ("control",)})
        elif name == "MX":
            meter = int(args[0])
            columns.append({meter: ("meter", "X", None)})
        elif name in ("CX", "CZ"):  # feedback: rec[-1] q
            pauli = {"CX": "X", "CY": "Y", "CZ": "Z"}[name]
            col = columns[-1] if columns and "feedback" in columns[-1] else {}
            col["feedback"] = True
            for target in args[1::2]:
                col[int(target)] = ("gate", f"${pauli}^m$")
            if col not in columns:
                columns.append(col)
    # the classical wire runs from the measurement to the last correction
    last = max(
        (q for c in columns if "feedback" in c for q in c if q != "feedback"),
        default=meter,
    )
    rows = [[("lstick", labels[q])] for q in range(nqubits)]
    after_meter = False
    for col in columns:
        for q in range(nqubits):
            cell = col.get(q, "cw" if after_meter and q == meter else "qw")
            if cell[0] == "meter":
                cell = ("meter", "X", last)
                after_meter = True
            rows[q].append(cell)
    return rows


def circuit_diagram(rows, ax):
    """Draw a small quantum circuit from rows of cells, like quantikz.

    Each row is a list of cells, one per column: ``("lstick", text)``,
    ``("gate", text)``, ``("ctrl", rows_down)`` (a dot joined to a control or
    gate rows down), ``("control",)`` (a dot), ``("meter", text, last_row)``,
    ``"qw"`` (quantum wire) or ``"cw"`` (classical wire).
    """
    ncols = len(rows[0])
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            kind = cell if isinstance(cell, str) else cell[0]
            if kind == "lstick":
                ax.text(
                    x + 0.9, y, cell[1], ha="right", va="center", size=12, color=INK
                )
            elif kind == "cw":
                for dy in (-0.04, 0.04):
                    ax.plot([x, x + 1], [y + dy] * 2, color=INK, lw=0.9, zorder=1)
            else:
                ax.plot([x, x + 1], [y, y], color=INK, lw=1.2, zorder=1)
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            if isinstance(cell, str):
                continue
            cx = x + 0.5
            if cell[0] in ("gate", "meter"):
                w = 0.64
                ax.add_patch(
                    plt.Rectangle(
                        (cx - w / 2, y - 0.3),
                        w,
                        0.6,
                        fc="white",
                        ec=INK,
                        lw=1.2,
                        zorder=2,
                    )
                )
                label = cell[1] if cell[0] == "gate" else f"$M_{cell[1]}$"
                ax.text(
                    cx, y, label, ha="center", va="center", size=11, color=INK, zorder=3
                )
                if cell[0] == "meter":
                    ax.plot(
                        [cx] * 2,
                        [y + 0.3, cell[2]],
                        color=INK,
                        lw=0.9,
                        ls=(0, (2, 2)),
                        zorder=0,
                    )
            elif cell[0] in ("ctrl", "control"):
                ax.scatter([cx], [y], s=38, color=INK, zorder=3)
                if cell[0] == "ctrl":
                    ax.plot([cx, cx], [y, y + cell[1]], color=INK, lw=1.2, zorder=2)
    ax.set_xlim(-0.2, ncols + 0.1)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.axis("off")


def pentagon_code():
    reg = graphsim.GraphRegister(5)
    for v in range(5):
        reg.H(v)
    for v in range(5):
        reg.CZ(v, (v + 1) % 5)
    return graphsim.GraphCode(reg, inputs=[0])


def encoder_figure():
    """The encoder circuit of the pentagon code, and the code drawn."""
    code = pentagon_code()
    rows = circuit_columns(code.encoder_circuit(), 5)
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    circuit_diagram(rows, ax)
    ax.set_title("Equivalent encoder circuit", fontsize=10, color=INK)
    save(fig, "graphcode/encoder-circuit.png")
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    graphsim.draw(code, ax, labels="both")
    ax.set_title("Graph of the pentagon code", fontsize=10, color=INK)
    save(fig, "graphcode/pentagon-draw.png")


def lc_class_figure():
    """All graphs of the four-qubit GHZ state's LC class: four stars and K4."""

    def complement(edges, v):
        nbrs = sorted(b if a == v else a for a, b in edges if v in (a, b))
        out = set(edges)
        for i, a in enumerate(nbrs):
            for b in nbrs[i + 1 :]:
                out ^= {(a, b)}
        return frozenset(out)

    start = frozenset({(0, 1), (0, 2), (0, 3)})
    seen, queue = [start], [start]
    for graph in queue:
        for v in range(4):
            nxt = complement(graph, v)
            if nxt not in seen:
                seen.append(nxt)
                queue.append(nxt)
    seen.sort(key=lambda g: (len(g), sorted(g)))
    fig, axes = plt.subplots(1, len(seen), figsize=(2.2 * len(seen), 2.4))
    pos = circle(4, start=-135)
    for ax, edges in zip(axes, seen, strict=True):
        reg = graphsim.GraphRegister(4)
        for q in range(4):
            reg.H(q)
        for a, b in sorted(edges):
            reg.CZ(a, b)
        draw_graph(ax, reg, f"{len(edges)} edges", positions=pos, labels="index")
    save(fig, "states/lc-class.png")


def loss_figure():
    """Probability of a logical measurement against the loss of each qubit."""
    reg = graphsim.GraphRegister(5)
    for v in range(5):
        reg.H(v)
    for v in range(5):
        reg.CZ(v, (v + 1) % 5)
    code = graphsim.GraphCode(reg, inputs=[0])
    pauli = graphsim.LossDecoder(code, "Z", method="enumerate")
    arbitrary = graphsim.LossDecoder(code, "arbitrary", method="enumerate")
    loss = np.linspace(0, 1, 201)
    eta = 1 - loss
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(
        100 * loss, 100 * (1 - eta), color=GREY, lw=1.5, ls="--", label="a bare qubit"
    )
    for dec, color, name in (
        (pauli, BLUE, "Pauli measurement"),
        (arbitrary, ORANGE, "arbitrary basis"),
    ):
        p = [dec.success_probability(float(e)) for e in eta]
        ax.plot(100 * loss, 100 * (1 - np.array(p)), color=color, lw=2, label=name)
        be = dec.break_even_loss()
        ax.scatter([100 * be], [100 * be], color=color, zorder=3)
        ax.annotate(
            f"{100 * be:.1f}%",
            (100 * be, 100 * be),
            textcoords="offset points",
            xytext=(-34, 8) if dec is arbitrary else (6, -12),
            color=color,
        )
    ax.set_xlabel("loss of each code qubit (%)")
    ax.set_ylabel("loss of the logical measurement (%)")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "loss-decoding/pentagon-break-even.png")


def pauli_error_figure():
    """The cube code with loss and Pauli errors, as in Fig. 6(b) and (d) of Bell et al."""
    edges = [(a, a ^ (1 << b)) for a in range(8) for b in range(3) if a < a ^ (1 << b)]
    cube = graphsim.GraphCode.from_edges(edges, 0)

    def fault(loss, lam):
        return graphsim.LossDecoder(
            cube, "Z", transmission=1 - loss, pauli=(lam,) * 3
        ).fault_probability()

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    lam = np.linspace(0, 0.06, 61)
    # The checks matter: the same code read out from its lightest logical operator alone (3 qubits).
    unchecked = 0.5 - 0.5 * (1 - 4 * lam) ** 3
    left.plot(100 * lam, 200 * lam, color=GREY, lw=1.5, ls="--", label="a bare qubit")
    left.plot(100 * lam, 100 * unchecked, color=ORANGE, lw=2, label="no checks")
    left.plot(
        100 * lam,
        [100 * fault(0, float(v)) for v in lam],
        color=BLUE,
        lw=2,
        label="corrected",
    )
    left.set_xlabel("Pauli error rate λ (%)")
    left.set_ylabel("wrong logical outcome (%)")
    left.set_title("Errors only", loc="left", fontsize=10)
    left.set_xlim(0, 6)
    left.set_ylim(0, 20)
    left.legend(frameon=False, loc="upper left")

    loss = np.linspace(0.005, 0.6, 60)
    lams = np.linspace(0, 0.1, 51)
    ratio = np.array(
        [
            [fault(float(p), float(v)) / (1 - (1 - p) * (1 - 2 * v)) for p in loss]
            for v in lams
        ]
    )
    cmap = LinearSegmentedColormap.from_list("ratio", [BLUE, "#f0f0f0", ORANGE])
    mesh = right.pcolormesh(
        100 * loss,
        100 * lams,
        ratio,
        cmap=cmap,
        norm=TwoSlopeNorm(1, 0, 1.5),
        shading="gouraud",
        rasterized=True,
    )
    lines = right.contour(
        100 * loss, 100 * lams, ratio, levels=[0.5, 0.75, 1], colors=INK, linewidths=1
    )
    right.clabel(lines, fmt="%g", fontsize=8)
    right.set_xlabel("loss of each code qubit (%)")
    right.set_ylabel("Pauli error rate λ (%)")
    right.set_title("Logical fault / bare-qubit fault", loc="left", fontsize=10)
    fig.colorbar(mesh, ax=right, ticks=[0, 0.5, 1, 1.5])
    fig.tight_layout()
    save(fig, "loss-decoding/cube-pauli-errors.png")


def concatenated_figure(edges, basis, bare, name, max_lam, max_fault, thresholds=()):
    """A code in one to four layers: loss, errors with average messages, errors with those of a shot.

    ``bare`` times the Pauli error rate is the error rate of a bare qubit.
    """
    unit = graphsim.GraphCode.from_edges(edges, 0)
    codes = [graphsim.ConcatenatedCode([unit] * k) for k in (1, 2, 3, 4)]
    # One hue, light to dark, as the layers add up.
    blues = ["#9cc6f5", "#5a9ee8", "#257de0", "#0f4a8c"]

    def decoder(code, loss, lam, messages):
        return graphsim.ConcatenatedDecoder(
            code, basis, transmission=1 - loss, pauli=(lam,) * 3, messages=messages
        )

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9))
    loss = np.linspace(0, 0.7, 71)
    lam = np.linspace(0, max_lam, 71)
    shot_lam = np.linspace(0.01, max_lam, round(200 * (max_lam - 0.01)) + 1)
    axes[0].plot(100 * loss, 100 * loss, color=GREY, lw=1.5, ls="--")
    for ax in axes[1:]:
        ax.plot(
            100 * lam,
            100 * bare * lam,
            color=GREY,
            lw=1.5,
            ls="--",
            label="a bare qubit",
        )
    for k, (code, color) in enumerate(zip(codes, blues, strict=True), start=1):
        label = f"{k} layer{'s' if k > 1 else ''}, {code.n:,} qubits"
        lost = [1 - decoder(code, p, 0, "average").success_probability() for p in loss]
        average = [decoder(code, 0, v, "average").fault_probability() for v in lam]
        # Single shots have no exact sum: 95% error bars.
        shots = 20_000 if k < 4 else 4_000
        rate = np.array(
            [
                (decoder(code, 0, v, "shot").sample_faults(shots, seed=k) > 0).mean()
                for v in shot_lam
            ]
        )
        bars = 1.96 * np.sqrt(rate * (1 - rate) / shots)
        axes[0].plot(100 * loss, 100 * np.array(lost), color=color, lw=2)
        axes[1].plot(100 * lam, 100 * np.array(average), color=color, lw=2)
        axes[2].errorbar(
            100 * shot_lam, 100 * rate, 100 * bars, color=color, lw=2, label=label
        )
    axes[0].set_xlabel("loss of each qubit (%)")
    axes[0].set_ylabel("lost logical outcome (%)")
    axes[0].set_title("Loss only", loc="left", fontsize=10)
    axes[0].set_xlim(0, 70)
    axes[0].set_ylim(0, 100)
    for ax, messages in zip(axes[1:], ("average", "shot"), strict=True):
        ax.set_xlabel("Pauli error rate λ (%)")
        ax.set_ylabel("wrong logical outcome (%)")
        ax.set_title(f"Errors only, messages='{messages}'", loc="left", fontsize=10)
        ax.set_xlim(0, 100 * max_lam)
        ax.set_ylim(0, max_fault)
    for ax, threshold in zip(axes[1:], thresholds, strict=False):
        ax.axvline(threshold, color=INK, lw=0.8, ls=":")
        ax.annotate(
            f"{threshold}%", (threshold, 40), textcoords="offset points", xytext=(4, 0)
        )
    axes[2].legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, f"loss-decoding/{name}-concatenated.png")


def concatenated_figures():
    """As in Fig. 7(c), (d), (h) and (i) of Bell et al., and with per-shot messages."""
    cube = [(a, a ^ (1 << b)) for a in range(8) for b in range(3) if a < a ^ (1 << b)]
    concatenated_figure(cube, "Z", 2, "cube", 0.07, 50, thresholds=(3.2, 5.4))
    decorated = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (4, 5), (2, 6)]
    concatenated_figure(decorated, "arbitrary", 3, "decorated-pentagon", 0.06, 70)


def methods_figure():
    """The three decoding methods on a five-qubit code, Pauli X measurement."""
    reg = graphsim.GraphRegister(6)
    for v in range(6):
        reg.H(v)
    for a, b in [
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 4),
        (1, 5),
        (2, 3),
        (2, 5),
        (3, 4),
        (3, 5),
    ]:
        reg.CZ(a, b)
    code = graphsim.GraphCode(reg, inputs=[0])
    loss = np.linspace(0.0, 0.5, 26)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for method, color, ls, label in (
        ("enumerate", BLUE, "-", "enumerate (the paper's ranking)"),
        ("greedy", ORANGE, "--", "greedy"),
        ("optimal", AQUA, ":", "optimal"),
    ):
        ys = []
        for p in loss:
            eta = float(1 - p)
            dec = graphsim.LossDecoder(
                code,
                "X",
                method=method,
                **({"transmission": eta} if method == "optimal" else {}),
            )
            ys.append(100 * (1 - dec.success_probability(eta)))
        ax.plot(100 * loss, ys, color=color, ls=ls, lw=2, label=label)
    ax.set_xlabel("loss of each code qubit (%)")
    ax.set_ylabel("loss of the logical X measurement (%)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "loss-decoding/methods.png")


def modes_figure():
    """One state in the three drawing modes."""
    circuit = graphsim.Circuit(
        "H 0 1 2 3 4 5\nCZ 0 1 1 2 2 3 3 4 4 5 5 0 1 4\n"
        "S 1\nH 2\nS 3\nSQRT_X 4\nS 5\nH 5\nCZ 0 3"
    )
    reg = circuit.simulate_shot(seed=0).register
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3))
    for ax, mode in zip(axes, ("vop", "stabilizer", "zx"), strict=True):
        draw_graph(ax, reg, f'mode="{mode}"', mode=mode)
    save(fig, "graphregister/draw-modes.png")


def noise_figure():
    """A Bell pair under X noise: detection rate against the error rate."""
    ps = np.linspace(0, 0.5, 26)
    rates = []
    for p in ps:
        c = graphsim.Circuit(
            f"H 0\nCX 0 1\nX_ERROR({p}) 1\nM 0 1\nDETECTOR rec[-1] rec[-2]"
        )
        rates.append(float(c.compile_detector_sampler(seed=1).sample(20_000).mean()))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(100 * ps, 100 * ps, color=GREY, ls="--", lw=1.5, label="the error rate")
    ax.plot(
        100 * ps,
        100 * np.array(rates),
        "o",
        color=BLUE,
        ms=4,
        label="detector rate, 20,000 shots",
    )
    ax.set_xlabel("X_ERROR probability (%)")
    ax.set_ylabel("detector fires (%)")
    ax.legend(frameon=False)
    save(fig, "circuit/bell-detector.png")


if __name__ == "__main__":
    measurement_figure()
    modes_figure()
    local_complement_figure()
    canonical_figure()
    code_figure()
    lc_class_figure()
    encoder_figure()
    loss_figure()
    pauli_error_figure()
    concatenated_figures()
    methods_figure()
    noise_figure()
