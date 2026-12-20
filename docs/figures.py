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
    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
    reg = cluster(5)
    pos = [(i, 0.0) for i in range(5)]
    draw_graph(axes[0, 0], reg, "cluster state", positions=pos)
    for ax, basis in zip(axes.flat[1:], "ZYX", strict=True):
        r = reg.copy()
        r.measure(2, force=0, basis=basis)
        draw_graph(
            ax, r, f"after measuring qubit 2 in {basis}", positions=pos, mark=[2]
        )
    save(fig, "graphregister/measurement.png")


def local_complementation_figure():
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
    other.invert_neighborhood(0)
    draw_graph(axes[1], other, "after invert_neighborhood(0)", positions=pos)
    assert reg.canonical_key() == other.canonical_key()
    save(fig, "graphregister/local-complementation.png")


def canonical_figure():
    """Two registers in the same state, and the canonical form they share."""
    circuit = graphsim.Circuit("H 0 1 2 3\nCZ 0 1 1 2 2 3\nS 1\nH 1\nCZ 1 3\nH 2")
    reg = circuit.simulate_shot(seed=0).register
    canon = reg.canonical_form()
    other = reg.copy()
    other.invert_neighborhood(1)
    assert other.canonical_key() == reg.canonical_key()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    pos = circle(4, start=-135)
    draw_graph(axes[0], reg, "as simulated", positions=pos)
    draw_graph(axes[1], other, "after invert_neighborhood(1)", positions=pos)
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


def quantikz(rows):
    """The LaTeX (quantikz package) of the same rows. Cells are in math mode."""
    out = []
    for row in rows:
        cells = []
        for cell in row:
            if cell == "qw":
                cells.append(r"\qw")
            elif cell == "cw":
                cells.append(r"\cw")
            elif cell[0] == "lstick":
                cells.append(rf"\lstick{{{cell[1].strip('$')}}}")
            elif cell[0] == "gate":
                cells.append(rf"\gate{{{cell[1].strip('$')}}}")
            elif cell[0] == "ctrl":
                cells.append(rf"\ctrl{{{cell[1]}}}")
            elif cell[0] == "control":
                cells.append(r"\control{}")
            elif cell[0] == "meter":
                cells.append(rf"\meter{{{cell[1]}}}")
        out.append(" & ".join(cells))
    return "\\begin{quantikz}\n" + " \\\\\n".join(out) + "\n\\end{quantikz}"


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
    print(quantikz(rows))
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
    pauli = graphsim.LossDecoder(code, "Z")
    arbitrary = graphsim.LossDecoder(code, "arbitrary")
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
        ("register", ORANGE, "--", "register"),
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
    local_complementation_figure()
    canonical_figure()
    code_figure()
    lc_class_figure()
    encoder_figure()
    loss_figure()
    methods_figure()
    noise_figure()
