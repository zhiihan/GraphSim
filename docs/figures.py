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
from matplotlib.patches import FancyArrowPatch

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


def line(n):
    return [(1.6 * i, 0.0) for i in range(n)]


def circle(n, start=90):
    return [
        (
            math.cos(math.radians(start + 360 * i / n)),
            math.sin(math.radians(start + 360 * i / n)),
        )
        for i in range(n)
    ]


def draw_graph(ax, reg, pos, title, highlight=(), show_vop=True):
    """Draw a register's graph, with each qubit's VOP written beside its node."""
    adj = reg.adjacency_list()
    vops = reg.vop_list()
    for a, nbrs in enumerate(adj):
        for b in nbrs:
            if a < b:
                (x0, y0), (x1, y1) = pos[a], pos[b]
                # Bend an edge that would pass behind another vertex.
                blocked = any(
                    c not in (a, b)
                    and abs((x1 - x0) * (y0 - py) - (x0 - px) * (y1 - y0))
                    < 0.15 * math.hypot(x1 - x0, y1 - y0)
                    and min(x0, x1) <= px <= max(x0, x1)
                    for c, (px, py) in enumerate(pos)
                )
                ax.add_patch(
                    FancyArrowPatch(
                        (x0, y0),
                        (x1, y1),
                        arrowstyle="-",
                        connectionstyle="arc3,rad=-0.5" if blocked else "arc3,rad=0",
                        color=GREY,
                        lw=2,
                        zorder=1,
                    )
                )
    for v, (x, y) in enumerate(pos):
        face = ORANGE if v in highlight else BLUE
        ax.scatter([x], [y], s=520, color=face, zorder=2, edgecolor="white", lw=1.5)
        ax.text(x, y, str(v), color="white", ha="center", va="center", weight="bold")
        if show_vop:
            ax.text(x, y - 0.3, vops[v], color="#555555", ha="center", va="top", size=8)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    xs, ys = zip(*pos, strict=True)
    ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 1.1)


def cluster(n):
    reg = graphsim.GraphRegister(n)
    for q in range(n):
        reg.H(q)
    for q in range(n - 1):
        reg.CZ(q, q + 1)
    return reg


def measurement_figure():
    """A 5-qubit cluster state before and after measuring its middle qubit."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 1.8))
    pos = line(5)
    reg = cluster(5)
    draw_graph(axes[0], reg, pos, "cluster state")
    for ax, basis in zip(axes[1:], "ZYX", strict=True):
        r = reg.copy()
        r.measure(2, force=0, basis=basis)
        draw_graph(ax, r, pos, f"after measuring qubit 2 in {basis}", highlight=[2])
    save(fig, "graphregister/measurement.png")


def local_complementation_figure():
    """The same state drawn as two graphs: local complementation with VOPs."""
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    pos = [(0.0, 0.0), (0.0, 1.0), (-0.87, -0.5), (0.87, -0.5)]
    reg = graphsim.GraphRegister(4)
    for q in range(4):
        reg.H(q)
    for leaf in (1, 2, 3):
        reg.CZ(0, leaf)
    draw_graph(axes[0], reg, pos, "star graph")
    other = reg.copy()
    other.invert_neighborhood(0)
    draw_graph(axes[1], other, pos, "after invert_neighborhood(0)")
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
    pos = circle(4, 135)
    draw_graph(axes[0], reg, pos, "as simulated")
    draw_graph(axes[1], other, pos, "after invert_neighborhood(1)")
    draw_graph(axes[2], canon, pos, "canonical_form()")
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
    draw_graph(axes[0], reg, pos5, "[[5, 1, 3]]: input 5 joined to all", [5], False)
    pent = graphsim.GraphRegister(5)
    for v in range(5):
        pent.H(v)
    for v in range(5):
        pent.CZ(v, (v + 1) % 5)
    draw_graph(axes[1], pent, circle(5), "pentagon code: input 0", [0], False)
    save(fig, "graphcode/codes.png")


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
    local_complementation_figure()
    canonical_figure()
    code_figure()
    loss_figure()
    methods_figure()
    noise_figure()
