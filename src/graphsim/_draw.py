"""Draw the graph of a register or a code with matplotlib.

The drawings follow the graphsim-wasm app: the same colors, the same layouts and
the same three modes (VOP colors, stabilizer graph, ZX diagram).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from graphsim._core import GraphCode, GraphRegister
from graphsim._layouts import layout as _layout
from graphsim._palette import THEMES, ZX_COLORS, text_color_on

# (hollow, loop, sign Z, sign flip of the neighbors X) of C = H^h S^l Z^z X^x, for
# the 16 VOPs that can be drawn directly: see stabilizerGraph.ts in graphsim-wasm.
_DECORATIONS = {
    "IA": (0, 0, 0, 0), "XA": (0, 0, 0, 1), "YA": (0, 0, 1, 1), "ZA": (0, 0, 1, 0),
    "IB": (0, 1, 1, 1), "XB": (0, 1, 1, 0), "YB": (0, 1, 0, 0), "ZB": (0, 1, 0, 1),
    "IC": (1, 0, 1, 1), "XC": (1, 0, 1, 0), "YC": (1, 0, 0, 0), "ZC": (1, 0, 0, 1),
    "IE": (1, 1, 1, 0), "XE": (1, 1, 1, 1), "YE": (1, 1, 0, 1), "ZE": (1, 1, 0, 0),
}  # fmt: skip

_NODE_RADIUS = 17 / 80  # the app draws nodes 34 px wide, a cell 80 px wide
_LOOP_RADIUS = 11 / 80
_SELECTION = "#f43f5e"
_PHASES = ["", "π/2", "π", "3π/2"]


def _stabilizer_graph(register: GraphRegister):
    """Hollow, loop and sign of every node, and the edges, of the stabilizer graph.

    A VOP with no drawing (D and F) is removed by local complementations with
    compensating Cliffords, which change the graph but not the state.
    """
    reg = register.copy()

    def undrawable(r):
        return [i for i, v in enumerate(r.vop_list()) if v not in _DECORATIONS]

    limit = 2 * len(reg) + 16
    for _ in range(limit):
        bad = undrawable(reg)
        if not bad:
            break
        for q in bad:
            if reg.vop_list()[q] not in _DECORATIONS:
                reg.invert_neighborhood(q)
    for _ in range(limit):
        bad = undrawable(reg)
        if not bad:
            break
        best, best_count = bad[0], math.inf
        for q in [bad[0], *sorted(reg.adjacency_list()[bad[0]])]:
            trial = reg.copy()
            trial.invert_neighborhood(q)
            count = len(undrawable(trial))
            if count < best_count:
                best, best_count = q, count
        reg.invert_neighborhood(best)
    if undrawable(reg):
        raise ValueError("could not find a stabilizer graph for this state")
    vops, adj = reg.vop_list(), reg.adjacency_list()
    nodes = [
        {"hollow": bool(_DECORATIONS[v][0]), "loop": bool(_DECORATIONS[v][1]), "negative": bool(_DECORATIONS[v][2])}
        for v in vops
    ]  # fmt: skip
    for j, v in enumerate(vops):
        if _DECORATIONS[v][3]:
            for k in adj[j]:
                nodes[k]["negative"] = not nodes[k]["negative"]
    return nodes, adj


def draw(
    graph: GraphRegister | GraphCode,
    ax: Any = None,
    *,
    mode: str = "vop",
    layout: str = "force",
    positions: Sequence[tuple[float, float]] | None = None,
    labels: str = "both",
    theme: str = "structure",
    mark: Iterable[int] = (),
    phases: bool = False,
) -> Any:
    """Draw the graph of a register, in the style of the graphsim-wasm app.

    ``graph`` is a :class:`GraphRegister`, or a :class:`GraphCode`, whose
    register is drawn with its input vertices marked. Needs matplotlib
    (``pip install "graphstatesim[extra]"``), which is imported only here.

    Args:
        graph: the register or code to draw.
        ax: matplotlib axes to draw on. By default a new figure, sized to the
            graph.
        mode: ``"vop"`` fills each node with the color of its vertex operator
            and writes the VOP's name. ``"stabilizer"`` draws the stabilizer
            graph of Elliott, Eastin and Caves: a solid or hollow node, a loop
            for S and a minus sign for Z. If a VOP has no such drawing, the
            graph is rewritten by local complementations, so its edges can
            differ from the stored graph's. ``"zx"`` reads the stabilizer graph
            as a ZX diagram: green Z spiders, red X spiders, blue Hadamard
            edges and the phases written out.
        layout: ``"force"``, ``"circle"``, ``"grid"``, ``"tree"`` or
            ``"rings"``. Ignored when ``positions`` is given.
        positions: one ``(x, y)`` per qubit, in cells (neighbors about 1 apart),
            with y pointing down.
        labels: ``"both"`` (the default: index, then VOP), ``"vop"``,
            ``"index"`` or ``"none"``. In the
            stabilizer and ZX modes the sign or phase is always shown.
        theme: ``"structure"`` (the logo's colors), ``"dark"`` or ``"mono"``.
        mark: qubits to ring in the selection color. A code's inputs are
            always marked.
        phases: in ``"stabilizer"`` mode, write loops and signs as phases
            (π/2, π, 3π/2). ``"zx"`` always does.

    Returns the axes.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, FancyArrowPatch
    except ImportError as error:
        raise ImportError(
            'graphsim.draw needs matplotlib: pip install "graphstatesim[extra]"'
        ) from error

    if mode not in ("vop", "stabilizer", "zx"):
        raise ValueError(f"mode must be 'vop', 'stabilizer' or 'zx', not {mode!r}")
    if labels not in ("vop", "index", "both", "none"):
        raise ValueError(
            f"labels must be 'vop', 'index', 'both' or 'none', not {labels!r}"
        )
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}, not {theme!r}")
    colors = THEMES[theme]

    marked = set(mark)
    if isinstance(graph, GraphCode):
        marked |= set(graph.inputs)
        graph = graph.register
    n = len(graph)
    vops = graph.vop_list()
    if mode == "vop":
        adjacency = graph.adjacency_list()
        nodes = [{} for _ in range(n)]
    else:
        nodes, adjacency = _stabilizer_graph(graph)
    zx = mode == "zx"
    show_phases = zx or phases

    pos = list(positions) if positions is not None else _layout(layout, adjacency)
    if len(pos) != n:
        raise ValueError(f"expected {n} positions, got {len(pos)}")
    xs = [p[0] for p in pos] or [0.0]
    ys = [p[1] for p in pos] or [0.0]
    if ax is None:
        width = max(1.6, 0.9 * (max(xs) - min(xs) + 1.6))
        height = max(1.2, 0.9 * (max(ys) - min(ys) + 1.8))
        fig, ax = plt.subplots(figsize=(width, height))
        fig.patch.set_facecolor(colors.background)

    edge_color = ZX_COLORS["edge"] if zx else colors.edge
    for a, neighbors in enumerate(adjacency):
        for b in sorted(neighbors):
            if a >= b:
                continue
            (x0, y0), (x1, y1) = pos[a], pos[b]
            length = math.hypot(x1 - x0, y1 - y0)
            # Bend an edge that would pass behind another node.
            blocked = any(
                c not in (a, b)
                and abs((x1 - x0) * (y0 - py) - (x0 - px) * (y1 - y0)) < 0.15 * length
                and min(x0, x1) - 0.15 <= px <= max(x0, x1) + 0.15
                and min(y0, y1) - 0.15 <= py <= max(y0, y1) + 0.15
                for c, (px, py) in enumerate(pos)
            )
            # In the ZX diagram, an edge between a green and a red spider is a plain wire.
            plain = zx and nodes[a]["hollow"] != nodes[b]["hollow"]
            ax.add_patch(
                FancyArrowPatch(
                    (x0, y0),
                    (x1, y1),
                    arrowstyle="-",
                    connectionstyle="arc3,rad=0.4" if blocked else "arc3,rad=0",
                    color=colors.border if plain else edge_color,
                    lw=1.9,
                    zorder=1,
                )
            )

    for v, (x, y) in enumerate(pos):
        info = nodes[v]
        if mode == "vop":
            fill = colors.vop[vops[v]]
        elif zx:
            fill = ZX_COLORS["x"] if info["hollow"] else ZX_COLORS["z"]
        else:
            fill = colors.vop["YC" if info["hollow"] else "IA"]
        ring = v in marked
        ax.add_patch(
            Circle(
                (x, y),
                _NODE_RADIUS,
                facecolor=fill,
                edgecolor=_SELECTION if ring else colors.border,
                linewidth=3 if ring else 1.5,
                zorder=2,
            )
        )
        if mode != "vop" and info["loop"] and not show_phases:
            ax.add_patch(
                Circle(
                    (x, y - _NODE_RADIUS - 7 / 80),
                    _LOOP_RADIUS,
                    fill=False,
                    edgecolor=edge_color,
                    linewidth=1.9,
                    zorder=1,
                )
            )
        index = str(v) if labels in ("index", "both") else ""
        if mode == "vop":
            text = {
                "vop": vops[v],
                "index": index,
                "both": f"{v}\n{vops[v]}",
                "none": "",
            }[labels]
        else:
            quarters = (2 if info["negative"] else 0) + (1 if info["loop"] else 0)
            sign = (
                _PHASES[quarters]
                if show_phases
                else ("\u2212" if info["negative"] else "")
            )
            text = "\n".join(t for t in (index, sign) if t)
        if text:
            ax.text(
                x,
                y,
                text,
                color=text_color_on(fill),
                ha="center",
                va="center",
                size=7.5,
                family="monospace",
                zorder=3,
                linespacing=1.0,
            )

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(max(ys) + 0.6, min(ys) - 0.8)  # y points down, as in the app
    return ax
