"""Graph layouts, ported from the graphsim-wasm app (``src/app/layouts.ts``).

Positions are in cells: neighbors sit about one unit apart, y points down. They
only depend on the adjacency list, so they are the same on every machine.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

LAYOUT_NAMES = ("force", "circle", "grid", "tree", "rings")

Position = tuple[float, float]


def layout(name: str, adj: list[set[int]]) -> list[Position]:
    """Positions for every vertex, centered on the origin."""
    n = len(adj)
    if n == 0:
        return []
    if name == "circle":
        pos = _circle(n)
    elif name == "grid":
        pos = _grid(n)
    elif name in ("force", "tree", "rings"):
        one = {"force": _force, "tree": _tree, "rings": _rings}[name]
        pos = _pack([(c, one(c, adj)) for c in _components(adj)], n)
    else:
        raise ValueError(f"layout must be one of {LAYOUT_NAMES}, not {name!r}")
    return _center(pos)


def _polar(r: float, a: float) -> Position:
    return (r * math.cos(a), r * math.sin(a))


def _circle(n: int) -> list[Position]:
    if n == 1:
        return [(0.0, 0.0)]
    r = max(0.5, n / (2 * math.pi))
    return [_polar(r, 2 * math.pi * i / n - math.pi / 2) for i in range(n)]


def _grid(n: int) -> list[Position]:
    cols = math.ceil(math.sqrt(n))
    return [(float(i % cols), float(i // cols)) for i in range(n)]


def _components(adj):
    seen = [False] * len(adj)
    out = []
    for s in range(len(adj)):
        if seen[s]:
            continue
        seen[s] = True
        comp = [s]
        for u in comp:
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    comp.append(v)
        out.append(sorted(comp))
    return out


def _bfs(s, adj):
    d = [math.inf] * len(adj)
    d[s] = 0
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if d[v] == math.inf:
                d[v] = d[u] + 1
                queue.append(v)
    return d


def _center_of(nodes, adj):
    best, best_ecc = nodes[0], math.inf
    for u in nodes:
        d = _bfs(u, adj)
        ecc = max(d[v] for v in nodes)
        if ecc < best_ecc or (ecc == best_ecc and len(adj[u]) > len(adj[best])):
            best, best_ecc = u, ecc
    return best


def _spanning_tree(root, adj):
    children = {root: []}
    order = [root]
    for u in order:
        for v in sorted(adj[u]):
            if v not in children:
                children[v] = []
                children[u].append(v)
                order.append(v)
    return children


def _tree(nodes, adj):
    root = _center_of(nodes, adj)
    children = _spanning_tree(root, adj)
    at = {}
    next_leaf = [0]

    def place(u, depth):
        kids = children[u]
        if not kids:
            x = float(next_leaf[0])
            next_leaf[0] += 1
        else:
            xs = [place(k, depth + 1) for k in kids]
            x = (xs[0] + xs[-1]) / 2
        at[u] = (x, float(depth))
        return x

    place(root, 0)
    return [at[u] for u in nodes]


def _rings(nodes, adj):
    root = _center_of(nodes, adj)
    children = _spanning_tree(root, adj)
    leaves, depth_of = {}, {}

    def count(u, depth):
        depth_of[u] = depth
        kids = children[u]
        leaves[u] = sum(count(k, depth + 1) for k in kids) if kids else 1
        return leaves[u]

    total = count(root, 0)
    max_depth = max(depth_of.values())
    step = max(1.0, total / (2 * math.pi * max(max_depth, 1)))
    at = {root: (0.0, 0.0)}

    def place(u, start, end):
        a = start
        for k in children[u]:
            span = (end - start) * leaves[k] / leaves[u]
            at[k] = _polar(step * depth_of[k], a + span / 2)
            place(k, a, a + span)
            a += span

    place(root, -math.pi / 2, 3 * math.pi / 2)
    return [at[u] for u in nodes]


def _mds_start(D):
    """Classical MDS in two dimensions, from the top two eigenvectors."""
    m = len(D)
    B = -0.5 * D * D
    B = B - B.mean(axis=1, keepdims=True) - B.mean(axis=0, keepdims=True) + B.mean()
    vecs, vals = [], []
    for k in range(2):
        v = np.sin(1 + np.arange(m) * (k + 1.618))
        lam = 0.0
        for _ in range(200):
            for u in vecs:
                v = v - (u @ v) * u
            w = B @ v
            norm = float(np.linalg.norm(w)) or 1.0
            lam = norm
            v = w / norm
        vecs.append(v)
        vals.append(lam)
    s = [math.sqrt(max(x, 0.0)) for x in vals]
    X = np.stack([vecs[0] * s[0], vecs[1] * s[1] + 1e-3 * np.sin(np.arange(m))], axis=1)
    return X


def _force(nodes, adj):
    """Stress majorization: distances close to the hop distances."""
    m = len(nodes)
    if m == 1:
        return [(0.0, 0.0)]
    if m == 2:
        return [(0.0, 0.0), (1.0, 0.0)]
    index = {u: i for i, u in enumerate(nodes)}
    D = np.array([[_bfs(u, adj)[v] for v in nodes] for u in nodes], dtype=float)
    X = _mds_start(D)
    iu = np.triu_indices(m, 1)
    e = np.linalg.norm(X[iu[0]] - X[iu[1]], axis=1)
    d = D[iu]
    num, den = np.sum(e / d), np.sum(e * e / (d * d))
    X = X * (num / den if den > 0 else 1.0)
    with np.errstate(divide="ignore"):
        W = 1.0 / (D * D)
    np.fill_diagonal(W, 0.0)
    for _ in range(300):
        moved = 0.0
        for i in range(m):
            diff = X[i] - X
            e = np.linalg.norm(diff, axis=1)
            e[e == 0] = 1e-9
            e[i] = 1.0
            Dd = D[i].copy()
            Dd[i] = 0.0
            terms = W[i][:, None] * (X + Dd[:, None] * diff / e[:, None])
            new = terms.sum(axis=0) / W[i].sum()
            moved = max(moved, float(np.abs(new - X[i]).max()))
            X[i] = new
        if moved < 1e-4:
            break
    total, count = 0.0, 0
    for u in nodes:
        for v in adj[u]:
            j = index[v]
            if j > index[u]:
                total += float(np.linalg.norm(X[index[u]] - X[j]))
                count += 1
    k = count / total if count else 1.0
    return [(float(x * k), float(y * k)) for x, y in X]


def _pack(parts, n):
    boxes = []
    for nodes, pos in parts:
        xs, ys = [p[0] for p in pos], [p[1] for p in pos]
        boxes.append(
            (nodes, pos, min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        )
    area = sum((b[4] + 1) * (b[5] + 1) for b in boxes)
    row_width = max([math.sqrt(area)] + [b[4] + 1 for b in boxes])
    out: list[Position] = [(0.0, 0.0)] * n
    x = y = row_h = 0.0
    for nodes, pos, min_x, min_y, w, h in sorted(
        boxes, key=lambda b: (-len(b[0]), b[0][0])
    ):
        if x > 0 and x + w > row_width:
            x, y, row_h = 0.0, y + row_h + 1, 0.0
        for u, p in zip(nodes, pos, strict=True):
            out[u] = (x + p[0] - min_x, y + p[1] - min_y)
        x += w + 1
        row_h = max(row_h, h)
    return out


def _center(pos):
    xs, ys = [p[0] for p in pos], [p[1] for p in pos]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return [(p[0] - cx, p[1] - cy) for p in pos]
