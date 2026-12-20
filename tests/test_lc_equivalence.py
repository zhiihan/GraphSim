"""GraphRegister.lc_equivalent, lc_operation and lc_sequence (Bouchet's test).

Checked here:

* for up to 4 qubits, every pair of graphs, against the orbits under local
  complementation (two graph states are LC equivalent exactly when one graph
  is reached from the other by local complementations);
* for 5 to 7 qubits, random pairs against those orbits;
* the local Cliffords returned really turn one state into the other, also with
  arbitrary VOPs on both registers;
* larger registers related by random local operations are recognized;
* lc_sequence's local complementations really give the other graph.
"""

import itertools
import random

import pytest

import graphsim


def register(n, edges, vops=None):
    reg = graphsim.GraphRegister(n)
    for v in range(n):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    for v, ops in (vops or {}).items():
        for op in ops:
            getattr(reg, op)(v)
    return reg


def all_graphs(n):
    pairs = list(itertools.combinations(range(n), 2))
    return [
        frozenset(frozenset(p) for i, p in enumerate(pairs) if mask >> i & 1)
        for mask in range(1 << len(pairs))
    ]


def complement_at(graph, v, n):
    nbrs = [u for u in range(n) if frozenset((u, v)) in graph]
    out = set(graph)
    for a, b in itertools.combinations(nbrs, 2):
        out ^= {frozenset((a, b))}
    return frozenset(out)


def orbit_labels(graphs, n):
    """A class number for each graph: equal exactly on one orbit."""
    label = {}
    for g in graphs:
        if g in label:
            continue
        cls = len(set(label.values()))
        stack = [g]
        label[g] = cls
        while stack:
            h = stack.pop()
            for v in range(n):
                k = complement_at(h, v, n)
                if k not in label:
                    label[k] = cls
                    stack.append(k)
    return label


def random_vops(rng, n):
    return {v: [rng.choice("HSXZ") for _ in range(4)] for v in range(n)}


def apply(reg, ops):
    out = reg.copy()
    for v, op in enumerate(ops):
        out.VOP(v, op)
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_every_pair_matches_the_orbits(n):
    graphs = all_graphs(n)
    label = orbit_labels(graphs, n)
    regs = [register(n, [tuple(e) for e in g]) for g in graphs]
    for i, j in itertools.product(range(len(graphs)), repeat=2):
        assert regs[i].lc_equivalent(regs[j]) == (label[graphs[i]] == label[graphs[j]])


@pytest.mark.parametrize("n", [5, 6, 7])
def test_random_pairs_match_the_orbits(n):
    rng = random.Random(n)
    pairs = list(itertools.combinations(range(n), 2))
    for _ in range(150):
        g = frozenset(frozenset(p) for p in pairs if rng.random() < 0.5)
        if rng.random() < 0.5:  # an equivalent partner
            h = g
            for _ in range(rng.randrange(1, 8)):
                h = complement_at(h, rng.randrange(n), n)
            expected = True
        else:
            h = frozenset(frozenset(p) for p in pairs if rng.random() < 0.5)
            expected = h in orbit_labels([g], n)
        a = register(n, [tuple(e) for e in g], random_vops(rng, n))
        b = register(n, [tuple(e) for e in h], random_vops(rng, n))
        ops = a.lc_operation(b)
        assert (ops is not None) == expected
        assert a.lc_equivalent(b) == expected
        if ops is not None:
            assert len(ops) == n
            assert apply(a, ops).canonical_key() == b.canonical_key()


def test_known_cases():
    star = register(3, [(0, 1), (0, 2)])
    triangle = register(3, [(0, 1), (0, 2), (1, 2)])
    edge_and_point = register(3, [(0, 1)])
    assert star.lc_equivalent(triangle)
    assert not star.lc_equivalent(edge_and_point)
    # Labels are kept: an edge on other qubits is not equivalent.
    assert not register(3, [(0, 1)]).lc_equivalent(register(3, [(1, 2)]))
    assert not star.lc_equivalent(register(4, [(0, 1), (0, 2)]))
    assert graphsim.GraphRegister(0).lc_operation(graphsim.GraphRegister(0)) == []
    # Every state is equivalent to itself.
    ring = register(5, [(i, (i + 1) % 5) for i in range(5)])
    assert ring.lc_equivalent(ring)


def test_large_register_after_random_local_operations():
    rng = random.Random(3)
    n = 20
    a = register(
        n, [p for p in itertools.combinations(range(n), 2) if rng.random() < 0.2]
    )
    b = a.copy()
    for _ in range(40):
        b.local_complementation(rng.randrange(n))
        getattr(b, rng.choice("HSXZ"))(rng.randrange(n))
    ops = a.lc_operation(b)
    assert ops is not None
    assert apply(a, ops).canonical_key() == b.canonical_key()
    c = b.copy()
    c.toggle_edge(0, 1)  # not a local operation
    assert not a.lc_equivalent(c)


def edges_of(reg):
    adj = reg.adjacency_list()
    n = len(adj)
    return frozenset(frozenset((a, b)) for a in range(n) for b in adj[a] if a < b)


def follow(reg, seq, keep_state):
    out = reg.copy()
    for v in seq:
        if keep_state:
            out.invert_neighborhood(v)
        else:
            out.local_complementation(v)
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_lc_sequence_every_pair(n):
    graphs = all_graphs(n)
    label = orbit_labels(graphs, n)
    regs = [register(n, [tuple(e) for e in g]) for g in graphs]
    for i, j in itertools.product(range(len(graphs)), repeat=2):
        seq = regs[i].lc_sequence(regs[j])
        if label[graphs[i]] != label[graphs[j]]:
            assert seq is None
            continue
        assert seq is not None and len(seq) <= 2 * n
        assert edges_of(follow(regs[i], seq, False)) == graphs[j]


@pytest.mark.parametrize("n", [5, 6, 7, 12, 30])
def test_lc_sequence_random(n):
    rng = random.Random(100 + n)
    pairs = list(itertools.combinations(range(n), 2))
    for _ in range(40 if n < 20 else 10):
        g = frozenset(frozenset(p) for p in pairs if rng.random() < 0.4)
        h = g
        for _ in range(rng.randrange(1, 3 * n)):
            h = complement_at(h, rng.randrange(n), n)
        a = register(n, [tuple(e) for e in g], random_vops(rng, n))
        b = register(n, [tuple(e) for e in h], random_vops(rng, n))
        seq = a.lc_sequence(b)
        assert seq is not None and len(seq) <= 2 * n
        assert edges_of(follow(a, seq, False)) == h
        # invert_neighborhood keeps the state; the rest is local Cliffords.
        kept = follow(a, seq, True)
        assert kept.canonical_key() == a.canonical_key()
        assert edges_of(kept) == h
        ops = kept.lc_operation(b)
        assert apply(kept, ops).canonical_key() == b.canonical_key()


def test_lc_sequence_known_cases():
    star = register(3, [(0, 1), (0, 2)])
    triangle = register(3, [(0, 1), (0, 2), (1, 2)])
    assert star.lc_sequence(triangle) == [0]
    assert star.lc_sequence(star) == []
    # Equal graphs need no steps, also with different VOPs and many qubits.
    rng = random.Random(5)
    n = 40
    edges = [p for p in itertools.combinations(range(n), 2) if rng.random() < 0.3]
    big = register(n, edges)
    assert big.lc_sequence(register(n, edges, random_vops(rng, n))) == []
    assert star.lc_sequence(register(3, [(0, 1)])) is None
    assert star.lc_sequence(register(4, [(0, 1), (0, 2)])) is None
