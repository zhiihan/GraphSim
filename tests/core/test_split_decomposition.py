"""GraphRegister.split_decomposition: the tree of cliques, stars and prime graphs.

Checked here, for both algorithms:

* the strong splits against a search over every cut, on every graph of up to 5
  qubits and on random larger ones;
* the pieces: each has the kind it claims, no two neighbors could be merged,
  and joining them again gives the graph;
* that the two algorithms give the same result, also on large graphs;
* that local complementation keeps the splits;
* graphs whose decomposition is known.
"""

import itertools
import random

import pytest

import graphsim

METHODS = ["incremental", "edge_tests"]


def register(n, edges):
    reg = graphsim.GraphRegister(n)
    for v in range(n):
        reg.H(v)
    for a, b in edges:
        reg.add_edge(a, b)
    return reg


def random_edges(rng, n, p):
    return [e for e in itertools.combinations(range(n), 2) if rng.random() < p]


def grown_edges(rng, n, other=0.1):
    """Leaves and twins, which make splits, and now and then any vertex."""
    adj = [set()]
    for v in range(1, n):
        u, kind = rng.randrange(v), rng.random()
        if kind < other:
            new = set(rng.sample(range(v), rng.randint(1, min(v, 6))))
        else:
            new = rng.choice([{u}, adj[u] or {u}, adj[u] | {u}])
        new = set(new)
        for w in new:
            adj[w].add(v)
        adj.append(new)
    names = rng.sample(range(n), n)
    return [(names[a], names[b]) for a in range(n) for b in adj[a] if a < b]


def components(adj):
    left, out = set(range(len(adj))), []
    while left:
        todo = [min(left)]
        found = set(todo)
        while todo:
            new = adj[todo.pop()] - found
            found |= new
            todo += new
        left -= found
        out.append(found)
    return out


def splits_by_search(adj, vertices):
    """Every split of a connected graph, as the side without the first vertex."""
    rest = sorted(vertices)[1:]
    out = []
    for size in range(2, len(rest)):
        for side in map(set, itertools.combinations(rest, size)):
            across = {frozenset(adj[v] - side) for v in side}
            if len(across - {frozenset()}) == 1:
                out.append(side)
    return out


def strong_splits_by_search(adj):
    out = []
    for vertices in components(adj):
        splits = splits_by_search(adj, vertices)
        # No side holds the first vertex, so two splits cross exactly when their
        # sides overlap and neither holds the other.
        for a in splits:
            if all(not a & b or a <= b or b <= a for b in splits):
                out.append(frozenset([frozenset(a), frozenset(vertices - a)]))
    return set(out)


def full_splits(d, adj):
    comp = {v: c for c in components(adj) for v in c}
    return [frozenset([frozenset(s), frozenset(comp[min(s)] - s)]) for s in d.splits()]


def kinds(d):
    return sorted(s.kind for s in d.nodes)


def as_tuple(d):
    nodes = [(s.kind, s.vertices, s.center, s.edges) for s in d.nodes]
    return nodes, d.marker_pairs


def check(reg, search):
    """Check both methods on a register, and return the decomposition."""
    n, adj = len(reg), reg.adjacency_list()
    d, other = (reg.split_decomposition(m) for m in METHODS)
    assert as_tuple(d) == as_tuple(other)
    assert d.splits() == other.splits()
    assert d.num_qubits == n
    assert d.recompose().adjacency_list() == adj
    assert d.recompose().vop_list() == ["IA"] * n

    # Every qubit and every marker is in one node.
    everything = sorted(v for s in d.nodes for v in s.vertices)
    assert everything == list(range(n + 2 * len(d.marker_pairs)))
    owner = {v: s for s in d.nodes for v in s.vertices}
    for s in d.nodes:
        k, degree = len(s.vertices), dict.fromkeys(s.vertices, 0)
        assert s.vertices == sorted(s.vertices)
        for v in itertools.chain(*s.edges):
            degree[v] += 1
        degrees = sorted(degree.values())
        if s.kind == "single":
            assert k == 1
        elif s.kind == "clique":
            assert k >= 2 and degrees == [k - 1] * k
        elif s.kind == "star":
            assert k >= 3 and degrees == [1] * (k - 1) + [k - 1]
            assert degree[s.center] == k - 1
        else:
            assert s.kind == "prime" and k >= 5
            if search:
                local = [set(x) for x in s.register().adjacency_list()]
                assert not splits_by_search(local, range(k))
        assert (s.center is not None) == (s.kind == "star")
    for a, b in d.marker_pairs:
        s, t = owner[a], owner[b]
        assert not s.kind == t.kind == "clique"
        if s.kind == t.kind == "star":
            assert (s.center == a) == (t.center == b)
    assert d.is_distance_hereditary == all(s.kind != "prime" for s in d.nodes)

    assert d.is_prime == (kinds(d) == ["prime"])

    if search:
        assert d.is_prime == (
            n >= 5 and len(components(adj)) == 1 and not splits_by_search(adj, range(n))
        )
        found = full_splits(d, adj)
        assert len(found) == len(set(found))
        assert set(found) == strong_splits_by_search(adj)
    return d


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_every_small_graph(n):
    pairs = list(itertools.combinations(range(n), 2))
    for mask in range(1 << len(pairs)):
        check(register(n, [p for i, p in enumerate(pairs) if mask >> i & 1]), True)


@pytest.mark.parametrize("n", [6, 7, 8, 9, 10])
def test_random_graphs_match_the_search(n):
    rng = random.Random(n)
    for _ in range(60):
        check(register(n, random_edges(rng, n, rng.choice([0.2, 0.35, 0.6]))), True)
        check(register(n, grown_edges(rng, n, rng.choice([0, 0.2, 0.4]))), True)


@pytest.mark.parametrize("n", [15, 40, 100, 300])
def test_methods_agree_on_larger_graphs(n):
    rng = random.Random(n)
    for _ in range(3000 // n):
        check(register(n, grown_edges(rng, n, rng.choice([0, 0.02, 0.1, 0.4]))), False)
        check(register(n, random_edges(rng, n, rng.choice([1, 2, 4]) / n)), False)


def test_local_complementation_keeps_the_splits():
    rng = random.Random(1)
    changed = 0
    for _ in range(100):
        n = rng.randint(4, 30)
        reg = register(n, grown_edges(rng, n))
        before = reg.split_decomposition()
        for _ in range(10):
            reg.local_complement(rng.randrange(n))
        after = reg.split_decomposition()
        assert before.splits() == after.splits()
        assert [s.vertices for s in before.nodes] == [s.vertices for s in after.nodes]
        assert before.is_distance_hereditary == after.is_distance_hereditary
        changed += [s.kind for s in before.nodes] != [s.kind for s in after.nodes]
    assert changed  # cliques turn into stars and back


@pytest.mark.parametrize("method", METHODS)
def test_known_graphs(method):
    def decompose(n, edges):
        return register(n, edges).split_decomposition(method)

    # The two graphs of a GHZ state have nothing to cut.
    star = decompose(6, [(2, v) for v in range(6) if v != 2])
    assert [(s.kind, s.vertices, s.center) for s in star.nodes] == [
        ("star", [0, 1, 2, 3, 4, 5], 2)
    ]
    assert kinds(decompose(6, itertools.combinations(range(6), 2))) == ["clique"]
    assert star.splits() == [] and star.marker_pairs == []

    line = decompose(6, [(v, v + 1) for v in range(5)])
    assert kinds(line) == ["star"] * 4
    assert line.splits() == [{0, 1}, {0, 1, 2}, {4, 5}]

    # Rings of 5 or more are prime, and a square is two pairs of twins.
    ring = decompose(7, [(v, (v + 1) % 7) for v in range(7)])
    assert kinds(ring) == ["prime"] and not ring.is_distance_hereditary
    assert ring.nodes[0].vertices == list(range(7))
    assert ring.is_prime
    # Two rings joined by an edge: no leaf and no twins, but the edge is a split.
    five = [(v, (v + 1) % 5) for v in range(5)]
    joined = decompose(10, [*five, *((a + 5, b + 5) for a, b in five), (0, 5)])
    assert not joined.is_prime and {0, 1, 2, 3, 4} in joined.splits()
    square = decompose(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert kinds(square) == ["star", "star"] and square.splits() == [{0, 2}]

    # Complete multipartite: a clique with a star for each group of twins.
    group = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    pairs = itertools.combinations(range(9), 2)
    multi = decompose(9, [(a, b) for a, b in pairs if group[a] != group[b]])
    assert kinds(multi) == ["clique", "star", "star", "star"]
    assert sorted(map(sorted, multi.splits())) == [[0, 1, 2], [3, 4], [5, 6, 7, 8]]

    # Isolated qubits and pairs.
    parts = decompose(4, [(1, 3)])
    assert [(s.kind, s.vertices) for s in parts.nodes] == [
        ("single", [0]),
        ("clique", [1, 3]),
        ("single", [2]),
    ]
    assert decompose(0, []).nodes == []


def test_vops_are_ignored_and_the_register_is_unchanged():
    reg = register(5, [(v, v + 1) for v in range(4)])
    expected = as_tuple(reg.split_decomposition())
    reg.S(1)
    reg.H(3)
    vops, adj = reg.vop_list(), reg.adjacency_list()
    assert as_tuple(reg.split_decomposition()) == expected
    assert (reg.vop_list(), reg.adjacency_list()) == (vops, adj)


def test_node_register():
    ring = register(5, [(v, (v + 1) % 5) for v in range(5)])
    ring.add_edge(5, 0)  # a leaf: a star on 0, 5 and a marker
    d = ring.split_decomposition()
    assert [s.kind for s in d.nodes] == ["star", "prime"]
    prime = d.nodes[1]
    local = prime.register()
    assert local.vop_list() == ["IA"] * 5
    edges = {(a, b) for a, near in enumerate(local.adjacency_list()) for b in near}
    assert {(prime.vertices[a], prime.vertices[b]) for a, b in edges if a < b} == set(
        prime.edges
    )


def test_fusing_the_pieces_gives_the_state():
    """CZ and two X measurements on each marker pair join the pieces."""
    rng = random.Random(2)
    for seed in range(40):
        n = rng.randint(4, 12)
        reg = register(n, grown_edges(rng, n))
        d = reg.split_decomposition()
        pieces = graphsim.GraphRegister(n + 2 * len(d.marker_pairs), seed=seed)
        for v in range(len(pieces)):
            pieces.H(v)
        for a, b in [e for s in d.nodes for e in s.edges] + d.marker_pairs:
            pieces.CZ(a, b)
        for v in range(n, len(pieces)):
            pieces.measure(v, "X")
        left = {s[1 : n + 1] for s in pieces.canonical_stabilizers()} - {"I" * n}
        assert left == {s[1:] for s in reg.canonical_stabilizers()}  # up to signs


def test_unknown_method():
    with pytest.raises(ValueError, match="method must be"):
        graphsim.GraphRegister(2).split_decomposition("fast")
