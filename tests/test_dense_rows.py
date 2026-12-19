"""Graphs large enough that some adjacency rows are bitsets and others hash sets.

A vertex's neighbor set is stored as a bitset once its degree reaches n/256
for n qubits, and as a hash set again below n/1024 (src/neighborset.h). In the
other tests n is small, so almost every row is a bitset. Here a few hubs are
dense and most vertices are sparse, and local complementations and
measurements move rows between the two forms.
"""

import random

import pytest
import stim
from test_compare_stim import assert_same_state

import graphsim


def hub_graph(n, hubs, hub_degree, sparse_edges, rng):
    """Edges for a sparse random graph plus a few high-degree hubs."""
    edges = set()
    for h in hubs:
        for w in rng.sample(range(n), hub_degree):
            if w != h:
                edges.add((min(h, w), max(h, w)))
    while len(edges) < len(hubs) * hub_degree + sparse_edges:
        a, b = rng.sample(range(n), 2)
        edges.add((min(a, b), max(a, b)))
    return edges


@pytest.mark.parametrize("seed", range(5))
def test_local_complementation_matches_reference(seed):
    rng = random.Random(seed)
    n = 3000
    gr = graphsim.GraphRegister(n)
    adj = [set() for _ in range(n)]
    for a, b in hub_graph(n, rng.sample(range(n), 6), 400, 3000, rng):
        gr.add_edge(a, b)
        adj[a].add(b)
        adj[b].add(a)

    def toggle(a, b):
        adj[a] ^= {b}
        adj[b] ^= {a}

    for step in range(60):
        r = rng.random()
        if r < 0.5:
            # Mostly about hubs and their neighbors, so the neighborhoods are big.
            v = rng.choice([u for u in range(n) if len(adj[u]) > 20] or [0])
            gr.local_complementation(v)
            nb = sorted(adj[v])
            for i, a in enumerate(nb):
                for b in nb[i + 1 :]:
                    toggle(a, b)
        elif r < 0.8:
            a, b = rng.sample(range(n), 2)
            gr.toggle_edge(a, b)
            toggle(a, b)
        else:
            # Strip a vertex, so its row shrinks back to a hash set.
            v = rng.randrange(n)
            for w in list(adj[v]):
                gr.del_edge(v, w)
                toggle(v, w)
        if step % 10 == 9:
            assert gr.adjacency_list() == adj


@pytest.mark.parametrize("seed", range(3))
def test_measurements_match_stim(seed):
    rng = random.Random(seed)
    n = 1500
    gr = graphsim.GraphRegister(n)
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for q in range(n):
        gr.H(q)
        sim.h(q)
    for a, b in hub_graph(n, rng.sample(range(n), 4), 300, 1500, rng):
        gr.CZ(a, b)
        sim.cz(a, b)

    for _ in range(80):
        r = rng.random()
        q = rng.randrange(n)
        if r < 0.3:
            gr.invert_neighborhood(q)  # same state, new graph
        elif r < 0.5:
            a, b = rng.sample(range(n), 2)
            gr.CZ(a, b)
            sim.cz(a, b)
        elif r < 0.6:
            gr.S(q)
            sim.s(q)
        else:
            basis = rng.choice("XYZ")
            expected = getattr(sim, f"peek_{basis.lower()}")(q)
            outcome = gr.measure(q, rng.choice([0, 1]), basis)
            if expected != 0:
                assert outcome == (expected == -1)
            getattr(sim, f"postselect_{basis.lower()}")(q, desired_value=bool(outcome))
    assert_same_state(gr, sim, n)
