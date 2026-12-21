"""The stored graph must not depend on hash-set order.

When GraphSim has to pick a neighbor (X measurements, CZ gates), it picks the
lowest-numbered one. It used to take the first one in a hash set, and that
order differs between C++ standard libraries, so the Linux, macOS, Windows and
WebAssembly builds could store different (equivalent) graphs. Graph edits such
as toggle_edge or local_complement then gave different states.

On one machine, hash-set order still depends on the order elements were
inserted and on how many buckets the set has. So: build the same graph state
in different orders, with differently sized sets, run the same circuit, and
require the same graph and vertex operators. wasm/test.mjs checks the
WebAssembly build the same way.
"""

from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import apply, circuits

import graphsim


def graph_state(n, edges, pad):
    """|+>^n with a CZ on each edge, in order.

    Each vertex in pad first gets an edge to every other vertex, added and
    removed again: this grows its neighbor set's bucket count, which changes
    its iteration order without changing its contents.
    """
    gr = graphsim.GraphRegister(n)
    for q in range(n):
        gr.H(q)
    for v in pad:
        for w in range(n):
            if w != v:
                gr.toggle_edge(v, w)
                gr.toggle_edge(v, w)
    for a, b in edges:
        gr.CZ(a, b)
    return gr


def snapshot(gr):
    return [sorted(a) for a in gr.adjacency_list()], gr.vop_list()


@st.composite
def reordered_cases(draw):
    n, ops = draw(
        circuits(min_qubits=2, max_qubits=16, graph_edits=True, forced_only=True)
    )
    all_pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    edges = draw(st.lists(st.sampled_from(all_pairs), unique=True))
    # The same edges in another order, each possibly written the other way round
    other = [
        (b, a) if draw(st.booleans()) else (a, b)
        for a, b in draw(st.permutations(edges))
    ]
    pad = draw(st.lists(st.integers(0, n - 1), unique=True))
    return n, edges, other, pad, ops


@settings(max_examples=500)
@given(reordered_cases())
def test_graph_does_not_depend_on_insertion_order(case):
    n, edges, other, pad, ops = case
    first = graph_state(n, edges, [])
    second = graph_state(n, other, pad)
    assert snapshot(first) == snapshot(second)
    apply(first, ops)
    apply(second, ops)
    assert snapshot(first) == snapshot(second)


@given(st.permutations([1, 2, 3, 4, 5]))
def test_x_measurement_uses_lowest_neighbor(leaves):
    # Star with center 0: measuring the center in X with neighbor 1 chosen
    # leaves 1 connected to the other leaves.
    gr = graph_state(6, [(0, leaf) for leaf in leaves], [])
    gr.measure(0, "X", force=0)
    adjacency, _ = snapshot(gr)
    assert adjacency == [[], [2, 3, 4, 5], [1], [1], [1], [1]]
