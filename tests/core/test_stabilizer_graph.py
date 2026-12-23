"""Draw GraphSim states as stabilizer graphs and check the drawing.

A stabilizer graph (Elliott, Eastin and Caves, quant-ph/0703278) stands for
the circuit: |+> on every qubit, CZ on every edge, then on each qubit Z
(drawn as a minus sign), S (a loop) and H (a hollow node), in that order.

GraphSim stores (⊗_j C_j)|G>. A qubit can be drawn directly when
C_j = H^h S^l Z^z X^x up to a global phase; the X goes into signs, since on a
graph state X_j = Z_N(j). That works for the 16 VOPs whose permutation symbol
is A, B, C or E. The 8 with D or F need an equivalent graph, found with
lc_rewrite (local complementation with compensating Cliffords).

These are the same checks as graphsim-wasm's test/stabilizerGraph.test.ts.
"""

import itertools

import pytest
import stim
from hypothesis import given, settings
from strategies import apply, circuits
from test_local_clifford_mapping import LOCAL_CLIFFORD, equal_up_to_phase, word_matrix

import graphsim

# VOP name -> (hollow h, loop l, sign z, flip neighbors x) with C = H^h S^l Z^z X^x.
DECORATIONS = {
    "IA": (0, 0, 0, 0), "XA": (0, 0, 0, 1), "YA": (0, 0, 1, 1), "ZA": (0, 0, 1, 0),
    "IB": (0, 1, 1, 1), "XB": (0, 1, 1, 0), "YB": (0, 1, 0, 0), "ZB": (0, 1, 0, 1),
    "IC": (1, 0, 1, 1), "XC": (1, 0, 1, 0), "YC": (1, 0, 0, 0), "ZC": (1, 0, 0, 1),
    "IE": (1, 1, 1, 0), "XE": (1, 1, 1, 1), "YE": (1, 1, 0, 1), "ZE": (1, 1, 0, 0),
}  # fmt: skip


def decoration_word(h, s, z, x):
    return "H" * h + "S" * s + "Z" * z + "X" * x


def copy_register(gr):
    """A register with the same graph and VOPs (the Python bindings have no copy)."""
    n = gr.num_qubits()
    out = graphsim.GraphRegister(n)
    for v in range(n):
        out.H(v)  # fresh qubits have VOP H; this resets them to IA
    for u, nbrs in enumerate(gr.adjacency_list()):
        for v in nbrs:
            if u < v:
                out.add_edge(u, v)
    names = {graphsim.LocCliffOp(i).get_name(): i for i in range(24)}
    for v, name in enumerate(gr.vop_list()):
        out.VOP(v, graphsim.LocCliffOp(names[name]))
    return out


def undrawable(gr):
    return [v for v, name in enumerate(gr.vop_list()) if name not in DECORATIONS]


def rewrite(gr):
    """Rewrite the graph in place until every VOP has a decoration.

    Rewriting at a qubit fixes it but multiplies its neighbors' VOPs by a phase
    gate. A fast pass rewrites at each undrawable qubit; if that does not
    finish, a slower pass also tries the neighbors and keeps the best.
    Returns the qubits rewritten at.
    """
    rewrites = []
    limit = 2 * gr.num_qubits() + 16
    for _ in range(limit):
        bad = undrawable(gr)
        if not bad:
            return rewrites
        for v in bad:
            if gr.vop_list()[v] not in DECORATIONS:
                gr.lc_rewrite(v)
                rewrites.append(v)
    for _ in range(limit):
        bad = undrawable(gr)
        if not bad:
            return rewrites

        def cost(v):
            t = copy_register(gr)
            t.lc_rewrite(v)
            return len(undrawable(t))

        best = min([bad[0], *gr.adjacency_list()[bad[0]]], key=cost)
        gr.lc_rewrite(best)
        rewrites.append(best)
    raise AssertionError("no stabilizer graph found")


def stabilizer_graph(gr):
    """(nodes, edges): nodes[v] = (hollow, loop, negative)."""
    g = copy_register(gr)
    rewrite(g)
    vops = g.vop_list()
    adj = g.adjacency_list()
    negative = [bool(DECORATIONS[name][2]) for name in vops]
    for v, name in enumerate(vops):
        if DECORATIONS[name][3]:
            for w in adj[v]:
                negative[w] = not negative[w]
    nodes = [
        (bool(DECORATIONS[name][0]), bool(DECORATIONS[name][1]), negative[v])
        for v, name in enumerate(vops)
    ]
    edges = [(u, v) for u, nbrs in enumerate(adj) for v in nbrs if u < v]
    return nodes, edges


def assert_drawing_is_state(gr):
    """Run the drawing's circuit in Stim; every GraphSim generator must have expectation +1."""
    nodes, edges = stabilizer_graph(gr)
    n = gr.num_qubits()
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for v in range(n):
        sim.h(v)
    for u, v in edges:
        sim.cz(u, v)
    for v, (hollow, loop, negative) in enumerate(nodes):
        if negative:
            sim.z(v)
        if loop:
            sim.s(v)
        if hollow:
            sim.h(v)
    for g in gr.stabilizer_list():
        assert sim.peek_observable_expectation(stim.PauliString(g)) == 1, g


@pytest.mark.parametrize("name,word", LOCAL_CLIFFORD.items())
def test_decoration_matches_operator(name, word):
    """C = H^h S^l Z^z X^x for 16 VOPs; for the 8 with permutation D or F no such form exists."""
    m = word_matrix(word)
    forms = [
        dec
        for dec in itertools.product((0, 1), repeat=4)
        if equal_up_to_phase(m, word_matrix(decoration_word(*dec)))
    ]
    if name[1] in "DF":
        assert forms == []
    else:
        assert forms == [DECORATIONS[name]]


@pytest.mark.parametrize("name", LOCAL_CLIFFORD)
def test_every_vop_on_one_qubit_and_on_a_line(name):
    op = graphsim.LocCliffOp(
        next(i for i in range(24) if graphsim.LocCliffOp(i).get_name() == name)
    )

    gr = graphsim.GraphRegister(1)
    gr.H(0)
    gr.VOP(0, op)
    assert_drawing_is_state(gr)

    gr = graphsim.GraphRegister(3)
    for v in range(3):
        gr.H(v)
    gr.CZ(0, 1)
    gr.CZ(1, 2)
    gr.VOP(1, op)
    assert_drawing_is_state(gr)


def test_copy_register_keeps_the_state():
    gr = graphsim.GraphRegister(3)
    for v in range(3):
        gr.H(v)
    gr.CZ(0, 1)
    gr.S(1)
    gr.H(2)
    c = copy_register(gr)
    assert c.vop_list() == gr.vop_list()
    assert c.adjacency_list() == gr.adjacency_list()
    assert c.stabilizer_list() == gr.stabilizer_list()


@settings(max_examples=300, deadline=None)
@given(circuits())
def test_random_circuit_drawing_is_the_same_state(case):
    n, ops = case
    gr = graphsim.GraphRegister(n)
    apply(gr, ops)
    assert_drawing_is_state(gr)


def test_register_method_gives_the_checked_graph():
    """The drawings above are GraphRegister.stabilizer_graph()'s, for every VOP."""
    for i in range(24):
        gr = graphsim.GraphRegister(3)
        for v in range(3):
            gr.H(v)
        gr.CZ(0, 1)
        gr.CZ(1, 2)
        gr.VOP(1, graphsim.LocCliffOp(i))
        assert_method_matches(gr)


@settings(max_examples=300, deadline=None)
@given(circuits())
def test_register_method_gives_the_checked_graph_on_random_circuits(case):
    n, ops = case
    gr = graphsim.GraphRegister(n)
    apply(gr, ops)
    assert_method_matches(gr)


def assert_method_matches(gr):
    before = (gr.vop_list(), gr.adjacency_list())
    g = gr.stabilizer_graph()
    nodes, edges = stabilizer_graph(gr)
    assert list(zip(g.hollow, g.loop, g.negative, strict=True)) == nodes
    pairs = [(u, v) for u, nbrs in enumerate(g.adjacency) for v in nbrs if u < v]
    assert sorted(pairs) == sorted(edges)
    assert (gr.vop_list(), gr.adjacency_list()) == before
