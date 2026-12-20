"""The O(d) CZ update rules of Hu and Khesin, arXiv:2109.10210 (Table I).

With fast_cphase, a CZ whose operands' vertex operators map Z to P and Q
(Paulis up to sign) uses the paper's rules when P or Q is +-Z, toggling only
edges at one operand. Otherwise it falls back to the original algorithm.

Every pair of the 24 vertex operators is tried on random graphs, so every
(P, Q) case and every sign is covered. Each result must be the state Stim
gives for the same CZ.
"""

import random

import pytest
import stim
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import apply, circuits
from test_compare_stim import assert_same_state

import graphsim

VOPS = range(24)


def z_image(op):
    """Name of the Pauli C^dag Z C, without sign, for VOP C."""
    lco = graphsim.LocCliffOp(op)
    z, _sign = graphsim.LocCliffOp(3).conjugate(lco.herm_adjoint())
    return "IXYZ"[z.op]


def register(n, edges, vops, fast):
    """Graph state on edges with the given VOP on each vertex."""
    gr = graphsim.GraphRegister(n)
    gr.fast_cphase = fast
    for v in range(n):
        gr.H(v)  # |0> is H|+>: undo it to start from |+>
    for a, b in edges:
        gr.add_edge(a, b)
    for v, op in enumerate(vops):
        gr.VOP(v, graphsim.LocCliffOp(op))
    return gr


def stim_state(gr, n):
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    sim.set_state_from_stabilizers([stim.PauliString(g) for g in gr.stabilizer_list()])
    return sim


def edges_of(gr):
    return {(a, b) for a, nb in enumerate(gr.adjacency_list()) for b in nb if a < b}


@st.composite
def cases(draw):
    n = draw(st.integers(2, 8))
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    edges = draw(st.lists(st.sampled_from(pairs), unique=True))
    vops = draw(st.lists(st.sampled_from(VOPS), min_size=n, max_size=n))
    a, b = draw(st.lists(st.integers(0, n - 1), min_size=2, max_size=2, unique=True))
    return n, edges, vops, a, b


def check(n, edges, vops, a, b):
    gr = register(n, edges, vops, fast=True)
    sim = stim_state(gr, n)
    before = edges_of(gr)
    gr.CZ(a, b)
    sim.cz(a, b)
    assert_same_state(gr, sim, n)

    changed = before ^ edges_of(gr)
    if "Z" in (z_image(vops[a]), z_image(vops[b])):
        # Only edges at one operand change.
        assert any(all(v in e for e in changed) for v in (a, b)), changed
    else:
        # Falls back: the same result as without fast_cphase.
        slow = register(n, edges, vops, fast=False)
        slow.CZ(a, b)
        assert edges_of(gr) == edges_of(slow)
        assert gr.vop_list() == slow.vop_list()


@pytest.mark.parametrize("op_a", VOPS)
def test_every_vop_pair(op_a):
    rng = random.Random(op_a)
    for op_b in VOPS:
        for _ in range(6):
            n = rng.randint(2, 7)
            pairs = [(x, y) for x in range(n) for y in range(x + 1, n)]
            edges = [e for e in pairs if rng.random() < 0.5]
            vops = [rng.randrange(24) for _ in range(n)]
            a, b = rng.sample(range(n), 2)
            vops[a], vops[b] = op_a, op_b
            check(n, edges, vops, a, b)


@settings(max_examples=500)
@given(cases())
def test_random_cases(case):
    check(*case)


def test_setting_is_kept():
    gr = graphsim.GraphRegister(2)
    assert gr.fast_cphase is False
    gr.fast_cphase = True
    assert gr.merge(graphsim.GraphRegister(1)).fast_cphase is True
    gr.CZ(0, 5)  # grows the register
    assert gr.fast_cphase is True and len(gr) == 6


def test_high_degree_star_toggles_only_d_edges():
    # Star with center 0 of degree 50, VOP H (Z maps to X), and qubit 51 with
    # VOP I. The (Z, X) rule toggles the 50 edges between 51 and N(0).
    # The original algorithm locally complements about the center instead
    # (about 1,225 toggles each time), ending at a different graph.
    n = 52
    edges = [(0, k) for k in range(1, 51)]
    vops = [0] * n
    vops[0] = 10  # H
    fast = register(n, edges, vops, fast=True)
    slow = register(n, edges, vops, fast=False)
    sim = stim_state(fast, n)
    for gr in (fast, slow):
        gr.CZ(0, 51)
    sim.cz(0, 51)
    assert_same_state(fast, sim, n)
    assert_same_state(slow, sim, n)
    assert len(set(edges) ^ edges_of(fast)) == 50
    assert edges_of(slow) != edges_of(fast)


@pytest.fixture
def default_on():
    graphsim.set_default_fast_cphase(True)
    yield
    graphsim.set_default_fast_cphase(False)


def test_library_default_is_off():
    assert graphsim.default_fast_cphase() is False
    assert graphsim.GraphRegister(2).fast_cphase is False


def test_library_default(default_on):
    old = graphsim.GraphRegister(2)
    old.fast_cphase = False
    assert graphsim.default_fast_cphase() is True
    assert graphsim.GraphRegister(2).fast_cphase is True
    # Copies and merges keep the register's own setting.
    assert old.merge(graphsim.GraphRegister(1)).fast_cphase is False


def test_library_default_reaches_circuits(default_on):
    # A CZ on a high-degree vertex whose fast and original results differ:
    # the register a Circuit returns must have used the fast rules.
    c = graphsim.Circuit()
    c.append("H", list(range(52)))
    c.append("CZ", [x for k in range(1, 51) for x in (0, k)])
    c.append("H", [0])
    c.append("CZ", [0, 51])
    fast = c.simulate_shot(seed=1).register
    assert fast.fast_cphase is True
    graphsim.set_default_fast_cphase(False)
    slow = c.simulate_shot(seed=1).register
    assert edges_of(fast) != edges_of(slow)
    assert len({(0, k) for k in range(1, 51)} ^ edges_of(fast)) == 50


@settings(max_examples=200)
@given(circuits(forced_only=True))
def test_same_canonical_form(case):
    # Same state, so the same canonical form, with or without the fast rules.
    n, ops = case
    keys = []
    for fast in (False, True):
        gr = graphsim.GraphRegister(n)
        gr.fast_cphase = fast
        apply(gr, ops)
        keys.append(gr.canonical_key())
    assert keys[0] == keys[1]
