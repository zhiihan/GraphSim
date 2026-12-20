"""Reduced and canonical forms of a GraphRegister, and canonical stabilizers.

From T. Hsieh, Y. Lim and H. Wang, "Improved Graph Formalism for Quantum
Circuit Simulation", arXiv:2109.10210, Section III. A register
(C_1 ⊗ … ⊗ C_n)|G> is in reduced form when every VOP is c z (z applied
first), with c in {I, S, H} and z in {I, Z}, and no edge joins two qubits
whose c is H. It is in canonical form when, in addition, every neighbor of a
qubit whose c is H has a higher index. The canonical form of a state is
unique.

Checked here:

* reduced_form() and canonical_form() leave the state alone, checked against Stim;
* their results are in reduced and canonical form;
* canonical_stabilizers() is exactly Stim's TableauSimulator.canonical_stabilizers();
* for up to 3 qubits, every stabilizer state is reached, and the canonical
  forms and canonical stabilizers are one-to-one with the states;
* two registers hold the same state exactly when their canonical keys match.
"""

import random
from collections import deque
from math import prod

import pytest
import stim
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from strategies import circuits
from test_compare_stim import assert_same_state, run_both

import graphsim

# c z with c in {I, S, H} and z in {I, Z}, as GraphSim names them.
REDUCED_VOPS = {"IA", "ZA", "YB", "XB", "YC", "XC"}
HADAMARD_VOPS = {"YC", "XC"}


def edges(gr):
    return {(a, b) for a, nbrs in enumerate(gr.adjacency_list()) for b in nbrs if a < b}


def check_reduced(gr):
    vops = gr.vop_list()
    assert set(vops) <= REDUCED_VOPS, vops
    for a, b in edges(gr):
        assert not (vops[a] in HADAMARD_VOPS and vops[b] in HADAMARD_VOPS), (a, b)


def check_canonical(gr):
    check_reduced(gr)
    vops = gr.vop_list()
    for a, b in edges(gr):
        assert vops[b] not in HADAMARD_VOPS, f"H on {b} has a lower neighbor {a}"


def stim_canonical(sim):
    return [str(p).replace("_", "I") for p in sim.canonical_stabilizers()]


def test_reduced_vop_names():
    # The six VOPs c z, built from gates: z first, then c.
    names = set()
    for c in ["", "S", "H"]:
        for z in ["", "Z"]:
            gr = graphsim.GraphRegister(1)
            gr.H(0)  # VOP is now the identity
            for gate in z + c:
                getattr(gr, gate)(0)
            names.add(gr.vop_list()[0])
    assert names == REDUCED_VOPS


@settings(max_examples=300, deadline=None)
@given(circuits())
def test_forms_keep_the_state(case):
    n, ops = case
    gr, sim = run_both(n, ops)
    expected = stim_canonical(sim)
    assert gr.canonical_stabilizers() == expected

    reduced = gr.reduced_form()
    canonical = gr.canonical_form()
    assert reduced.is_reduced()
    assert canonical.is_reduced()
    assert canonical.is_canonical()
    check_reduced(reduced)
    check_canonical(canonical)
    for form in (reduced, canonical):
        assert_same_state(form, sim, n)
        assert form.canonical_stabilizers() == expected

    # The copies are new registers; the original is unchanged.
    assert gr.canonical_stabilizers() == expected


# Large circuits are the point of this test, so Hypothesis's check that
# inputs stay small (which fails at random on 500-1500 operations) is off.
@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.data_too_large]
)
@given(circuits(min_qubits=30, max_qubits=60, min_ops=500, max_ops=1500))
def test_forms_keep_the_state_large(case):
    n, ops = case
    gr, sim = run_both(n, ops)
    canonical = gr.canonical_form()
    check_canonical(canonical)
    assert_same_state(canonical, sim, n)
    assert canonical.canonical_stabilizers() == stim_canonical(sim)


@settings(max_examples=200, deadline=None)
@given(circuits(), st.randoms(use_true_random=False))
def test_canonical_form_is_unique(case, rnd):
    # Rewrite the graph at random without changing the state: the canonical
    # form must not change.
    n, ops = case
    gr, _ = run_both(n, ops)
    other = gr.copy()
    for _ in range(rnd.randint(0, 3 * n)):
        other.invert_neighborhood(rnd.randrange(n))
    assert other.canonical_key() == gr.canonical_key()
    assert other.canonical_form().vop_list() == gr.canonical_form().vop_list()
    assert edges(other.canonical_form()) == edges(gr.canonical_form())


@settings(max_examples=200, deadline=None)
@given(circuits())
def test_copies_and_idempotent(case):
    n, ops = case
    gr, sim = run_both(n, ops)
    key = gr.canonical_key()
    reduced = gr.reduced_form()
    assert reduced.is_reduced()
    assert_same_state(reduced, sim, n)
    assert_same_state(gr, sim, n)
    canon = gr.canonical_form()
    assert canon.is_canonical()
    assert_same_state(canon, sim, n)
    # Canonical form is a fixed point of both rewrites.
    before = (canon.vop_list(), edges(canon))
    for r in (canon.reduced_form(), canon.canonical_form(), reduced.canonical_form()):
        assert (r.vop_list(), edges(r)) == before
    assert (
        canon.canonical_key()
        == key
        == (tuple(canon.vop_list()), tuple(sorted(edges(canon))))
    )


def all_states(n):
    """Every n-qubit stabilizer state, as {canonical stabilizers: register}."""
    gates = [("H", q) for q in range(n)] + [("S", q) for q in range(n)]
    gates += [("CZ", a, b) for a in range(n) for b in range(a + 1, n)]
    start = graphsim.GraphRegister(n)
    seen = {tuple(start.canonical_stabilizers()): start}
    queue = deque([start])
    while queue:
        gr = queue.popleft()
        for name, *args in gates:
            nxt = gr.copy()
            getattr(nxt, name)(*args)
            key = tuple(nxt.canonical_stabilizers())
            if key not in seen:
                seen[key] = nxt
                queue.append(nxt)
    return seen


@pytest.mark.parametrize("n", [1, 2, 3])
def test_all_small_states(n):
    states = all_states(n)
    # The number of n-qubit stabilizer states (Aaronson and Gottesman), which
    # Lemma III.9 also counts as the number of canonical forms.
    assert len(states) == 2**n * prod(2**k + 1 for k in range(1, n + 1))
    keys = set()
    for stabilizers, gr in states.items():
        canonical = gr.canonical_form()
        check_canonical(canonical)
        assert tuple(canonical.canonical_stabilizers()) == stabilizers
        assert tuple(gr.reduced_form().canonical_stabilizers()) == stabilizers
        keys.add(canonical.canonical_key())
        sim = stim.TableauSimulator()
        sim.set_num_qubits(n)
        tableau = stim.Tableau.from_stabilizers(
            [stim.PauliString(s) for s in gr.stabilizer_list()]
        )
        sim.set_inverse_tableau(tableau.inverse())
        assert stim_canonical(sim) == list(stabilizers)
    # One canonical form per state.
    assert len(keys) == len(states)


def test_paper_figure_1():
    # Fig. 1 of the paper: |psi> = H1 H2 S3 Z3 Z5 S6 H7 Z7 |G>, with
    # E(G) = {(1,3), (1,6), (2,3), (2,5), (3,4), (3,6)}, qubits from 1.
    gr = graphsim.GraphRegister(7)
    for q in range(7):
        gr.H(q)
    for a, b in [(1, 3), (1, 6), (2, 3), (2, 5), (3, 4), (3, 6)]:
        gr.CZ(a - 1, b - 1)
    for gate, q in [
        ("Z", 3),
        ("S", 3),
        ("Z", 5),
        ("S", 6),
        ("Z", 7),
        ("H", 7),
        ("H", 1),
        ("H", 2),
    ]:
        getattr(gr, gate)(q - 1)
    assert gr.is_canonical()
    before = (gr.vop_list(), edges(gr))
    again = gr.canonical_form()
    assert (again.vop_list(), edges(again)) == before
    # The same state, built another way, gets the same form.
    other = gr.copy()
    for v in [2, 0, 5, 3, 6, 1]:
        other.invert_neighborhood(v)
    assert not other.is_canonical()
    other = other.canonical_form()
    assert (other.vop_list(), edges(other)) == before


def test_empty_register():
    gr = graphsim.GraphRegister(0)
    assert gr.canonical_form().is_canonical()
    assert gr.canonical_stabilizers() == []
    assert gr.canonical_key() == ((), ())


def test_large_register():
    # 2000 qubits: a chain with random local Cliffords and nearest-neighbor CZs,
    # so the degree stays small, as in most circuits.
    rnd = random.Random(1)
    n = 2000
    gr = graphsim.GraphRegister(n, seed=1)
    for q in range(n):
        gr.H(q)
    for _ in range(4 * n):
        a = rnd.randrange(n - 1)
        getattr(gr, rnd.choice("HSXZ"))(a)
        gr.CZ(a, a + 1)
    key = gr.canonical_key()
    canon = gr.canonical_form()
    assert canon.is_canonical()
    assert canon.canonical_key() == key


def test_histogram_of_shots():
    # A GHZ state measured in X on one qubit: the shots fall into two states.
    circuit = graphsim.Circuit("H 0\nCX 0 1 0 2\nMX 0")
    from collections import Counter

    counts = Counter(
        circuit.simulate_shot(seed=s).register.canonical_key() for s in range(64)
    )
    assert len(counts) == 2
