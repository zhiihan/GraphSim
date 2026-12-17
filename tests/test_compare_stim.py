import stim
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import PAIR_GATES, SINGLE_GATES, circuits

import graphsim


def test_vs_stim():
    gr = graphsim.GraphRegister(2)
    gr.H(0)
    gr.S(0)
    gr.CX(0, 1)
    gr.S(0)
    gr.S(0)

    stab_list = (
        stim.Circuit("""
    H 0
    S 0
    CX 0 1
    S 0
    S 0
    """)
        .to_tableau()
        .to_stabilizers()
    )

    stab_list = list(map(str, stab_list))

    assert gr.stabilizer_list() == stab_list


# Random Clifford circuits, run in both simulators: single-qubit Cliffords,
# CZ and CX, neighborhood inversions (which must leave the state unchanged)
# and Pauli measurements. For every measurement:
#
# * if Stim says the outcome is determined, GraphSim must give that outcome;
# * if it is random, GraphSim must honor the forced outcome;
# * Stim is then post-selected on GraphSim's outcome, so both continue in the
#   same state.
#
# At the end, every stabilizer generator GraphSim reports must have
# expectation +1 in Stim's state. GraphSim gives n independent generators, so
# the two states are identical, signs included. (Comparing generator strings
# directly only works for small cases: a state has many generator sets.)

STIM_NAME = {gate: gate.lower() for gate in SINGLE_GATES + PAIR_GATES}


def run_both(n, ops):
    gr = graphsim.GraphRegister(n)  # all qubits start in |0>, as in Stim
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for name, *args in ops:
        if name in STIM_NAME:
            getattr(gr, name)(*args)
            getattr(sim, STIM_NAME[name])(*args)
        elif name == "invert_neighborhood":
            # Rewrites the graph without changing the state; Stim does nothing.
            gr.invert_neighborhood(*args)
        elif name == "measure":
            q, force, basis = args
            # +1 or -1 if the outcome is determined, 0 if it is random
            expected = getattr(sim, f"peek_{basis.lower()}")(q)
            outcome = gr.measure(q, force, basis)
            assert outcome in (0, 1)
            if expected != 0:
                assert outcome == (expected == -1), f"determined M{basis} on {q}"
            elif force != -1:
                assert outcome == force, f"forced M{basis} on {q}"
            getattr(sim, f"postselect_{basis.lower()}")(q, desired_value=bool(outcome))
        else:
            raise ValueError(f"no stim equivalent for {name}")
    return gr, sim


def assert_same_state(gr, sim, n):
    generators = gr.stabilizer_list()
    assert len(generators) == n
    for g in generators:
        assert sim.peek_observable_expectation(stim.PauliString(g)) == 1, g


@settings(max_examples=500)
@given(circuits())
def test_random_circuit_matches_stim(case):
    n, ops = case
    gr, sim = run_both(n, ops)
    assert_same_state(gr, sim, n)


@settings(max_examples=20, deadline=None)
@given(circuits(min_qubits=30, max_qubits=60, min_ops=500, max_ops=1500))
def test_large_random_circuit_matches_stim(case):
    n, ops = case
    gr, sim = run_both(n, ops)
    assert_same_state(gr, sim, n)


@st.composite
def graphs(draw, max_qubits=12):
    n = draw(st.integers(1, max_qubits))
    all_pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    if not all_pairs:
        return n, []
    return n, draw(st.lists(st.sampled_from(all_pairs), unique=True))


@given(graphs())
def test_graph_state_matches_stim(graph):
    # |+>^n with a CZ on every edge, e.g. a cluster state
    n, edges = graph
    gr = graphsim.GraphRegister(n)
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for q in range(n):
        gr.H(q)
        sim.h(q)
    for a, b in edges:
        gr.CZ(a, b)
        sim.cz(a, b)
    assert_same_state(gr, sim, n)
    # Stored as exactly this graph, with no vertex operators beyond identity
    adjacency = [sorted(a) for a in gr.adjacency_list()]
    assert adjacency == [
        sorted({b for e in edges if v in e for b in e} - {v}) for v in range(n)
    ]
