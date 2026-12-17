import random

import pytest
import stim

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

SINGLE = {"H": "h", "S": "s", "X": "x", "Z": "z"}
PAIR = {"CZ": "cz", "CX": "cx"}


def run_both(n, steps, rng):
    gr = graphsim.GraphRegister(n)  # all qubits start in |0>, as in Stim
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)

    for _ in range(steps):
        r = rng.random()
        if r < 0.4:
            gate, q = rng.choice(list(SINGLE)), rng.randrange(n)
            getattr(gr, gate)(q)
            getattr(sim, SINGLE[gate])(q)
        elif r < 0.8 and n > 1:
            gate = rng.choice(list(PAIR))
            a, b = rng.sample(range(n), 2)
            getattr(gr, gate)(a, b)
            getattr(sim, PAIR[gate])(a, b)
        elif r < 0.88:
            # Rewrites the graph without changing the state; Stim does nothing.
            gr.invert_neighborhood(rng.randrange(n))
        else:
            q = rng.randrange(n)
            basis = rng.choice("XYZ")
            force = rng.choice([-1, 0, 1])
            # +1 or -1 if the outcome is determined, 0 if it is random
            expected = getattr(sim, f"peek_{basis.lower()}")(q)
            outcome = gr.measure(q, force, basis)
            assert outcome in (0, 1)
            if expected != 0:
                assert outcome == (expected == -1), f"determined M{basis} on {q}"
            elif force != -1:
                assert outcome == force, f"forced M{basis} on {q}"
            getattr(sim, f"postselect_{basis.lower()}")(q, desired_value=bool(outcome))
    return gr, sim


def assert_same_state(gr, sim, n):
    generators = gr.stabilizer_list()
    assert len(generators) == n
    for g in generators:
        assert sim.peek_observable_expectation(stim.PauliString(g)) == 1, g


@pytest.mark.parametrize("seed", range(300))
def test_random_circuit_matches_stim(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    gr, sim = run_both(n, rng.randint(1, 80), rng)
    assert_same_state(gr, sim, n)


@pytest.mark.parametrize("seed", range(10))
def test_large_random_circuit_matches_stim(seed):
    rng = random.Random(1000 + seed)
    gr, sim = run_both(60, 1500, rng)
    assert_same_state(gr, sim, 60)


def test_cluster_state_matches_stim():
    # 2D cluster state on a 3x3 grid
    n = 9
    edges = [
        (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
        (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),
    ]  # fmt: skip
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
