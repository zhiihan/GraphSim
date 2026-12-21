"""Tests for graphsim.LossDecoder with a Pauli basis: loss-tolerant measurement of a logical Pauli.

The numbers to reproduce come from Bell, Pettersson and Paesani, PRX Quantum 4,
020328 (2023): the pentagon code of Fig. 4 has the logical success probability
2 eta^2 - eta^4 for each of X, Y and Z, which beats a bare qubit below a loss of
about 38%, and the star graphs of Fig. 3 give 1 - loss^n for the Pauli they are
optimal for.
"""

import itertools
import math
import random

import pytest

import graphsim

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]


def build(num_vertices, edges, seed=None):
    """The progenitor register, input at vertex 0."""
    reg = graphsim.GraphRegister(num_vertices, seed=seed)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return reg


def code_of(num_vertices, edges):
    return graphsim.GraphCode(build(num_vertices, edges), [0])


def pentagon_success(eta):
    return 2 * eta**2 - eta**4


@pytest.mark.parametrize("pauli", "XYZ")
def test_pentagon_code(pauli):
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), pauli, method="enumerate")
    # Success after 2 measurements, after 2 measurements and one loss, or 3 and one loss.
    assert decoder.outcome_counts() == {(2, 0): 1, (2, 1): 1, (3, 1): 1}
    for i in range(101):
        eta = i / 100
        assert decoder.success_probability(eta) == pytest.approx(
            pentagon_success(eta), abs=1e-14
        )


@pytest.mark.parametrize("pauli", "XYZ")
def test_pentagon_break_even_is_38_percent(pauli):
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), pauli, method="enumerate")
    loss = decoder.break_even_loss()
    # eta^2 + eta - 1 = 0: the golden ratio conjugate, a loss of (3 - sqrt(5)) / 2.
    assert loss == pytest.approx((3 - math.sqrt(5)) / 2, abs=1e-9)
    assert round(loss, 2) == 0.38
    # Below it the logical qubit beats a bare one, above it it does not.
    assert decoder.success_probability(1 - 0.30) > 1 - 0.30
    assert decoder.success_probability(1 - 0.45) < 1 - 0.45


def test_pentagon_logical_loss_scales_as_four_loss_squared():
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), "Z", method="enumerate")
    loss = 1e-3
    logical_loss = 1 - decoder.success_probability(1 - loss)
    assert logical_loss == pytest.approx(4 * loss**2, rel=2e-3)


def star(n):
    """Input joined to n code qubits that are not joined to each other."""
    return code_of(n + 1, [(0, i) for i in range(1, n + 1)])


def complete(n):
    return code_of(n + 1, list(itertools.combinations(range(n + 1), 2)))


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_star_graph_is_optimal_for_one_pauli(n):
    """Fig. 3: a star graph measures one logical Pauli with loss^n and the others only if no qubit is lost.

    GraphCode names the logical operators the other way round from the paper (its logical X is
    the paper's Z), so the tolerant one here is X.
    """
    code = star(n)
    for loss in (0.1, 0.3, 0.6):
        eta = 1 - loss
        assert graphsim.LossDecoder(code, "X", method="enumerate").success_probability(
            eta
        ) == pytest.approx(1 - loss**n)
        assert graphsim.LossDecoder(code, "Z", method="enumerate").success_probability(
            eta
        ) == pytest.approx(eta**n)
        assert graphsim.LossDecoder(code, "Y", method="enumerate").success_probability(
            eta
        ) == pytest.approx(eta**n)


@pytest.mark.parametrize("n", [3, 4])
def test_complete_graph_is_optimal_for_y(n):
    code = complete(n)
    for loss in (0.1, 0.3, 0.6):
        eta = 1 - loss
        assert graphsim.LossDecoder(code, "Y", method="enumerate").success_probability(
            eta
        ) == pytest.approx(1 - loss**n)


def test_decode_follows_the_outcomes():
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), "X", method="enumerate")
    first = decoder.next_action(decoder.decode([]))
    assert first is not None
    assert decoder.decode([]).key() == decoder.initial_state().key()
    assert decoder.decode([]).lost == [] and decoder.decode([]).measured == []
    # Two successes are enough for the pentagon code.
    d = decoder.decode([True, True])
    assert d.success and decoder.next_action(d) is None and len(d.measured) == 2
    # A loss changes the plan.
    lost = decoder.decode([False])
    assert lost.lost == [first.qubit]
    assert decoder.next_action(lost).qubit != first.qubit
    # Two losses in a row end it.
    two = decoder.decode([False, False])
    assert decoder.next_action(two) is None and not two.success
    with pytest.raises(ValueError, match="outcomes were given"):
        decoder.decode([True, True, True])
    with pytest.raises(RuntimeError, match="not succeeded"):
        decoder.decode([]).logical_outcome([])


def test_logical_operators_are_the_logical_coset():
    code = code_of(5, PENTAGON)
    ops = graphsim.LossDecoder(code, "X", method="enumerate").logical_operators()
    assert len(ops) == 2 ** (code.n - code.k)
    assert code.logical_x()[0] in ops
    assert len(set(ops)) == len(ops)
    y_ops = graphsim.LossDecoder(code, "Y", method="enumerate").logical_operators()
    assert all(s[0] in "+-" for s in y_ops)


@pytest.mark.parametrize("pauli", "XYZ")
@pytest.mark.parametrize(
    ("num_vertices", "edges"),
    [
        (5, PENTAGON),
        (5, [*PENTAGON, (1, 3)]),
        (6, [(0, 1), (0, 5), (1, 2), (2, 3), (2, 4), (3, 4), (3, 5)]),
        (7, [(0, 1), (0, 4), (1, 2), (1, 5), (2, 3), (3, 4), (3, 6), (5, 6), (2, 6)]),
    ],
)
def test_logical_outcome_matches_the_register(pauli, num_vertices, edges):
    """Run the decoder against the real state with GraphRegister.

    Qubits the decoder asks for are measured on the register in the basis it chose, unless the
    channel loses them. After a successful decoding the input vertex must be in an eigenstate of
    the matching Pauli (Z for logical X, X for logical Z, Y for logical Y), with the eigenvalue
    that the decoder read off the outcomes and the sign of the operator it used.
    """
    input_basis = {"X": "Z", "Y": "Y", "Z": "X"}[pauli]
    code = code_of(num_vertices, edges)
    decoder = graphsim.LossDecoder(code, pauli, method="enumerate")
    eta = 0.7
    wins = losses = 0
    used = set()
    for shot in range(150):
        rng = random.Random(shot)
        reg = build(num_vertices, edges, seed=shot)
        state, results = decoder.initial_state(), []
        while (action := decoder.next_action(state)) is not None:
            ok = rng.random() < eta
            state = state.apply(action, ok)
            if ok:
                results.append(reg.measure(action.qubit, action.basis))
        if state.success:
            wins += 1
            used.add(state.logical_operator())
            assert reg.measure(0, basis=input_basis) == state.logical_outcome(results)
        else:
            losses += 1
    assert wins > 0 and losses > 0
    assert len(used) > 1  # the loss patterns made it switch operators


def test_sample_is_reproducible_and_agrees_with_the_exact_value():
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), "Y", method="enumerate")
    assert decoder.sample(0.8, seed=5).lost == decoder.sample(0.8, seed=5).lost
    shots = 4000
    wins = sum(decoder.sample(0.8, seed=seed).success for seed in range(shots))
    assert wins / shots == pytest.approx(decoder.success_probability(0.8), abs=0.03)
    assert decoder.sample(1.0, seed=1).success
    assert not decoder.sample(0.0, seed=1).success
    with pytest.raises(ValueError, match="transmission"):
        decoder.sample(1.5, seed=1)
    with pytest.raises(ValueError, match="transmission"):
        decoder.success_probability(-0.1)


def test_second_logical_qubit():
    """With two inputs, the decoder measures the Paulis of the chosen logical qubit."""
    reg = build(
        8,
        [
            (0, 2),
            (0, 3),
            (1, 3),
            (1, 4),
            (2, 5),
            (3, 6),
            (4, 7),
            (5, 6),
            (6, 7),
            (2, 4),
        ],
    )
    code = graphsim.GraphCode(reg, [0, 1])
    for logical in (0, 1):
        decoder = graphsim.LossDecoder(code, "Z", logical, method="enumerate")
        assert decoder.logical == logical
        assert decoder.logical_operators()[0] == code.logical_z()[logical]
        assert decoder.success_probability(1.0) == 1


def test_never_better_than_a_bare_qubit():
    """A code qubit that is just the input's neighbor, measured, is no better than a bare qubit."""
    decoder = graphsim.LossDecoder(code_of(2, [(0, 1)]), "X", method="enumerate")
    assert decoder.break_even_loss() is None
    assert decoder.success_probability(0.3) == pytest.approx(0.3)


def test_limits_and_errors():
    code = code_of(5, PENTAGON)
    with pytest.raises(ValueError, match="basis must be"):
        graphsim.LossDecoder(code, "I", method="enumerate")
    with pytest.raises(ValueError, match="out of range"):
        graphsim.LossDecoder(code, "X", 1, method="enumerate")
    # Rejected before anything is enumerated, so this is cheap.
    huge = code_of(65, [(i, i + 1) for i in range(64)])
    assert huge.n == 64
    with pytest.raises(ValueError, match="at most 63 code qubits"):
        graphsim.LossDecoder(huge, "X", method="enumerate")
    seven = code_of(8, [(i, i + 1) for i in range(7)] + [(0, 7)])
    assert graphsim.LossDecoder(seven, "Z", method="enumerate").outcome_counts()
