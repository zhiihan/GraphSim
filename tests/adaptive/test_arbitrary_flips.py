"""The arbitrary basis with Pauli noise, for one code and for concatenated ones.

The logical qubit is teleported onto a target. Circuit shots check what the
target then holds, the exact probabilities are compared with sums over every
error pattern and with Monte Carlo, and the numbers with Bell et al. (PRX
Quantum 4, 020328, Figs. 6(f)-(g), 7(i) and 13(b)).
"""

import itertools
import math
import random

import numpy as np
import pytest

import graphsim as gs

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
DECORATED = [*PENTAGON, (4, 5), (2, 6)]  # Fig. 6(e)
CUBE = [(a, a ^ (1 << b)) for a in range(8) for b in range(3) if a < a ^ (1 << b)]
PREPARE = {"X": "H 0", "Y": "H 0\nS 0", "Z": "I 0"}


def code(edges):
    return gs.GraphCode.from_edges(edges, input=0)


def layers(edges, count):
    return gs.ConcatenatedCode([code(edges)] * count)


def fault(edges, loss, lam, method="greedy"):
    return gs.LossDecoder(
        code(edges),
        "arbitrary",
        transmission=1 - loss,
        pauli=(lam,) * 3,
        method=method,
    ).fault_probability()


def random_code(rng, n):
    while True:
        edges = [
            e for e in itertools.combinations(range(n + 1), 2) if rng.random() < 0.5
        ]
        if any(a == 0 for a, _ in edges):
            return gs.GraphCode.from_edges(edges, 0, num_vertices=n + 1)


def encoded_shot(flat, basis, seed, loss=0.0, pauli=(0, 0, 0)):
    """The +1 eigenstate of a logical Pauli, with noise: (register, lost)."""
    circuit = gs.Circuit(PREPARE[basis])
    circuit += flat.encoder_circuit()
    qubits = list(flat.qubits)
    if any(pauli):
        circuit.append("PAULI_CHANNEL_1", qubits, pauli)
    if loss:
        circuit.append("HERALDED_ERASE", qubits, loss)
    shot = circuit.simulate_shot(seed=seed)
    return shot.register, shot.lost


def read_target(register, target, operator):
    """The value of a signed Pauli on the target, as a bit."""
    return register.measure(target, operator[1]) ^ (operator[0] == "-")


# ----- one code -----


@pytest.mark.parametrize("method", ["greedy", "enumerate"])
def test_target_operators_without_noise(method):
    rng = random.Random(3)
    checked = 0
    for i in range(60):
        c = random_code(rng, rng.randint(1, 5))
        d = gs.LossDecoder(c, "arbitrary", method=method)
        for basis in "XYZ":
            register, lost = encoded_shot(c, basis, seed=i, loss=0.15)
            state, results = d.run(register, lost)
            if not state.success:
                continue
            operators = state.target_operators(results)
            assert sorted(p[1] for p in operators.values()) == ["X", "Y", "Z"]
            target = state.strategy().target
            assert read_target(register, target, operators[basis]) == 0
            assert state.error_probability(results) == 0
            checked += 1
    assert checked > 60


@pytest.mark.parametrize("edges", [PENTAGON, DECORATED, CUBE])
def test_noisy_circuit_shots(edges):
    """Each logical Pauli error flips two of the three Paulis read on the target."""
    c, loss, pauli = code(edges), 0.1, (0.04, 0.02, 0.03)
    d = gs.LossDecoder(c, "arbitrary", transmission=1 - loss, pauli=pauli)
    shots, wrong, lost_shots, expected = 1500, 0, 0, 0.0
    for basis in "XYZ":
        for seed in range(shots):
            register, lost = encoded_shot(c, basis, seed, loss, pauli)
            state, results = d.run(register, lost)
            if not state.success:
                lost_shots += 1
                continue
            operator = state.target_operators(results)[basis]
            wrong += read_target(register, state.strategy().target, operator)
            expected += state.error_probability(results) * 2 / 3
    failed = lost_shots / (3 * shots)
    p = 1 - d.success_probability()
    assert abs(failed - p) < 5 * math.sqrt(p * (1 - p) / (3 * shots))
    # The noise is uneven, so 2/3 holds on average over the three bases.
    assert abs(wrong - expected) < 5 * math.sqrt(expected)
    q = d.fault_probability() - p
    assert abs(expected * 1.5 / (3 * shots) - q) < 5 * math.sqrt(q / (3 * shots))


def brute_force_fault(d, state):
    """The chance that no guess from the results leaves the logical qubit unharmed, by summing over errors."""
    c = d.code
    qubits = list(c.qubits)
    target = state.strategy().target
    noise = dict(zip(qubits, d.pauli, strict=True))
    measured = [(a.qubit, a.basis) for a in state.measured if a.basis != "arbitrary"]
    group = [np.zeros(2 * len(qubits), dtype=int)]

    def bits(p):
        p = p.lstrip("+-")
        return np.array([ch in "XY" for ch in p] + [ch in "ZY" for ch in p], dtype=int)

    for s in c.stabilizers():
        group += [g ^ bits(s) for g in group]
    where = {q: i for i, q in enumerate(qubits)}
    n = len(qubits)

    def readable(op, target_ok):
        """Its value follows from the measurements, but for the target's part."""
        for q, i in where.items():
            letter = (op[i], op[n + i])
            basis = dict(measured).get(q)
            want = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1), None: (0, 0)}[basis]
            if letter not in ((0, 0), want) and not (target_ok and q == target):
                return False
        return True

    checks = [g for g in group if g.any() and readable(g, False)]
    logical = [
        next(g ^ bits(op[0]) for g in group if readable(g ^ bits(op[0]), True))
        for op in (c.logical_x(), c.logical_z())
    ]
    seen = {}
    support = [q for q, _ in measured] + [target]
    for error in itertools.product("IXYZ", repeat=len(support)):
        p = 1.0
        e = np.zeros(2 * n, dtype=int)
        for q, ch in zip(support, error, strict=True):
            p *= 1 - sum(noise[q]) if ch == "I" else noise[q]["XYZ".index(ch)]
            e[where[q]], e[n + where[q]] = ch in "XY", ch in "ZY"
        if not p:
            continue

        def flips(op, e=e):
            return int((op[:n] @ e[n:] + op[n:] @ e[:n]) % 2)

        syndrome = tuple(flips(g) for g in checks)
        key = tuple(flips(op) for op in logical)
        table = seen.setdefault(syndrome, {})
        table[key] = table.get(key, 0) + p
    return 1 - sum(max(t.values()) for t in seen.values())


@pytest.mark.parametrize("edges", [PENTAGON, DECORATED])
def test_exact_fault_is_the_brute_force_optimum(edges):
    c = code(edges)
    rng = random.Random(5)
    noise = [tuple(rng.random() * 0.06 for _ in "XYZ") for _ in c.qubits]
    d = gs.LossDecoder(c, "arbitrary", pauli=noise)
    state = d.initial_state()
    while (action := d.next_action(state)) is not None:
        state = state.apply(action, True)
    # Without loss the decoder has one leaf.
    assert d.fault_probability(1.0) == pytest.approx(brute_force_fault(d, state))


@pytest.mark.parametrize("method", ["greedy", "enumerate", "optimal"])
def test_monte_carlo_matches_the_exact_fault(method):
    d = gs.LossDecoder(
        code(DECORATED),
        "arbitrary",
        transmission=0.8,
        pauli=(0.01, 0.03, 0.02),
        method=method,
    )
    shots = 40_000
    faults = d.sample_faults(0.8, shots, seed=1)
    p, lost = d.fault_probability(), 1 - d.success_probability()
    assert abs((faults > 0).mean() - p) < 5 * math.sqrt(p / shots)
    assert abs((faults == 1).mean() - lost) < 5 * math.sqrt(lost / shots)
    np.testing.assert_array_equal(
        faults == 1, ~d.sample_shots(0.8, shots, seed=1).astype(bool)
    )


def test_optimal_is_at_least_as_good():
    rng = random.Random(8)
    for _ in range(25):
        c = random_code(rng, rng.randint(2, 5))
        options = {"transmission": 0.8, "pauli": (0.03, 0.03, 0.03)}
        best = gs.LossDecoder(c, "arbitrary", method="optimal", **options)
        greedy = gs.LossDecoder(c, "arbitrary", **options)
        assert best.fault_probability() <= greedy.fault_probability() + 1e-9


def test_checks_help_and_the_target_sets_a_floor():
    lam = 1e-4
    assert fault(DECORATED, 0, lam) == pytest.approx(3 * lam, rel=0.01)
    # The pentagon has too few checks: errors on its other qubits get through.
    assert fault(PENTAGON, 0, lam) > 1.5 * 3 * lam


def test_bell_figure_6():
    d = gs.LossDecoder(code(DECORATED), "arbitrary")
    assert d.break_even_loss() == pytest.approx(0.32, abs=0.005)
    # Read off the end of the curve in (f) and the 0.1 and 0.2 contours of (g).
    assert fault(DECORATED, 0, 0.0223) == pytest.approx(0.080, abs=0.002)
    assert fault(DECORATED, 0, 0.027) == pytest.approx(0.1, abs=0.004)
    assert fault(DECORATED, 0, 0.049) == pytest.approx(0.2, abs=0.006)


def test_states_with_an_arbitrary_target():
    d = gs.LossDecoder(
        code(DECORATED), "arbitrary", transmission=0.9, pauli=(0.01, 0.01, 0.01)
    )
    state = d.initial_state()
    while not state.success:
        state = state.apply(d.next_action(state), True)
    # Complete, but not yet checked: only Pauli measurements in a check are left.
    assert not state.terminal
    assert state.actions()
    assert all(a.basis != "arbitrary" for a in state.actions())
    with pytest.raises(RuntimeError, match="target"):
        state.logical_outcome([0] * 6)
    pauli = gs.LossDecoder(code(DECORATED), "X").sample(1.0)
    with pytest.raises(RuntimeError, match="arbitrary"):
        pauli.target_operators([0] * len(pauli.measured))


def test_loss_task_with_pauli_noise():
    task = gs.LossTask(code(DECORATED), loss=0.1, pauli=(0.01, 0.01, 0.01))
    (sampler,) = gs.loss_decoders(["arbitrary"], seed=1).values()
    stats = sampler.compiled_sampler_for_task(task).sample(20_000)
    p = fault(DECORATED, 0.1, 0.01)
    assert abs(stats.errors / 20_000 - p) < 5 * math.sqrt(p / 20_000)


# ----- concatenated codes -----


def decoder(edges, count, loss=0.0, lam=0.0, **options):
    return gs.ConcatenatedDecoder(
        layers(edges, count),
        "arbitrary",
        transmission=1 - loss,
        pauli=(lam,) * 3,
        **options,
    )


@pytest.mark.parametrize("messages", ["shot", "average"])
def test_one_layer_is_loss_decoder(messages):
    d = decoder(DECORATED, 1, 0.2, 0.02, messages=messages)
    assert d.fault_probability() == pytest.approx(fault(DECORATED, 0.2, 0.02))


@pytest.mark.parametrize("edges", [PENTAGON, DECORATED])
def test_circuit_shots_of_the_flattened_code(edges):
    loss, lam, shots = 0.15, 0.02, 600
    d = decoder(edges, 2, loss, lam)
    flat = d.code.flatten()
    lost_shots = wrong = 0
    expected = 0.0
    for basis in "XYZ":
        for seed in range(shots):
            register, lost = encoded_shot(flat, basis, seed, loss, (lam,) * 3)

            def measure(i, b, register=register, lost=lost):
                if lost[i + 1]:
                    return None
                return 0 if b == "arbitrary" else register.measure(i + 1, b)

            result = d.decode(measure)
            if not result.success:
                assert result.target is None and result.target_operators is None
                lost_shots += 1
                continue
            assert result.outcome is None
            operator = result.target_operators[basis]
            wrong += read_target(register, result.target + 1, operator)
            expected += result.error_probability * 2 / 3
    faults = d.sample_faults(50_000, seed=2)
    p = (faults == 1).mean()
    assert abs(lost_shots / (3 * shots) - p) < 5 * math.sqrt(p / (3 * shots))
    assert abs(wrong - expected) < 5 * math.sqrt(expected)
    q = (faults == 2).mean()
    assert abs(expected * 1.5 / (3 * shots) - q) < 5 * math.sqrt(q / (3 * shots))


def test_average_messages_match_monte_carlo():
    d = decoder(DECORATED, 2, 0.15, 0.02, messages="average")
    shots = 40_000
    faults = d.sample_faults(shots, seed=4)
    p = d.fault_probability()
    assert abs((faults > 0).mean() - p) < 5 * math.sqrt(p / shots)


@pytest.mark.parametrize("method", ["greedy", "optimal"])
def test_bell_figure_13b(method):
    """Concatenated pentagons, 1 to 5 layers, at 30% and 40% loss; read off the plot."""
    for loss, read in (
        (0.3, [0.345, 0.335, 0.27, 0.16, 0.05]),
        (0.4, [0.525, 0.61, 0.69, 0.755, 0.82]),
    ):
        lost = [
            1 - decoder(PENTAGON, k, loss, method=method).success_probability()
            for k in (1, 2, 3, 4, 5)
        ]
        assert lost == pytest.approx(read, abs=0.02)


def test_bell_figure_7i():
    """Concatenated decorated pentagons at the right end of the plot, 1 to 4 layers."""
    faults = [
        decoder(DECORATED, k, lam=0.059, messages="average").fault_probability()
        for k in (1, 2, 3, 4)
    ]
    assert faults == pytest.approx([0.245, 0.35, 0.50, 0.65], abs=0.01)


def test_shot_messages_help():
    shots = 20_000
    average = decoder(DECORATED, 3, lam=0.03, messages="average").fault_probability()
    shot = (decoder(DECORATED, 3, lam=0.03).sample_faults(shots, seed=6) > 0).mean()
    assert 3 * 0.03 < shot < average - 0.02
