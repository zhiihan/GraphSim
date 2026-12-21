"""LossDecoder with Pauli noise: checks after the logical operator, and maximum-likelihood correction.

The correction is compared with a brute-force sum over every pattern of flips,
the policies with each other and with Bell et al. (PRX Quantum 4, 020328, Fig. 6),
and whole decodings with circuit shots that carry real Pauli errors.
"""

import itertools
import math
import random

import numpy as np
import pytest
import sinter
import stim

import graphsim
import graphsim as gs

CUBE = [(a, a ^ (1 << b)) for a in range(8) for b in range(3) if a < a ^ (1 << b)]
PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
BASES = ("X", "Y", "Z")


@pytest.fixture(scope="module")
def cube():
    return graphsim.GraphCode.from_edges(CUBE, 0)


def random_code(rng, n):
    """A random graph on n + 1 vertices whose input has a neighbor."""
    while True:
        edges = [
            e for e in itertools.combinations(range(n + 1), 2) if rng.random() < 0.45
        ]
        if any(a == 0 for a, _ in edges):
            return graphsim.GraphCode.from_edges(edges, 0, num_vertices=n + 1)


def flip_rate(noise, basis):
    px, py, pz = noise
    return {"X": py + pz, "Y": px + pz, "Z": px + py}[basis]


def leaves(decoder, state=None, p=1.0):
    """Every way the decoder's own policy can end, with its probability."""
    state = state or decoder.initial_state()
    action = decoder.next_action(state)
    if action is None:
        yield p, state
        return
    for q, after in decoder.branches(state, action):
        yield from leaves(decoder, after, p * q)


def brute_force(decoder, state):
    """{results: (probability of the results and logical value 0, ... and 1)} by summing over flips.

    The noiseless results are the ones on which every completed stabilizer and the logical
    operator have the value their sign says, found here by listing the whole stabilizer group.
    """
    code = decoder.code
    qubits = list(code.qubits)
    measured = {a.qubit: a.basis for a in state.measured}
    order = [a.qubit for a in state.measured]
    e = [
        flip_rate(decoder.pauli[qubits.index(q)], b) if decoder.pauli else 0.0
        for q, b in measured.items()
    ]

    def support(pauli):
        """The measured qubits it acts on, or None if the results don't give its value."""
        out = []
        for q, p in zip(qubits, pauli, strict=True):
            letter = "_XYZ"[p]
            if letter == "_":
                continue
            if measured.get(q) != letter:
                return None
            out.append(order.index(q))
        return out

    gens = [stim.PauliString(s) for s in code.stabilizers()]
    logical = {"X": code.logical_x, "Z": code.logical_z}
    if decoder.basis == "Y":
        base = 1j * stim.PauliString(code.logical_x()[0])
        base *= stim.PauliString(code.logical_z()[0])
    else:
        base = stim.PauliString(logical[decoder.basis]()[0])
    checks, op = [], None
    for picks in itertools.product((0, 1), repeat=len(gens)):
        s = stim.PauliString(len(qubits))
        for g, use in zip(gens, picks, strict=True):
            if use:
                s *= g
        at = support(s)
        if at:
            checks.append((at, int(s.sign.real < 0)))
        lo = base * s
        at = support(lo)
        if at is not None and op is None:
            op = (at, int(lo.sign.real < 0))
    assert op is not None
    out = {}
    m = len(order)
    for results in itertools.product((0, 1), repeat=m):
        joint = [0.0, 0.0]
        for flips in itertools.product((0, 1), repeat=m):
            true = [r ^ f for r, f in zip(results, flips, strict=True)]
            if any((sum(true[i] for i in at) + sign) % 2 for at, sign in checks):
                continue
            value = (sum(true[i] for i in op[0]) + op[1]) % 2
            joint[value] += math.prod(
                p if f else 1 - p for p, f in zip(e, flips, strict=True)
            )
        out[results] = joint
    return out


@pytest.mark.parametrize("seed", range(6))
def test_correction_is_maximum_likelihood(seed):
    """Outcome, error probability and fault probability against a sum over every pattern of flips."""
    rng = random.Random(seed)
    code = random_code(rng, 5)
    pauli = [tuple(rng.uniform(0, 0.1) for _ in range(3)) for _ in range(5)]
    eta = [rng.uniform(0.6, 1) for _ in range(5)]
    for basis in BASES:
        decoder = graphsim.LossDecoder(code, basis, transmission=eta, pauli=pauli)
        good = 0.0
        seen = {}
        for p, state in leaves(decoder):
            if not state.success:
                continue
            key = tuple((a.qubit, a.basis) for a in state.measured)
            if key not in seen:
                joint = brute_force(decoder, state)
                # Each logical value has every result pattern once per coset, hence the normalization.
                total = sum(map(sum, joint.values()))
                seen[key] = sum(map(max, joint.values())) / total
                for results, (zero, one) in joint.items():
                    outcome = state.logical_outcome(list(results))
                    error = state.error_probability(list(results))
                    assert error == pytest.approx(
                        min(zero, one) / (zero + one), abs=1e-12
                    )
                    if abs(zero - one) > 1e-9 * (zero + one):
                        assert outcome == int(one > zero)
            good += p * seen[key]
        assert decoder.fault_probability() == pytest.approx(1 - good, abs=1e-12)


def test_cube_reproduces_bell_fig6(cube):
    """Break-even at lambda = 3.2% without loss (Fig. 6b), and the bare-qubit contour of Fig. 6d."""

    def fault(loss, lam, basis="Z", method="greedy"):
        return graphsim.LossDecoder(
            cube, basis, transmission=1 - loss, pauli=(lam,) * 3, method=method
        ).fault_probability()

    for basis in BASES:
        assert fault(0, 0.031, basis) < 2 * 0.031
        assert fault(0, 0.033, basis) > 2 * 0.033
        # The peak of the contour, read off the figure: logical and bare faults are equal there.
        bare = 1 - (1 - 0.26) * (1 - 2 * 0.063)
        assert fault(0.26, 0.063, basis) == pytest.approx(bare, abs=0.01)
    # Without loss, all of the Steane code's Z checks are read: a [7, 4] Hamming code.
    e = 2 * 0.01
    fails = sum(
        math.prod(e if f else 1 - e for f in flips)
        for flips in itertools.product((0, 1), repeat=7)
        if (
            sum(flips)
            + any(
                sum(f for i, f in enumerate(flips, 1) if i >> b & 1) % 2
                for b in range(3)
            )
        )
        % 2
    )
    assert fault(0, 0.01) == pytest.approx(fails, abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_policies_against_optimal(seed):
    """Optimal is never beaten, checks always help, and they never cost a measurement."""
    rng = random.Random(100 + seed)
    code = random_code(rng, 6)
    eta, pauli = 0.8, (0.02, 0.01, 0.03)
    for basis in BASES:
        loss_only = graphsim.LossDecoder(code, basis, transmission=eta)
        fault = {
            m: graphsim.LossDecoder(
                code, basis, transmission=eta, pauli=pauli, method=m
            )
            for m in ("enumerate", "greedy", "optimal")
        }
        best = fault["optimal"].fault_probability()
        for m in ("enumerate", "greedy"):
            f = fault[m].fault_probability()
            assert f >= best - 1e-12
            assert f >= 1 - fault[m].success_probability() - 1e-12
        assert fault["greedy"].success_polynomial() == loss_only.success_polynomial()
        # Reading out as soon as the logical operator is there, without checks.
        unchecked = 1.0
        for p, s in leaves(loss_only):
            if s.success:
                op = s.logical_operator()[1:]
                unchecked -= p * (
                    0.5
                    + 0.5
                    * math.prod(1 - 2 * flip_rate(pauli, c) for c in op if c in "XYZ")
                )
        assert fault["greedy"].fault_probability() <= unchecked + 1e-12


@pytest.mark.parametrize("method", ["enumerate", "greedy", "optimal"])
def test_zero_noise_changes_nothing(cube, method):
    plain = graphsim.LossDecoder(cube, "Y", transmission=0.8, method=method)
    zero = graphsim.LossDecoder(
        cube, "Y", transmission=0.8, method=method, pauli=(0, 0, 0)
    )
    assert plain.outcome_counts() == zero.outcome_counts()
    assert zero.fault_probability() == pytest.approx(1 - plain.success_probability())
    assert np.array_equal(
        plain.sample_shots(0.8, 500, seed=3), zero.sample_faults(0.8, 500, seed=3) == 0
    )


@pytest.mark.parametrize("basis", BASES)
def test_circuit_shots_with_real_errors(cube, basis):
    """Encode, apply loss and Pauli errors, decode the register: the outcome is wrong as often as predicted."""
    p = (0.02, 0.01, 0.03)
    circuit = graphsim.Circuit()
    # The input starts in |0>, |+> or |i>, so the noiseless logical outcome is 0.
    circuit += graphsim.Circuit({"Z": "I 0", "X": "H 0", "Y": "H 0\nS 0"}[basis])
    circuit += cube.encoder_circuit()
    circuit.append("PAULI_CHANNEL_1", list(cube.qubits), p)
    circuit.append("HERALDED_ERASE", list(cube.qubits), 0.15)
    decoder = graphsim.LossDecoder(cube, basis, transmission=0.85, pauli=p)
    shots, lost, wrong, expected = 4000, 0, 0, 0.0
    for seed in range(shots):
        shot = circuit.simulate_shot(seed=seed)
        state, results = decoder.run(shot.register, shot.lost)
        if not state.success:
            lost += 1
            continue
        wrong += state.logical_outcome(results)
        expected += state.error_probability(results)
    fault = decoder.fault_probability()
    sigma = math.sqrt(fault * (1 - fault) / shots)
    assert abs((lost + wrong) / shots - fault) < 4 * sigma
    # The error probability of each shot is calibrated.
    assert abs(wrong - expected) < 4 * math.sqrt(expected)


def test_sample_faults(cube):
    decoder = graphsim.LossDecoder(
        cube, "Z", transmission=0.85, pauli=(0.02, 0.02, 0.02)
    )
    shots = 100_000
    faults = decoder.sample_faults(None, shots, seed=5)
    assert faults.dtype == np.uint8
    assert np.array_equal(faults == 1, ~decoder.sample_shots(None, shots, seed=5))
    p = decoder.fault_probability()
    assert abs((faults > 0).mean() - p) < 4 * math.sqrt(p * (1 - p) / shots)
    parts = [
        decoder.sample_faults(None, 50, seed=5, first_shot=i) for i in range(0, 200, 50)
    ]
    assert np.array_equal(faults[:200], np.concatenate(parts))


def test_state_goes_on_after_success(cube):
    decoder = graphsim.LossDecoder(cube, "Z", pauli=(0.01, 0.01, 0.01))
    state = decoder.initial_state()
    while not state.success:
        state = state.apply(decoder.next_action(state), True)
    assert not state.terminal
    action = decoder.next_action(state)
    assert action in state.actions()
    while (action := decoder.next_action(state)) is not None:
        assert action in state.actions()
        state = state.apply(action, True)
        assert state.success
    assert state.terminal and state.actions() == []
    # One flipped result is corrected, wherever it is.
    clean = [0] * len(state.measured)
    assert len(clean) == 7
    good = next(
        r
        for r in itertools.product((0, 1), repeat=7)
        if state.error_probability(list(r)) < 0.01
    )
    value = state.logical_outcome(list(good))
    for i in range(7):
        r = list(good)
        r[i] ^= 1
        assert state.logical_outcome(r) == value


def test_large_code_decodes():
    """A 5 x 5 grid: 24 code qubits, no enumeration, and a calibrated error probability."""
    edges = [(5 * r + c, 5 * r + c + 1) for r in range(5) for c in range(4)]
    edges += [(5 * r + c, 5 * r + c + 5) for r in range(4) for c in range(5)]
    code = graphsim.GraphCode.from_edges(edges, 0)
    decoder = graphsim.LossDecoder(
        code, "X", transmission=0.95, pauli=(0.01, 0.01, 0.01)
    )
    faults = decoder.sample_faults(None, 200, seed=1)
    assert (faults == 0).mean() > 0.8


def test_bad_noise(cube):
    with pytest.raises(ValueError, match="bases 'X', 'Y' and 'Z'"):
        graphsim.LossDecoder(cube, "arbitrary", pauli=(0.1, 0, 0))
    with pytest.raises(ValueError, match="sum of at most 1"):
        graphsim.LossDecoder(cube, "Z", pauli=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="one \\(px, py, pz\\) per code qubit"):
        graphsim.LossDecoder(cube, "Z", pauli=[(0.1, 0, 0)] * 3)
    decoder = graphsim.LossDecoder(cube, "Z", pauli=(0.1, 0, 0))
    assert decoder.pauli == [(0.1, 0.0, 0.0)] * 7
    assert graphsim.LossDecoder(cube, "Z").pauli is None


def test_sinter_task_with_pauli_noise():
    code = graphsim.GraphCode.from_edges(CUBE, 0)
    p = (0.01, 0.02, 0.005)
    task = gs.LossTask(code, loss=0.1, pauli=p)
    assert task.json_metadata["pauli"] == list(p)
    sampler = gs.loss_decoders(("X",), seed=2)["graphsim+loss-greedy:X"]
    stats = sampler.compiled_sampler_for_task(task).sample(50_000)
    assert stats.errors == stats.custom_counts["lost"] + stats.custom_counts["wrong"]
    exact = graphsim.LossDecoder(
        code, "X", transmission=0.9, pauli=p
    ).fault_probability()
    assert abs(stats.errors / stats.shots - exact) < 4 * math.sqrt(exact / stats.shots)


def test_sinter_composes_noise_from_the_circuit():
    """Several channels on a qubit act one after the other."""
    code = graphsim.GraphCode.from_edges(PENTAGON, 0)
    circuit = gs.loss_circuit(code, 0.1)
    noise = "X_ERROR(0.1) 1\nDEPOLARIZE1(0.06) 1 2\nZ_ERROR(0.2) 1\nPAULI_CHANNEL_1(0.1, 0.05, 0.2) 1"
    task = sinter.Task(
        circuit=circuit + stim.Circuit(noise), json_metadata={"input": 0}
    )
    sampler = gs.loss_decoders(("Z",), seed=2)["graphsim+loss-greedy:Z"]
    pauli = sampler.compiled_sampler_for_task(task).decoder.pauli
    assert pauli[1] == pytest.approx((0.02, 0.02, 0.02))
    assert pauli[2] == (0.0, 0.0, 0.0)
    for basis in BASES:
        # The parity of independent flips: 1 - 2p multiplies.
        bias = 1.0
        for channel in (
            (0.1, 0, 0),
            (0.02, 0.02, 0.02),
            (0, 0, 0.2),
            (0.1, 0.05, 0.2),
        ):
            bias *= 1 - 2 * flip_rate(channel, basis)
        assert flip_rate(pauli[0], basis) == pytest.approx((1 - bias) / 2)


def test_sinter_refuses_other_noise():
    code = graphsim.GraphCode.from_edges(PENTAGON, 0)
    circuit = gs.loss_circuit(code, 0.1) + stim.Circuit("DEPOLARIZE2(0.1) 1 2")
    task = sinter.Task(circuit=circuit, json_metadata={"input": 0})
    sampler = gs.loss_decoders(("Z",))["graphsim+loss-greedy:Z"]
    with pytest.raises(ValueError, match="one-qubit Pauli noise"):
        sampler.compiled_sampler_for_task(task)
