"""ConcatenatedCode and ConcatenatedDecoder.

The layered decoder is compared with the flattened code (its stabilizers, its
exact maximum-likelihood correction and noisy circuit shots), with Monte Carlo,
and with the thresholds of Bell et al. (PRX Quantum 4, 020328, Fig. 7).
"""

import math

import numpy as np
import pytest

import graphsim as gs

CUBE = [(a, a ^ (1 << b)) for a in range(8) for b in range(3) if a < a ^ (1 << b)]
PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]


def code(edges, layers=1):
    return gs.ConcatenatedCode([gs.GraphCode.from_edges(edges, input=0)] * layers)


def decoder(c, basis="Z", loss=0.0, lam=0.0, **options):
    return gs.ConcatenatedDecoder(
        c, basis, transmission=1 - loss, pauli=(lam,) * 3, **options
    )


def close(count, shots, p, sigmas=5):
    return abs(count / shots - p) < sigmas * math.sqrt(max(p * (1 - p), 1e-9) / shots)


# ----- the code -----


def test_flatten_multiplies_sizes_and_distances():
    c = gs.ConcatenatedCode([code(CUBE).layers[0], code(PENTAGON).layers[0]])
    assert c.n == 28
    flat = c.flatten()
    assert (flat.n, flat.k, list(flat.inputs)) == (28, 1, [0])
    assert list(flat.qubits) == list(range(1, 29))
    assert code(PENTAGON).flatten().distance() == 2
    assert code(PENTAGON, 2).flatten().distance() == 4


def test_one_layer_is_the_code_itself():
    flat = code(CUBE).flatten()
    assert (
        flat.register.stabilizer_list()
        == code(CUBE).layers[0].register.stabilizer_list()
    )


# ----- one layer is LossDecoder -----


@pytest.mark.parametrize("messages", ["shot", "average"])
@pytest.mark.parametrize("method", ["greedy", "enumerate", "optimal"])
def test_one_layer_matches_loss_decoder(method, messages):
    single = gs.LossDecoder(
        code(CUBE).layers[0],
        "X",
        method=method,
        transmission=0.8,
        pauli=(0.01, 0.02, 0.03),
    )
    layered = gs.ConcatenatedDecoder(
        code(CUBE),
        "X",
        transmission=0.8,
        pauli=(0.01, 0.02, 0.03),
        method=method,
        messages=messages,
    )
    assert layered.success_probability() == pytest.approx(single.success_probability())
    assert layered.fault_probability() == pytest.approx(single.fault_probability())


# ----- two and more layers -----


@pytest.mark.parametrize("basis", "XYZ")
def test_average_messages_match_monte_carlo(basis):
    d = decoder(code(CUBE, 2), basis, loss=0.25, lam=0.01, messages="average")
    shots = 40_000
    faults = d.sample_faults(shots, seed=2)
    assert close((faults == 1).sum(), shots, 1 - d.success_probability())
    assert close((faults > 0).sum(), shots, d.fault_probability())


@pytest.mark.parametrize("basis", "XYZ")
def test_losing_is_the_same_for_both_messages_without_errors(basis):
    c = code(PENTAGON, 3)
    shot = decoder(c, basis, loss=0.3)
    average = decoder(c, basis, loss=0.3, messages="average")
    assert shot.success_probability() == average.success_probability()
    np.testing.assert_array_equal(
        shot.sample_faults(500, seed=1), average.sample_faults(500, seed=1)
    )


def run_circuit_shots(c, basis, loss, lam, shots):
    """Decode circuit shots of the flattened code: (lost, wrong, expected wrong)."""
    flat = c.flatten()
    prepare = {"X": "H 0", "Y": "H 0\nS 0", "Z": "I 0"}[basis]
    circuit = gs.Circuit(prepare)
    circuit += flat.encoder_circuit()
    qubits = list(flat.qubits)
    circuit.append("PAULI_CHANNEL_1", qubits, (lam,) * 3)
    circuit.append("HERALDED_ERASE", qubits, loss)
    d = decoder(c, basis, loss=loss, lam=lam)
    lost = wrong = 0
    expected = 0.0
    for seed in range(shots):
        shot = circuit.simulate_shot(seed=seed)
        register, gone = shot.register, shot.lost  # each access makes a copy

        def measure(i, b, register=register, gone=gone):
            return None if gone[i + 1] else register.measure(i + 1, b)

        result = d.decode(measure)
        if not result.success:
            assert result.outcome is None and result.error_probability is None
            lost += 1
            continue
        wrong += result.outcome  # the input was the +1 eigenstate
        expected += result.error_probability
    return d, lost, wrong, expected


@pytest.mark.parametrize("basis", "XYZ")
@pytest.mark.parametrize(
    ("edges", "loss", "lam"), [(PENTAGON, 0.15, 0.03), (CUBE, 0.2, 0.03)]
)
def test_circuit_shots_of_the_flattened_code(edges, loss, lam, basis):
    shots = 1000
    d, lost, wrong, expected = run_circuit_shots(
        code(edges, 2), basis, loss, lam, shots
    )
    faults = d.sample_faults(100_000, seed=9)
    assert close(lost, shots, (faults == 1).mean())
    assert close(wrong, shots, (faults == 2).mean())
    # The reported error probabilities are calibrated.
    assert abs(wrong - expected) < 5 * math.sqrt(expected)


def test_noiseless_decoding_is_right():
    _, lost, wrong, _ = run_circuit_shots(code(CUBE, 2), "Y", 0.0, 0.0, 20)
    assert (lost, wrong) == (0, 0)


def test_shot_messages_are_the_exact_posterior():
    """With flips and no loss, compare with the correction of the flattened code itself."""
    c = code(PENTAGON, 2)
    d = decoder(c, "Z", lam=0.03)
    flat = c.flatten()
    whole = gs.LossDecoder(flat, "Z", transmission=1.0, pauli=(0.03,) * 3)
    rng = np.random.default_rng(4)
    for seed in range(30):
        circuit = gs.Circuit("I 0")
        circuit += flat.encoder_circuit()
        register = circuit.simulate_shot(seed=seed).register
        asked = {}

        def measure(i, b, register=register, asked=asked):
            asked[i + 1] = (b, register.measure(i + 1, b) ^ int(rng.random() < 0.06))
            return asked[i + 1][1]

        result = d.decode(measure)
        state = whole.initial_state()
        for q, (b, _) in asked.items():
            state = state.measure(q, b)
        results = [bit for _, bit in asked.values()]
        if result.error_probability < 0.5 - 1e-9:  # not a tie
            assert state.logical_outcome(results) == result.outcome
        assert state.error_probability(results) == pytest.approx(
            result.error_probability, abs=1e-9
        )


def test_shots_do_not_depend_on_batches():
    d = decoder(code(CUBE, 3), loss=0.2, lam=0.03)
    whole = d.sample_faults(300, seed=5)
    fresh = decoder(code(CUBE, 3), loss=0.2, lam=0.03)
    parts = [fresh.sample_faults(100, seed=5, first_shot=i) for i in (200, 0, 100)]
    np.testing.assert_array_equal(whole, np.concatenate([parts[1], parts[2], parts[0]]))


# ----- Bell et al., Fig. 7 -----


@pytest.mark.parametrize(("loss", "better"), [(0.48, True), (0.52, False)])
def test_loss_threshold_is_one_half(loss, better):
    lost = [
        1 - decoder(code(CUBE, k), loss=loss, messages="average").success_probability()
        for k in (1, 2, 3, 4)
    ]
    assert (np.diff(lost) < 0).all() == better
    assert (np.diff(lost) > 0).all() != better


def test_error_threshold_with_average_messages():
    def faults(lam):
        return [
            decoder(code(CUBE, k), lam=lam, messages="average").fault_probability()
            for k in (1, 2, 3, 4)
        ]

    assert (np.diff([2 * 0.031, *faults(0.031)]) < 0).all()
    assert (np.diff([2 * 0.034, *faults(0.034)]) > 0).all()


def test_shot_messages_raise_the_error_threshold():
    """At 4.5% the paper's messages make things worse with every layer, those of a shot better."""
    shots = 2000
    rates = [
        (decoder(code(CUBE, k), lam=0.045).sample_faults(shots, seed=k) > 0).mean()
        for k in (1, 3)
    ]
    average = [
        decoder(code(CUBE, k), lam=0.045, messages="average").fault_probability()
        for k in (1, 3)
    ]
    assert average[1] > average[0]
    assert rates[1] < rates[0] - 0.03


# ----- arguments -----


def test_bad_arguments():
    c = code(PENTAGON, 2)
    with pytest.raises(ValueError, match="at least one layer"):
        gs.ConcatenatedCode([])
    with pytest.raises(ValueError, match="one logical qubit"):
        gs.ConcatenatedCode([gs.GraphCode(c.layers[0].register, inputs=[0, 1])])
    with pytest.raises(ValueError, match="basis"):
        gs.ConcatenatedDecoder(c, "arbitrary")
    with pytest.raises(ValueError, match="messages"):
        gs.ConcatenatedDecoder(c, "X", messages="both")
    with pytest.raises(ValueError, match="transmission"):
        gs.ConcatenatedDecoder(c, "X", transmission=1.2)
    with pytest.raises(ValueError, match="px, py and pz"):
        gs.ConcatenatedDecoder(c, "X", pauli=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="method"):
        gs.ConcatenatedDecoder(c, "X", method="fastest")
    with pytest.raises(RuntimeError, match="average"):
        gs.ConcatenatedDecoder(c, "X", pauli=(0.01,) * 3).fault_probability()
