"""Tests for the Pauli-frame samplers (compile_sampler, compile_detector_sampler).

* Statistics: records follow the same distribution as GraphSim's exact
  per-shot simulation (Circuit.simulate_shot), for hand-picked noisy circuits,
  classical feedback and random circuits using every instruction.
* Reproducibility: a seed gives the same records whatever the batch size, and
  the same records on every machine (pinned by a checksum).

test_circuit.py also checks the samplers against Stim's.
"""

import hashlib
import random

import numpy as np
import pytest
import stim
from test_circuit import NOISY_CIRCUITS, SINGLE_QUBIT_GATES, assert_same_distribution

import graphsim

SHOTS = 20_000


def exact_samples(c, shots):
    return np.array([c.simulate_shot(seed).measurements for seed in range(shots)])


FEEDBACK_CIRCUITS = [
    "H 0\nM 0\nCX rec[-1] 1\nM 1",
    "H 0 1\nM 0\nCZ rec[-1] 1\nMX 1",
    "H 0 1\nM 0\nCY rec[-1] 1\nMX 1\nM 1",
    "H 0 2\nX_ERROR(0.2) 0\nM 0 2\nCX rec[-2] 1 rec[-1] 3\nDEPOLARIZE1(0.1) 1\nM 1 3",
    # Feedback inside a loop, on results flipped by noise.
    "REPEAT 3 {\n  H 0\n  M(0.1) 0\n  CX rec[-1] 1\n}\nM 1",
]


@pytest.mark.parametrize("text", NOISY_CIRCUITS + FEEDBACK_CIRCUITS)
def test_matches_exact_simulation(text):
    c = graphsim.Circuit(text)
    assert_same_distribution(
        c.compile_sampler(seed=3).sample(SHOTS), exact_samples(c, SHOTS)
    )


def random_circuit(rng, n=4, length=14, max_measurements=6):
    """A random circuit on n qubits, using every kind of instruction."""
    lines, measured = [], 0
    q = lambda k: rng.sample(range(n), k)  # noqa: E731
    while len(lines) < length:
        kind = rng.choice(
            [
                "1q",
                "1q",
                "2q",
                "2q",
                "noise",
                "measure",
                "reset",
                "pair",
                "mpp",
                "feedback",
            ]
        )
        if kind == "1q":
            lines.append(f"{rng.choice(SINGLE_QUBIT_GATES)} {q(1)[0]}")
        elif kind == "2q":
            a, b = q(2)
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ', 'SWAP'])} {a} {b}")
        elif kind == "noise":
            a, b = q(2)
            lines.append(
                rng.choice(
                    [
                        f"X_ERROR(0.1) {a}",
                        f"DEPOLARIZE1(0.2) {a}",
                        f"PAULI_CHANNEL_1(0.05, 0.1, 0.15) {a}",
                        f"DEPOLARIZE2(0.2) {a} {b}",
                        f"E(0.15) X{a} Z{b}\nELSE_CORRELATED_ERROR(0.2) Y{b}",
                    ]
                )
            )
        elif kind == "reset":
            lines.append(f"{rng.choice(['R', 'RX', 'RY'])} {q(1)[0]}")
        elif measured >= max_measurements:
            continue
        elif kind == "measure":
            gate = rng.choice(["M", "MX", "MY", "MR", "MRX", "MRY", "M(0.1)"])
            lines.append(f"{gate} {rng.choice(['', '!'])}{q(1)[0]}")
            measured += 1
        elif kind == "pair":
            a, b = q(2)
            lines.append(f"{rng.choice(['MXX', 'MYY', 'MZZ'])} {a} {b}")
            measured += 1
        elif kind == "mpp":
            qs = q(rng.randint(1, 3))
            lines.append("MPP " + "*".join(rng.choice("XYZ") + str(k) for k in qs))
            measured += 1
        elif measured and kind == "feedback":
            gate = rng.choice(["CX", "CY", "CZ"])
            lines.append(f"{gate} rec[-{rng.randint(1, measured)}] {q(1)[0]}")
        if kind in ("measure", "pair") and rng.random() < 0.3:
            lines.append(
                rng.choice(
                    [
                        "HERALDED_ERASE(0.2)",
                        "HERALDED_PAULI_CHANNEL_1(0.05, 0.05, 0.1, 0.1)",
                    ]
                )
                + f" {q(1)[0]}"
            )
            measured += 1
    lines.append("M " + " ".join(map(str, range(n))))
    return "\n".join(lines)


@pytest.mark.parametrize("k", range(30))
def test_random_circuits_match_exact_simulation(k):
    text = random_circuit(random.Random(k))
    c = graphsim.Circuit(text)
    assert stim.Circuit(text) == stim.Circuit(str(c))
    shots = 10_000
    assert_same_distribution(
        c.compile_sampler(seed=k).sample(shots), exact_samples(c, shots)
    )


def test_noisy_surface_code_detection_rates_match_stim():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
        before_round_data_depolarization=0.01,
    )
    shots = 20_000
    ours = (
        graphsim.Circuit(str(c))
        .compile_detector_sampler(seed=4)
        .sample(shots, append_observables=True)
    )
    theirs = c.compile_detector_sampler(seed=4).sample(shots, append_observables=True)
    ma, mb = ours.mean(axis=0), theirs.mean(axis=0)
    p = (ma + mb) / 2
    sigma = np.sqrt(p * (1 - p) * 2 / shots)
    assert np.all(np.abs(ma - mb) <= 5 * sigma + 1e-3)
    # Pairs of detectors that fire together, which a frame sampler must get
    # right through the noise's propagation.
    ca = (ours.T.astype(float) @ ours) / shots
    cb = (theirs.T.astype(float) @ theirs) / shots
    p = (ca + cb) / 2
    sigma = np.sqrt(p * (1 - p) * 2 / shots)
    assert np.all(np.abs(ca - cb) <= 5 * sigma + 1e-3)


# Every kind of noise, loss, Pauli product measurements and feedback.
MIXED = """
H 0 2 4 6
CZ 0 1 2 3
HERALDED_ERASE(0.05) 1
HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
Z_ERROR(0.05) 1
MPP X1*X2 Z1*Z2
X_ERROR(0.2) 4
M 4 6
CX rec[-2] 5 rec[-1] 7
DEPOLARIZE2(0.1) 5 7
E(0.1) X0 Z3
ELSE_CORRELATED_ERROR(0.2) Y3
MX(0.05) 0
M 3 5 7
"""


@pytest.mark.parametrize("split", [[40], [10, 10, 10, 10], [1] * 40, [3, 17, 20]])
def test_seed_does_not_depend_on_batching(split):
    # Each call to sample() starts a new block of 64 shots, and each block
    # has its own generator, so calls of whole blocks give the same rows as
    # one big call, whatever batch sizes they use.
    c = graphsim.Circuit(MIXED)
    whole = c.compile_sampler(seed=9).sample(64 * 40)
    s = c.compile_sampler(seed=9)
    parts = np.concatenate([s.sample(64 * k) for k in split])
    assert np.array_equal(whole, parts)


def test_detector_sampler_does_not_depend_on_batching():
    c = graphsim.Circuit(
        str(
            stim.Circuit.generated(
                "repetition_code:memory",
                distance=3,
                rounds=4,
                after_clifford_depolarization=0.05,
            )
        )
    )
    whole = c.compile_detector_sampler(seed=2).sample(64 * 20, append_observables=True)
    s = c.compile_detector_sampler(seed=2)
    parts = np.concatenate([s.sample(64, append_observables=True) for _ in range(20)])
    assert np.array_equal(whole, parts)


def test_seed_gives_the_same_records_on_every_machine():
    # The generator and every probability comparison are exact integer or
    # IEEE arithmetic, so this checksum holds on every platform. It changes
    # only if the sampler's draw order does, which then needs a note in the
    # changelog.
    rows = graphsim.Circuit(MIXED).compile_sampler(seed=1234).sample(1000)
    digest = hashlib.sha256(np.packbits(rows).tobytes()).hexdigest()
    assert digest == "43f31f4046d9c39a62982a90a0fb96113db805507060f56052bc5940ffb7bdb4"


def test_empty_and_zero_shots():
    assert graphsim.Circuit("H 0").compile_sampler(seed=1).sample(5).shape == (5, 0)
    assert graphsim.Circuit("M 0").compile_sampler(seed=1).sample(0).shape == (0, 1)
    assert graphsim.Circuit("").compile_sampler(seed=1).sample(3).shape == (3, 0)


@pytest.mark.parametrize("shots", [1, 64, 1000, 1100])
def test_bit_packed_matches_unpacked(shots):
    # More than 64 measurements and detectors, and not a multiple of 8, with
    # some reference results 1.
    c = graphsim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=3,
                rounds=9,
                after_clifford_depolarization=0.02,
                before_measure_flip_probability=0.2,
            )
        )
        + "\nX 0\nM 0 1 0\nDETECTOR rec[-1] rec[-3]"
    )

    def pack(rows):
        return np.packbits(rows, axis=1, bitorder="little")

    rows = c.compile_sampler(seed=5).sample(shots)
    packed = c.compile_sampler(seed=5).sample(shots, bit_packed=True)
    assert rows.shape == (shots, c.num_measurements)
    assert rows[:, -1].all()
    assert np.array_equal(packed, pack(rows))

    def detectors(**options):
        return c.compile_detector_sampler(seed=5).sample(shots, **options)

    det, obs = detectors(separate_observables=True)
    both = np.concatenate([det, obs], axis=1)
    assert np.array_equal(detectors(), det)
    assert np.array_equal(detectors(append_observables=True), both)
    assert np.array_equal(detectors(bit_packed=True), pack(det))
    assert np.array_equal(
        detectors(append_observables=True, bit_packed=True), pack(both)
    )
    det_packed, obs_packed = detectors(separate_observables=True, bit_packed=True)
    assert np.array_equal(det_packed, pack(det))
    assert np.array_equal(obs_packed, pack(obs))
