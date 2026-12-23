"""Tests for graphsim.Circuit, checked against Stim.

* Text: every circuit prints back to text that Stim parses to the same
  circuit, and GraphSim and Stim agree on qubit, measurement, detector and
  observable counts.
* Gates: each single- and two-qubit Clifford acts like Stim's.
* Measurements: random noiseless circuits are replayed in Stim's tableau
  simulator, post-selected on GraphSim's outcomes. Every outcome Stim says is
  determined must match, and the final states must be equal.
* Noise: outcome frequencies of small noisy circuits match Stim's samplers.
"""

import math
from collections import Counter

import numpy as np
import pytest
import stim
from hypothesis import given, settings
from hypothesis import strategies as st

import graphsim

SINGLE_QUBIT_GATES = sorted(
    g.name for g in stim.gate_data().values() if g.is_unitary and g.is_single_qubit_gate
)
TWO_QUBIT_GATES = ["CX", "CY", "CZ", "SWAP"]


def assert_same_as_stim(text):
    ours = graphsim.Circuit(text)
    theirs = stim.Circuit(text)
    assert stim.Circuit(str(ours)) == theirs
    assert graphsim.Circuit(str(ours)) == ours
    assert ours.num_qubits == theirs.num_qubits
    assert ours.num_measurements == theirs.num_measurements
    assert ours.num_detectors == theirs.num_detectors
    assert ours.num_observables == theirs.num_observables


# ---- Text format ---------------------------------------------------------


ROUND_TRIP_TEXTS = [
    "H 0\nCNOT 0 1\nM 0 !1",
    "MPP X0*X1 Z0*Z1 !Y2*Z3\nMXX 0 1\nMZZ !2 3",
    "R 0 1\nX_ERROR(0.125) 0\nM(0.01) 0\nDETECTOR(1, 2.5, 0) rec[-1]",
    "E(0.1) X0 Z1\nELSE_CORRELATED_ERROR(0.2) Y2\nCORRELATED_ERROR(0.05) Z3",
    "HERALDED_ERASE(0.1) 0 1\nHERALDED_PAULI_CHANNEL_1(0.1, 0, 0, 0.1) 2",
    "PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0\nPAULI_CHANNEL_2("
    + ", ".join(["0.01"] * 15)
    + ") 0 1\nDEPOLARIZE1(0.1) 0\nDEPOLARIZE2(0.1) 0 1",
    "QUBIT_COORDS(0, 1) 0\nREPEAT 3 {\n    H 0\n    MR 0\n    DETECTOR rec[-1]\n"
    "    SHIFT_COORDS(0, 0, 1)\n    TICK\n}\nOBSERVABLE_INCLUDE(2) rec[-1]",
    "REPEAT 2 {\n    REPEAT 3 {\n        M 0\n    }\n    DETECTOR rec[-1] rec[-2]\n}",
    "h 0  # comments and lower case\n\nsqrt_z 1\nMRX 0\nRY 1\nMY 1\nMRY 0",
    "H[my tag] 0\nI 0 1",
    "MPP(0.01) X0*Y1*Z2",
    " ".join(["H"] + [str(i) for i in range(5)]),
]


@pytest.mark.parametrize("text", ROUND_TRIP_TEXTS)
def test_round_trip_matches_stim(text):
    assert_same_as_stim(text)


@pytest.mark.parametrize("gate", SINGLE_QUBIT_GATES + TWO_QUBIT_GATES)
def test_every_gate_round_trips(gate):
    assert_same_as_stim(f"{gate} 0 1 2 3")


@pytest.mark.parametrize(
    "task", ["surface_code:rotated_memory_z", "repetition_code:memory"]
)
def test_generated_circuits_round_trip(task):
    c = stim.Circuit.generated(
        task,
        distance=3,
        rounds=4,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
        before_round_data_depolarization=0.01,
    )
    assert_same_as_stim(str(c))


def test_fuses_like_stim():
    text = (
        "H 0\nH 1\nDETECTOR rec[-1]\nDETECTOR rec[-1]\nX_ERROR(0.1) 0\nX_ERROR(0.2) 1"
    )
    c = graphsim.Circuit("M 0\n" + text)
    assert len(c) == len(stim.Circuit("M 0\n" + text))


@pytest.mark.parametrize(
    "text",
    [
        "NOT_A_GATE 0",
        "SPP X0",  # a Stim instruction GraphSim does not support (yet)
        "CX 0",
        "CX 0 0",
        "H !0",
        "H rec[-1]",
        "M X0",
        "DETECTOR 0",
        "X_ERROR 0",
        "X_ERROR(1.5) 0",
        "DEPOLARIZE1(0.8) 0",
        "PAULI_CHANNEL_1(0.5, 0.5, 0.5) 0",
        "MPP X0*Z0",
        "MPP X0*",
        "MPP *X0",
        "REPEAT 0 {\nH 0\n}",
        "REPEAT 2 {\nH 0",
        "}",
        "H sweep[0]",
        "OBSERVABLE_INCLUDE(0.5) rec[-1]",
        "M 0\nCX 0 rec[-1]",  # feedback controls only, except for CZ
        "M 0\nCY 0 rec[-1]",
        "M 0\nSWAP rec[-1] 0",
        "M 0 1\nCZ rec[-1] rec[-2]",
        "M 0\nCX !rec[-1] 1",
        "H 0\nELSE_CORRELATED_ERROR(0.1) X0",
    ],
)
def test_rejects_invalid_text(text):
    with pytest.raises(ValueError):
        graphsim.Circuit(text)


# Targets are packed into 32 bits. Stim's own limit is 2**24 - 1, so every
# circuit it can hold still fits.
MAX_TARGET = 2**26 - 1


@pytest.mark.parametrize("text", ["{}", "!{}", "X{}", "!Y{}", "Z{}"])
def test_largest_qubit_index(text):
    target = graphsim.GateTarget(text.format(MAX_TARGET))
    assert target.value == MAX_TARGET
    assert str(target) == text.format(MAX_TARGET)
    for q in (MAX_TARGET + 1, 2**32, 2**64 - 1):
        with pytest.raises(ValueError, match=f"Qubit index {q} is too large"):
            graphsim.GateTarget(text.format(q))


def test_qubit_index_limit_in_circuits():
    assert graphsim.Circuit(f"H {MAX_TARGET}").num_qubits == MAX_TARGET + 1
    for make in (
        lambda q: graphsim.Circuit(f"H {q}"),
        lambda q: graphsim.Circuit(f"MPP X0*Z{q}"),
        lambda q: graphsim.Circuit().append("H", [q]),
        lambda q: graphsim.target_x(q),
    ):
        with pytest.raises(ValueError, match="is too large"):
            make(MAX_TARGET + 1)


def test_furthest_lookback():
    assert graphsim.target_rec(-MAX_TARGET).value == -MAX_TARGET
    assert str(graphsim.GateTarget(f"rec[-{MAX_TARGET}]")) == f"rec[-{MAX_TARGET}]"
    with pytest.raises(ValueError, match="goes back too far"):
        graphsim.target_rec(-MAX_TARGET - 1)
    for back in (MAX_TARGET + 1, 2**63 + 1, 2**64 - 1):
        with pytest.raises(ValueError, match="goes back too far"):
            graphsim.Circuit(f"M 0\nDETECTOR rec[-{back}]")


def test_lookback_past_start_raises():
    c = graphsim.Circuit("M 0\nDETECTOR rec[-2]")
    with pytest.raises(IndexError):
        c.simulate_shot(0)


@pytest.mark.parametrize(
    "text",
    [
        "X 0\nM 0\nCX rec[-1] 1\nM 1",
        "M 0\nCX rec[-1] 1\nM 1",
        "H 0\nM 0\nCX rec[-1] 1\nM 1",
        "H 0 1\nM 0\nCZ rec[-1] 1\nMX 1",
        "H 0 1\nM 0\nCZ 1 rec[-1]\nMX 1",
        "H 0\nM 0\nCY rec[-1] 1\nM 1",
        "H 0 1\nM 0\nCY rec[-1] 1\nMX 1",
        "H 0\nM 0\nCX rec[-1] 1 rec[-1] 2\nM 1 2",
        "H 0 2\nM 0\nCX 2 3 rec[-1] 1\nM 1 3",
        "H 0 2\nM 0 2\nCX rec[-2] 1 rec[-1] 3\nM 1 3",
    ],
)
@pytest.mark.parametrize("seed", range(4))
def test_feedback_matches_stim(text, seed):
    # Classically controlled Paulis. Every measurement after the feedback is
    # determined by the earlier outcomes, so some Stim shot gives exactly
    # GraphSim's record, and only a correct one can.
    c = graphsim.Circuit(text)
    assert stim.Circuit(str(c)) == stim.Circuit(text)
    record = c.simulate_shot(seed).measurements.tolist()
    sampler = stim.Circuit(text).compile_sampler(seed=seed)
    shots = sampler.sample(64).astype(int).tolist()
    assert record in shots


# ---- Python API ------------------------------------------------------------


def test_append_matches_text():
    c = graphsim.Circuit()
    c.append("H", 0)
    c.append("CNOT", [0, 1])
    c.append("X_ERROR", [0, 1], 0.1)
    c.append("PAULI_CHANNEL_1", [2], [0.1, 0.2, 0.3])
    c.append(
        "MPP",
        [
            graphsim.target_x(0),
            graphsim.target_combiner(),
            graphsim.target_x(1),
            graphsim.target_z(0, invert=True),
            graphsim.target_combiner(),
            graphsim.target_pauli(1, "Z"),
        ],
    )
    c.append("M", [graphsim.target_inv(0), 1])
    c.append("MPP", "Y0*Z1 !X2")
    c.append("DETECTOR", [graphsim.target_rec(-1), "rec[-2]"], [1, 2])
    c.append("OBSERVABLE_INCLUDE", graphsim.target_rec(-1), 0)
    expected = graphsim.Circuit(
        """
        H 0
        CX 0 1
        X_ERROR(0.1) 0 1
        PAULI_CHANNEL_1(0.1, 0.2, 0.3) 2
        MPP X0*X1 !Z0*Z1
        M !0 1
        MPP Y0*Z1 !X2
        DETECTOR(1, 2) rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    )
    assert c == expected
    assert stim.Circuit(str(c)) == stim.Circuit(str(expected))


def test_instructions_and_repeat_blocks():
    c = graphsim.Circuit("H 0 1\nREPEAT 2 {\n    M(0.25) !0\n}")
    assert len(c) == 2
    first, block = c
    assert isinstance(first, graphsim.CircuitInstruction)
    assert first.name == "H"
    assert [t.value for t in first.targets_copy()] == [0, 1]
    assert isinstance(block, graphsim.CircuitRepeatBlock)
    assert block.repeat_count == 2
    inner = block.body_copy()[0]
    assert inner.gate_args_copy() == [0.25]
    assert inner.targets_copy() == [graphsim.target_inv(0)]
    assert c[-1].name == "REPEAT"

    rebuilt = graphsim.Circuit()
    for item in c:
        rebuilt.append(item)
    assert rebuilt == c


def test_add_and_multiply():
    a = graphsim.Circuit("H 0")
    b = graphsim.Circuit("M 0")
    assert a + b == graphsim.Circuit("H 0\nM 0")
    assert a * 3 == graphsim.Circuit("REPEAT 3 {\n    H 0\n}")
    assert 1 * a == a
    a += b
    assert a == graphsim.Circuit("H 0\nM 0")


def test_gate_targets():
    t = graphsim.GateTarget("!Y3")
    assert t.is_y_target and t.is_inverted_result_target and t.qubit_value == 3
    assert str(t) == "!Y3"
    r = graphsim.target_rec(-2)
    assert r.is_measurement_record_target and r.value == -2 and r.qubit_value is None
    assert graphsim.GateTarget(4).is_qubit_target
    assert graphsim.target_combiner().is_combiner
    with pytest.raises(ValueError):
        graphsim.target_rec(1)


def test_supported_gates_are_stim_gates():
    stim_names = {name for g in stim.gate_data().values() for name in g.aliases}
    for name in graphsim.supported_gates():
        assert name in stim_names


def test_simulate_shot_is_reproducible():
    c = graphsim.Circuit(
        "H 0 1 2\nDEPOLARIZE1(0.3) 0 1 2\nHERALDED_ERASE(0.3) 1\nMPP X0*X1 Z1*Z2\nM 0 1 2"
    )
    shots = [c.simulate_shot(seed=s) for s in range(20)]
    again = [c.simulate_shot(s) for s in range(20)]
    for a, b in zip(shots, again, strict=True):
        assert np.array_equal(a.measurements, b.measurements)
        assert a.register.stabilizer_list() == b.register.stabilizer_list()
    # Different seeds give different shots.
    assert len({a.measurements.tobytes() for a in shots}) > 1


def test_shot_result_shapes():
    c = graphsim.Circuit(
        "H 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]"
    )
    shot = c.simulate_shot(1)
    assert shot.measurements.dtype == np.bool_
    assert shot.measurements.shape == (2,)
    assert shot.detectors.tolist() == [False]
    assert shot.observables.shape == (2,)
    assert isinstance(shot.register, graphsim.GraphRegister)
    assert shot.register.num_qubits() == 2


def test_sampler_shapes():
    c = graphsim.Circuit(
        "X_ERROR(0.5) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    m = c.compile_sampler(seed=1).sample(7)
    assert m.shape == (7, 2) and m.dtype == np.bool_
    s = c.compile_detector_sampler(seed=1)
    assert s.sample(5).shape == (5, 1)
    assert s.sample(5, append_observables=True).shape == (5, 2)
    det, obs = s.sample(5, separate_observables=True)
    assert det.shape == (5, 1) and obs.shape == (5, 1)
    # Seeded samplers repeat.
    a = c.compile_sampler(seed=3).sample(50)
    b = c.compile_sampler(seed=3).sample(50)
    assert np.array_equal(a, b)


# ---- Gates and measurements against Stim ---------------------------------


def assert_same_state(register, sim):
    generators = register.stabilizer_list()
    assert len(generators) == register.num_qubits()
    for g in generators:
        assert sim.peek_observable_expectation(stim.PauliString(g)) == 1, g


@pytest.mark.parametrize("gate", SINGLE_QUBIT_GATES)
def test_single_qubit_gate_matches_stim(gate):
    # Entangle qubit 0 with a reference qubit 1: the stabilizers after the
    # gate fix the gate completely, up to global phase.
    text = f"H 1\nCX 1 0\n{gate} 0"
    shot = graphsim.Circuit(text).simulate_shot(0)
    sim = stim.TableauSimulator()
    sim.do(stim.Circuit(text))
    assert_same_state(shot.register, sim)


@pytest.mark.parametrize("gate", TWO_QUBIT_GATES)
def test_two_qubit_gate_matches_stim(gate):
    text = f"H 2 3\nCX 2 0 3 1\nS 2\n{gate} 0 1"
    shot = graphsim.Circuit(text).simulate_shot(0)
    sim = stim.TableauSimulator()
    sim.do(stim.Circuit(text))
    assert_same_state(shot.register, sim)


@st.composite
def measured_circuits(draw, max_qubits=6, max_ops=40):
    """Random noiseless circuits using every gate, measurement and reset."""
    n = draw(st.integers(2, max_qubits))
    qubit = st.integers(0, n - 1)
    pair = st.lists(qubit, min_size=2, max_size=2, unique=True)
    inv = st.sampled_from(["", "!"])

    def product():
        qs = draw(st.lists(qubit, min_size=1, max_size=n, unique=True))
        factors = [draw(st.sampled_from("XYZ")) + str(q) for q in qs]
        return draw(inv) + "*".join(factors)

    lines = []
    for _ in range(draw(st.integers(1, max_ops))):
        # Plain resets are left out: on an entangled qubit they collapse its
        # partners at random, unrecorded. MR covers the same reset logic, and
        # test_resets checks R, RX and RY.
        kind = draw(st.sampled_from(["1q", "2q", "m", "mr", "mpp", "pair"]))
        if kind == "1q":
            lines.append(f"{draw(st.sampled_from(SINGLE_QUBIT_GATES))} {draw(qubit)}")
        elif kind == "2q":
            a, b = draw(pair)
            lines.append(f"{draw(st.sampled_from(TWO_QUBIT_GATES))} {a} {b}")
        elif kind == "m":
            lines.append(
                f"{draw(st.sampled_from(['M', 'MX', 'MY']))} {draw(inv)}{draw(qubit)}"
            )
        elif kind == "mr":
            lines.append(
                f"{draw(st.sampled_from(['MR', 'MRX', 'MRY']))} {draw(inv)}{draw(qubit)}"
            )
        elif kind == "pair":
            a, b = draw(pair)
            lines.append(
                f"{draw(st.sampled_from(['MXX', 'MYY', 'MZZ']))} {draw(inv)}{a} {b}"
            )
        else:
            lines.append(f"MPP {product()}")
    return "\n".join(lines)


def measured_observables(ins):
    """(Pauli string text, inverted) for each record entry of an instruction."""
    name = ins.name
    ts = ins.targets_copy()
    if name in ("M", "MX", "MY", "MR", "MRX", "MRY"):
        basis = {"M": "Z", "MR": "Z"}.get(name, name[-1])
        return [(f"{basis}{t.value}", t.is_inverted_result_target) for t in ts]
    if name in ("MXX", "MYY", "MZZ"):
        basis = name[-1]
        return [
            (
                f"{basis}{a.value}*{basis}{b.value}",
                a.is_inverted_result_target ^ b.is_inverted_result_target,
            )
            for a, b in zip(ts[::2], ts[1::2], strict=True)
        ]
    assert name == "MPP"
    out, factors, inverted = [], [], False
    for i, t in enumerate(ts):
        if t.is_combiner:
            continue
        factors.append(f"{t.pauli_type}{t.value}")
        inverted ^= t.is_inverted_result_target
        if i + 1 == len(ts) or not ts[i + 1].is_combiner:
            out.append(("*".join(factors), inverted))
            factors, inverted = [], False
    return out


def pauli_string(text, n):
    p = stim.PauliString(n)
    for factor in text.split("*"):
        p[int(factor[1:])] = factor[0]
    return p


@settings(max_examples=300, deadline=None)
@given(measured_circuits(), st.integers(0, 2**32))
def test_measurements_match_stim(text, seed):
    c = graphsim.Circuit(text)
    shot = c.simulate_shot(seed)
    n = c.num_qubits
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    record = iter(shot.measurements.tolist())
    for ins in c:
        if ins.name in SINGLE_QUBIT_GATES + TWO_QUBIT_GATES:
            sim.do(stim.Circuit(str(ins)))
            continue
        for obs_text, inverted in measured_observables(ins):
            outcome = next(record) ^ inverted
            obs = pauli_string(obs_text, n)
            expected = sim.peek_observable_expectation(obs)
            if expected != 0:
                assert outcome == (expected == -1), f"determined {obs_text}"
            sim.postselect_observable(obs, desired_value=outcome)
            if ins.name.startswith("MR"):
                # Reset right after each target's measurement: "MR 0 0"
                # measures, resets, then measures again.
                sim.do(stim.Circuit(f"R{ins.name[2:]} {obs_text[1:]}"))
    assert next(record, None) is None
    assert_same_state(shot.register, sim)


@pytest.mark.parametrize("basis", ["", "X", "Y"])
@pytest.mark.parametrize("prep", SINGLE_QUBIT_GATES)
def test_resets(basis, prep):
    # Entangle, rotate, reset, then measure in the reset basis: always 0.
    c = graphsim.Circuit(f"H 1\nCX 1 0\n{prep} 0\nR{basis} 0\nM{basis or 'Z'} 0")
    m = c.compile_sampler(seed=3).sample(16)
    assert not m.any()


@pytest.mark.parametrize(
    "task",
    [
        "surface_code:rotated_memory_z",
        "surface_code:rotated_memory_x",
        "repetition_code:memory",
    ],
)
def test_noiseless_generated_circuits_have_no_detection_events(task):
    c = graphsim.Circuit(str(stim.Circuit.generated(task, distance=3, rounds=3)))
    det, obs = c.compile_detector_sampler(seed=5).sample(20, separate_observables=True)
    assert not det.any()
    assert not obs.any()


# ---- Noise against Stim ------------------------------------------------------

SHOTS = 20_000


def assert_same_distribution(ours, theirs):
    """Compare two (shots, bits) bool arrays row pattern by row pattern."""
    a = Counter(map(bytes, np.packbits(ours, axis=1)))
    b = Counter(map(bytes, np.packbits(theirs, axis=1)))
    na, nb = len(ours), len(theirs)
    for key in set(a) | set(b):
        pa, pb = a[key] / na, b[key] / nb
        p = (a[key] + b[key]) / (na + nb)
        sigma = math.sqrt(p * (1 - p) * (1 / na + 1 / nb))
        assert abs(pa - pb) <= 5 * sigma + 1e-3, (key, pa, pb)


NOISY_CIRCUITS = [
    "X_ERROR(0.2) 0\nY_ERROR(0.1) 1\nZ_ERROR(0.3) 2\nM 0 1\nMX 2",
    "RX 1\nDEPOLARIZE1(0.3) 0 1\nM 0\nMX 1",
    "RX 1\nPAULI_CHANNEL_1(0.1, 0.15, 0.2) 0 1\nM 0\nMX 1",
    "RX 1 3\nDEPOLARIZE2(0.4) 0 1\nPAULI_CHANNEL_2("
    + ", ".join(str(round(0.004 * k, 3)) for k in range(1, 16))
    + ") 2 3\nM 0\nMX 1\nM 2\nMX 3",
    "E(0.2) X0 Z1\nELSE_CORRELATED_ERROR(0.25) X1 Y2\nELSE_CORRELATED_ERROR(0.5) X2\nE(0.1) X0\nM 0 2\nMX 1\nMY 2",
    "HERALDED_ERASE(0.3) 0 1\nRX 1\nM 0\nMX 1",
    "RX 1\nHERALDED_PAULI_CHANNEL_1(0.1, 0.05, 0.1, 0.15) 0 1\nM 0\nMX 1",
    "M(0.2) 0\nMX(0.1) !0\nMR(0.05) 1\nMPP(0.15) Z0*Z1",
    # A dual-rail fusion with loss, failure and distinguishability noise.
    "H 0 2\nCZ 0 1 2 3\nHERALDED_ERASE(0.05) 1\nHERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1\n"
    "Z_ERROR(0.05) 1\nMPP X1*X2 Z1*Z2\nMX 0\nM 3",
    # Unheralded loss: a photon lost before an entangling gate dephases its
    # partner, and the loss only shows at readout.
    "H 0 1 2\nCZ 0 1\nHERALDED_ERASE(0.3) 0 1\nCZ 1 2\nH 0\nMPP X0*X1\nMX 2\nM 0 1",
    "H 0 1 2 3\nCZ 0 1 1 2 2 3\nHERALDED_ERASE(0.4) 1 2\nSWAP 1 3\nMX 0 1 2 3",
]


@pytest.mark.parametrize("text", NOISY_CIRCUITS)
def test_noise_matches_stim(text):
    ours = graphsim.Circuit(text).compile_sampler(seed=11).sample(SHOTS)
    theirs = stim.Circuit(text).compile_sampler(seed=11).sample(SHOTS)
    assert_same_distribution(ours, theirs)


def test_noisy_repetition_code_matches_stim():
    c = stim.Circuit.generated(
        "repetition_code:memory",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.03,
        before_measure_flip_probability=0.03,
        after_reset_flip_probability=0.03,
    )
    shots = 5_000
    ours = (
        graphsim.Circuit(str(c))
        .compile_detector_sampler(seed=2)
        .sample(shots, append_observables=True)
    )
    theirs = c.compile_detector_sampler(seed=2).sample(shots, append_observables=True)
    ma, mb = ours.mean(axis=0), theirs.mean(axis=0)
    p = (ma + mb) / 2
    sigma = np.sqrt(p * (1 - p) * 2 / shots)
    assert np.all(np.abs(ma - mb) <= 5 * sigma + 1e-3)


# ---- Loss ----------------------------------------------------------------


def test_lost_qubit_is_cut_out_of_the_graph():
    # A lost photon in the middle of a line: Z-measuring it (the partial
    # trace) leaves both neighbours without edges.
    c = graphsim.Circuit("H 0 1 2\nCZ 0 1 1 2\nHERALDED_ERASE(1) 1")
    for seed in range(20):
        adj = c.simulate_shot(seed).register.adjacency_list()
        assert [sorted(n) for n in adj] == [[], [], []]


def test_lost_qubit_is_fully_mixed():
    # Over many shots, a lost qubit gives uniformly random results in every basis.
    for basis in ["M", "MX", "MY"]:
        c = graphsim.Circuit(f"H 0 1\nCZ 0 1\nHERALDED_ERASE(1) 0\n{basis} 0")
        ones = sum(c.simulate_shot(s).measurements[1] for s in range(2000))
        assert 850 < ones < 1150, (basis, ones)


def test_erased_flags():
    c = graphsim.Circuit(
        "HERALDED_ERASE(1) 0 1 2 3 4\n"
        "M 0\n"  # 5: erased
        "M 0\n"  # 6: still erased, the photon stays lost
        "R 1\nM 1\n"  # 7: a reset prepares a new photon
        "MPP X2*X5 Z2*Z5\n"  # 8, 9: a fusion with qubit 2 lost erases both
        "SWAP 3 6\nM 3 6\n"  # 10, 11: the lost photon moved to qubit 6
        "MR 4\nM 4"  # 12 erased, 13 not
    )
    shot = c.simulate_shot(3)
    assert shot.erased.dtype == np.bool_
    expected = [1, 1, 0, 1, 1, 0, 1, 1, 0]
    assert shot.erased.tolist() == [False] * 5 + [bool(x) for x in expected]
    assert shot.measurements[:5].tolist() == [True] * 5


def test_no_erasures_or_errors_without_noise():
    c = graphsim.Circuit("H 0\nHERALDED_ERASE(0) 0\nX_ERROR(0) 0\nM(0) 0")
    shot = c.simulate_shot(1)
    assert shot.erased.tolist() == [False, False]
    assert shot.errors == []


def test_noise_events():
    c = graphsim.Circuit(
        "X_ERROR(1) 0\n"
        "REPEAT 2 {\n    TICK\n}\n"
        "E(1) X1 Z2\n"
        "DEPOLARIZE2(0.9375) 3 4\n"
        "HERALDED_PAULI_CHANNEL_1(0, 0, 0, 1) 5\n"
        "HERALDED_ERASE(1) 6\n"
        "MPP(1) X0*Z1"
    )
    errors = c.simulate_shot(7).errors
    assert [(e.gate, e.instruction, e.qubits, e.measurement) for e in errors] == [
        ("X_ERROR", 0, [0], None),
        ("E", 3, [1, 2], None),
        ("DEPOLARIZE2", 4, [3, 4], None),
        ("HERALDED_PAULI_CHANNEL_1", 5, [5], 0),
        ("HERALDED_ERASE", 6, [6], 1),
        ("MPP", 7, [0, 1], 2),
    ]
    assert [e.paulis for e in errors[:2]] == ["X", "XZ"]
    assert len(errors[2].paulis) == 2 and errors[2].paulis != "II"
    assert errors[3].paulis == "Z"
    assert errors[4].paulis in {"I", "X", "Y", "Z"}
    assert errors[5].paulis == ""
    assert "HERALDED_ERASE" in repr(errors[4])
    # The same seed gives the same events.
    assert c.simulate_shot(7).errors == errors


# ---- Pauli frame: flipped results -----------------------------------------


def detector_records(circuit: stim.Circuit) -> list[list[int]]:
    """The absolute record indices each DETECTOR reads, in order."""
    out, n = [], 0
    for ins in circuit.flattened():
        if ins.name == "DETECTOR":
            out.append([n + t.value for t in ins.targets_copy()])
        n += ins.num_measurements
    return out


FRAME_CIRCUITS = [
    stim.Circuit.generated(
        "repetition_code:memory",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.05,
        before_measure_flip_probability=0.05,
        after_reset_flip_probability=0.05,
    ),
    stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.02,
        before_round_data_depolarization=0.02,
        before_measure_flip_probability=0.02,
    ),
    # A fusion network with failure and distinguishability noise (no loss).
    stim.Circuit(
        "H 0 1 2 3\nCZ 0 1 2 3\nHERALDED_PAULI_CHANNEL_1(0.2, 0, 0, 0.2) 1\n"
        "PAULI_CHANNEL_1(0.1, 0.1, 0.1) 2\nMPP X1*X2 Z1*Z2\nMX 0 3\n"
        "DETECTOR rec[-1] rec[-2] rec[-3]"
    ),
]


@pytest.mark.parametrize(
    "circuit", FRAME_CIRCUITS, ids=["repetition", "surface", "fusion"]
)
def test_flipped_explains_detection_events(circuit):
    # Without loss, a detection event is exactly the parity of the flipped
    # results it reads.
    c = graphsim.Circuit(str(circuit))
    records = detector_records(circuit)
    fired = 0
    for seed in range(200):
        shot = c.simulate_shot(seed)
        parities = [bool(np.bitwise_xor.reduce(shot.flipped[r])) for r in records]
        assert shot.detectors.tolist() == parities
        fired += sum(parities)
    assert fired > 0


def test_flipped_and_frame():
    cases = {
        "H 0\nZ_ERROR(1) 0\nMX 0": ([1], "Z"),
        "X_ERROR(1) 0\nCX 0 1\nM 0 1": ([1, 1], "XX"),
        "H 0 1\nCZ 0 1\nZ_ERROR(1) 1\nH 1\nM 1\nMPP X0*Z1": ([1, 1], "IX"),
        "Y_ERROR(1) 0\nMY 0\nR 0\nM 0": (
            [0, 0],
            "I",
        ),  # Y commutes with Y; a reset clears it
        "M(1) 0\nHERALDED_ERASE(1) 1\nM 1": (
            [1, 0, 0],
            "II",
        ),  # loss is erasure, not a flip
    }
    for text, (flipped, frame) in cases.items():
        shot = graphsim.Circuit(text).simulate_shot(1)
        assert shot.flipped.astype(int).tolist() == flipped, text
        assert shot.frame == frame, text
    assert graphsim.Circuit("H 0\nM 0").simulate_shot(1).flipped.dtype == np.bool_
