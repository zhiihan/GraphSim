"""LossDecoder with per-qubit transmission, and decoding Circuit shots with loss."""

import collections

import pytest

import graphsim


def make_code(num_vertices, edges, input_vertex):
    reg = graphsim.GraphRegister(num_vertices)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return graphsim.GraphCode(reg, [input_vertex])


PENTAGON = ([(i, (i + 1) % 5) for i in range(5)], 0, 5)
FIVE_QUBIT = ([(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)], 5, 6)
SEVEN = (
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 1), (0, 4), (2, 6)],
    0,
    8,
)


@pytest.fixture(
    params=[PENTAGON, FIVE_QUBIT, SEVEN], ids=["pentagon", "five_qubit", "seven"]
)
def code(request):
    edges, inp, n = request.param
    return make_code(n, edges, inp)


BASES = ["X", "Y", "Z", "arbitrary"]


def test_nested_types():
    assert graphsim.LossDecoder.Attempt.__name__ == "Attempt"
    for name in ["Measurement", "Strategy", "Decoding"]:
        assert not hasattr(graphsim, name)
    code = make_code(5, *PENTAGON[:2])
    d = graphsim.LossDecoder(code, "Z", method="enumerate").decode([])
    assert isinstance(d, graphsim.LossDecoder.Decoding)
    assert isinstance(d.next, graphsim.LossDecoder.Attempt)
    assert repr(d.next) == "Attempt(qubit=1, basis='Z')"
    assert str(d.next.instruction()) == "M 1"
    assert str(
        graphsim.LossDecoder(code, "X", method="enumerate")
        .decode([])
        .next.instruction()
    ).startswith("M")
    assert (
        graphsim.LossDecoder(code, "arbitrary", method="enumerate")
        .decode([])
        .next.instruction()
        is None
    )


@pytest.mark.parametrize("basis", BASES)
def test_polynomial_reduces_to_the_uniform_one(code, basis):
    dec = graphsim.LossDecoder(code, basis, method="enumerate")
    poly = dec.success_polynomial()
    assert all(isinstance(m, tuple) for m in poly)
    for eta in [0.0, 0.31, 0.8, 1.0]:
        value = sum(c * eta ** len(m) for m, c in poly.items())
        assert value == pytest.approx(dec.success_probability(eta), abs=1e-12)
        assert dec.success_probability([eta] * code.n) == pytest.approx(
            dec.success_probability(eta), abs=1e-12
        )


@pytest.mark.parametrize("basis", BASES)
def test_per_qubit_probability_matches_the_leaves(code, basis):
    dec = graphsim.LossDecoder(code, basis, method="enumerate")
    eta = [0.5 + 0.07 * i for i in range(code.n)]
    by_vertex = dict(zip(code.qubits, eta, strict=True))
    total = 0.0
    for ok, lost in dec.success_leaves():
        assert not set(ok) & set(lost)
        p = 1.0
        for v in ok:
            p *= by_vertex[v]
        for v in lost:
            p *= 1 - by_vertex[v]
        total += p
    assert dec.success_probability(eta) == pytest.approx(total, abs=1e-12)
    poly_value = 0.0
    for mono, c in dec.success_polynomial().items():
        term = float(c)
        for v in mono:
            term *= by_vertex[v]
        poly_value += term
    assert poly_value == pytest.approx(total, abs=1e-12)


@pytest.mark.parametrize("basis", BASES)
def test_uniform_transmission_keeps_the_papers_choices(code, basis):
    blind = graphsim.LossDecoder(code, basis, method="enumerate")
    uniform = graphsim.LossDecoder(code, basis, transmission=0.7, method="enumerate")
    assert uniform.policy == "paper"
    assert uniform.success_leaves() == blind.success_leaves()
    assert blind.transmission is None and uniform.transmission == [0.7] * code.n


@pytest.mark.parametrize("basis", BASES)
def test_transmission_never_does_worse(code, basis):
    blind = graphsim.LossDecoder(code, basis, method="enumerate")
    for k in range(5):
        eta = [0.45 + ((7 * i + 3 * k) % 10) / 20 for i in range(code.n)]
        aware = graphsim.LossDecoder(code, basis, transmission=eta, method="enumerate")
        assert aware.success_probability() >= blind.success_probability(eta) - 1e-12


def test_transmission_can_help():
    # The five-qubit code with one bad qubit: ranking by transmission helps.
    code = make_code(6, *FIVE_QUBIT[:2])
    eta = [0.9, 0.9, 0.3, 0.9, 0.9]
    aware = graphsim.LossDecoder(code, "Z", transmission=eta, method="enumerate")
    blind = graphsim.LossDecoder(code, "Z", method="enumerate")
    assert aware.policy != "paper"
    assert aware.success_probability() > blind.success_probability(eta) + 0.01


def test_sample_with_per_qubit_transmission():
    code = make_code(6, *FIVE_QUBIT[:2])
    eta = [0.9, 0.6, 0.8, 0.7, 0.95]
    dec = graphsim.LossDecoder(code, "X", transmission=eta, method="enumerate")
    a = [dec.sample(eta, seed=s).success for s in range(3000)]
    assert a == [dec.sample(eta, seed=s).success for s in range(3000)]
    assert sum(a) / len(a) == pytest.approx(dec.success_probability(), abs=0.03)


def test_transmission_errors():
    code = make_code(5, *PENTAGON[:2])
    with pytest.raises(ValueError, match="one transmission per code qubit"):
        graphsim.LossDecoder(code, "Z", transmission=[0.5], method="enumerate")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        graphsim.LossDecoder(
            code, "Z", transmission=[0.5, 1.5, 0.5, 0.5], method="enumerate"
        )
    with pytest.raises(ValueError, match="one transmission per code qubit"):
        graphsim.LossDecoder(code, "Z", method="enumerate").success_probability([0.5])
    # Without a transmission anywhere, none means no loss, as in FusionDecoder.
    assert (
        graphsim.LossDecoder(code, "Z", method="enumerate").success_probability() == 1.0
    )


def test_circuit_transmission():
    c = graphsim.Circuit(
        "HERALDED_ERASE(0.1) 0 1\nHERALDED_ERASE(0.5) 1\nSWAP 1 2\nR 0\nHERALDED_ERASE(0.2) 0"
    )
    assert c.transmission() == pytest.approx([0.8, 1.0, 0.45])
    rep = graphsim.Circuit("REPEAT 3 {\n    HERALDED_ERASE(0.5) 0\n}")
    assert rep.transmission() == pytest.approx([0.125])


def test_shot_reports_lost_qubits():
    c = graphsim.Circuit(
        "HERALDED_ERASE(1) 0\nHERALDED_ERASE(0) 1\nHERALDED_ERASE(1) 2\nR 2\nM 0"
    )
    assert list(c.simulate_shot(0).lost) == [True, False, False]


# Prepare logical |0>, |+>, |+i> (eigenvalue +1) or the -1 eigenstates on the input.
PREPARE = {
    ("Z", 0): "",
    ("Z", 1): "X {i}",
    ("X", 0): "H {i}",
    ("X", 1): "X {i}\nH {i}",
    ("Y", 0): "H {i}\nS {i}",
    ("Y", 1): "H {i}\nS_DAG {i}",
}


def lossy_circuit(code, basis, value, erase):
    i = code.inputs[0]
    text = PREPARE[(basis, value)].format(i=i)
    c = graphsim.Circuit(text) if text else graphsim.Circuit()
    c += code.encoder_circuit()
    for k, q in enumerate(code.qubits):
        c.append("HERALDED_ERASE", [q], erase[k % len(erase)])
    return c


@pytest.mark.parametrize("basis", ["X", "Y", "Z"])
@pytest.mark.parametrize("value", [0, 1])
def test_run_reads_the_logical_value_of_a_shot(code, basis, value):
    c = lossy_circuit(code, basis, value, [0.1, 0.3, 0.2])
    eta = [c.transmission()[q] for q in code.qubits]
    dec = graphsim.LossDecoder(code, basis, transmission=eta, method="enumerate")
    seen = collections.Counter()
    shots = 600
    for seed in range(shots):
        shot = c.simulate_shot(seed)
        r = dec.run(shot.register, shot.lost)
        assert r.finished
        assert r.success == (r.logical_outcome is not None)
        seen[r.logical_outcome] += 1
        # Lost qubits are never measured; every measurement is in the circuit.
        measured = [a.qubit for a in r.decoding.measured]
        assert not any(shot.lost[q] for q in measured)
        assert len(r.circuit) == len(measured) == len(r.results)
    assert set(seen) <= {value, None}
    assert seen[value] / shots == pytest.approx(dec.success_probability(), abs=0.06)


def test_one_attempt_at_a_time_matches_run():
    code = make_code(6, *FIVE_QUBIT[:2])
    c = lossy_circuit(code, "Z", 0, [0.4])
    dec = graphsim.LossDecoder(code, "Z", method="enumerate")
    for seed in range(50):
        shot = c.simulate_shot(seed)
        whole = dec.run(shot.register, shot.lost)
        reg = shot.register
        r = None
        while r is None or not r.finished:
            before = 0 if r is None else len(r.outcomes)
            r = dec.run(reg, shot.lost, resume=r, max_attempts=1)
            assert len(r.outcomes) in (before, before + 1)
        assert r.outcomes == whole.outcomes
        assert r.logical_outcome == whole.logical_outcome
        assert str(r.circuit) == str(whole.circuit)
        # The Run's State holds the same decoding.
        assert [e[1] for e in r.state.history] == r.outcomes
        assert str(r.state.circuit()) == str(r.circuit)
        if r.success:
            assert r.state.success()
            assert r.state.logical_outcome(r.results) == r.logical_outcome
        assert r.state.policy_action() is None


def test_run_arbitrary_leaves_the_target():
    code = make_code(5, *PENTAGON[:2])
    dec = graphsim.LossDecoder(code, "arbitrary", method="enumerate")
    shot = lossy_circuit(code, "Z", 0, [0.0]).simulate_shot(0)
    r = dec.run(shot.register, shot.lost)
    assert r.success and r.logical_outcome is None
    target = r.decoding.strategy.target
    assert r.results[[a.qubit for a in r.decoding.measured].index(target)] == -1
    assert all(target not in [t.value for t in ins.targets_copy()] for ins in r.circuit)


def test_run_needs_the_code_qubits():
    code = make_code(5, *PENTAGON[:2])
    with pytest.raises(ValueError, match="not one of them"):
        graphsim.LossDecoder(code, "Z", method="enumerate").run(
            graphsim.GraphRegister(2), []
        )
