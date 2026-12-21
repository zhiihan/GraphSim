"""Monte Carlo loss decoding: LossDecoder.sample_shots and loss_decoders.

Each shot is one adaptive decoding, so the success rate estimates the success
probability. On codes of at most 7 qubits the exact value from the decision tree
is the reference.
"""

import math

import numpy as np
import pytest
import sinter
import stim

import graphsim
import graphsim as gs

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
SIX = [(0, 1), (0, 5), (1, 2), (2, 3), (2, 4), (3, 4), (3, 5)]


def build(num_vertices, edges):
    reg = graphsim.GraphRegister(num_vertices)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return reg


def code_of(num_vertices, edges):
    return graphsim.GraphCode(build(num_vertices, edges), [0])


def assert_close(rate, p, shots):
    """Within 5 standard errors (and a little slack for p near 0 or 1)."""
    assert abs(rate - p) <= 5 * math.sqrt(p * (1 - p) / shots) + 2 / shots


@pytest.mark.parametrize("method", ["enumerate", "greedy"])
@pytest.mark.parametrize("basis", ["Z", "Y", "arbitrary"])
def test_sample_shots_estimates_the_exact_value(method, basis):
    code = code_of(6, SIX)
    eta = 0.75
    decoder = graphsim.LossDecoder(code, basis, method=method)
    shots = 20_000
    ok = decoder.sample_shots(eta, shots, seed=7)
    assert ok.dtype == np.bool_ and ok.shape == (shots,)
    assert_close(ok.mean(), decoder.success_probability(eta), shots)


def test_sample_shots_is_reproducible_in_batches():
    decoder = graphsim.LossDecoder(code_of(5, PENTAGON), "arbitrary", method="greedy")
    eta = [0.9, 0.5, 0.7, 0.6]
    whole = decoder.sample_shots(eta, 300, seed=11)
    parts = [
        decoder.sample_shots(eta, 100, seed=11, first_shot=i) for i in (0, 100, 200)
    ]
    assert np.array_equal(whole, np.concatenate(parts))
    assert not np.array_equal(whole, decoder.sample_shots(eta, 300, seed=12))
    # Shot i is the single-shot sampler with shot_seed.
    for i in (0, 5, 299):
        d = decoder.sample(eta, seed=graphsim.LossDecoder.shot_seed(11, i))
        assert d.success == whole[i]
    assert decoder.sample_shots(1.0, 10).all()
    assert not decoder.sample_shots(0.0, 10).any()
    with pytest.raises(ValueError, match="transmission"):
        decoder.sample_shots(1.5, 10)


def test_sample_shots_on_a_large_code():
    """60 code qubits: far past enumeration, still milliseconds per shot."""
    nv = 61
    edges = [(i, (i + 1) % nv) for i in range(nv)] + [
        (i, (i + 7) % nv) for i in range(0, nv, 2)
    ]
    code = code_of(nv, edges)
    assert code.n == 60
    ok = graphsim.LossDecoder(code, "Z", method="greedy").sample_shots(0.9, 200, seed=1)
    assert 0 < ok.sum() <= 200


def test_loss_circuit_gives_back_the_code():
    """The task circuit prepares the code's register; from_circuit recovers a code that decodes the same."""
    reg = build(6, SIX)
    reg.S(2)  # a VOP, so the register is not a bare graph state
    reg.H(4)
    code = graphsim.GraphCode(reg, [0])
    circuit = gs.loss_circuit(code, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert circuit.num_qubits == 6 and "HERALDED_ERASE" in str(circuit)
    back = graphsim.GraphCode.from_circuit(graphsim.Circuit(str(circuit)), 0)
    for basis in ("X", "Y", "Z", "arbitrary"):
        a = graphsim.LossDecoder(code, basis, method="enumerate").success_probability(
            0.8
        )
        b = graphsim.LossDecoder(back, basis, method="enumerate").success_probability(
            0.8
        )
        assert a == pytest.approx(b, abs=1e-14)
    assert graphsim.Circuit(str(circuit)).transmission()[1:] == pytest.approx(
        [0.9, 0.8, 0.7, 0.6, 0.5]
    )


def sampler(basis, *, method="greedy", seed=None):
    (out,) = gs.loss_decoders((basis,), methods=(method,), seed=seed).values()
    return out


def test_loss_sampler_matches_the_exact_value():
    code = code_of(5, PENTAGON)
    task = gs.LossTask(code, loss=0.3, json_metadata={"code": "pentagon"})
    assert task.json_metadata == {"input": 0, "n": 4, "loss": 0.3, "code": "pentagon"}
    eta = 0.7
    for basis, exact in (
        ("Z", 2 * eta**2 - eta**4),
        ("arbitrary", 4 * eta**3 - 3 * eta**4),
    ):
        compiled = sampler(basis, seed=3).compiled_sampler_for_task(task)
        stats = compiled.sample(10_000)
        assert stats.shots == 10_000
        assert_close(1 - stats.errors / stats.shots, exact, stats.shots)


@pytest.mark.parametrize("key", ["input", "n", "loss"])
def test_task_refuses_reserved_metadata(key):
    """Overriding "input" would make the decoder rebuild another code without a word."""
    code = code_of(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
    with pytest.raises(ValueError, match=f"can't set {key}"):
        gs.LossTask(code, loss=0.2, json_metadata={key: 2})


def test_loss_sampler_seed_continues_one_stream():
    task = gs.LossTask(code_of(6, SIX), loss=0.35)
    a = sampler("Y", seed=5).compiled_sampler_for_task(task)
    b = sampler("Y", seed=5).compiled_sampler_for_task(task)
    first, second = a.sample(400), a.sample(600)
    whole = b.sample(1000)
    assert first.errors + second.errors == whole.errors


def test_sinter_collect_with_loss_decoders():
    code = code_of(5, PENTAGON)
    tasks = [gs.LossTask(code, loss=loss) for loss in (0.1, 0.4)]
    decoders = gs.loss_decoders(("Z", "arbitrary"), methods=("greedy", "optimal"))
    assert set(decoders) == {
        "graphsim+loss-greedy:Z",
        "graphsim+loss-greedy:arbitrary",
        "graphsim+loss-optimal:Z",
        "graphsim+loss-optimal:arbitrary",
    }
    stats = sinter.collect(
        num_workers=2,
        tasks=tasks,
        decoders=["graphsim+loss-greedy:Z", "graphsim+loss-optimal:arbitrary"],
        custom_decoders=decoders,
        max_shots=5_000,
    )
    assert len(stats) == 4
    for s in stats:
        eta = 1 - s.json_metadata["loss"]
        exact = (
            2 * eta**2 - eta**4 if s.decoder.endswith(":Z") else 4 * eta**3 - 3 * eta**4
        )
        assert s.shots >= 5_000
        assert_close(1 - s.errors / s.shots, exact, s.shots)


def test_collect_with_a_loss_sampler():
    code = code_of(5, PENTAGON)
    stats = gs.circuit.collect(
        tasks=[gs.LossTask(code, loss=0.2)],
        decoders=["graphsim+loss-greedy:Z"],
        custom_decoders=gs.loss_decoders(),
        num_workers=2,
        max_shots=4_000,
        print_progress=False,
        seed=1,
    )
    (s,) = stats
    eta = 0.8
    assert s.decoder == "graphsim+loss-greedy:Z" and s.shots >= 4_000
    assert_close(1 - s.errors / s.shots, 2 * eta**2 - eta**4, s.shots)


def test_loss_sampler_errors():
    with pytest.raises(ValueError, match="basis must be"):
        gs.loss_decoders("W")
    with pytest.raises(ValueError, match="method must be"):
        gs.loss_decoders(methods=["bogus"])
    code = code_of(5, PENTAGON)
    with pytest.raises(ValueError, match="one loss per code qubit"):
        gs.loss_circuit(code, [0.1, 0.2])
    noisy = gs.loss_circuit(code, 0.1)
    noisy.append("DEPOLARIZE2", [1, 2], 0.01)
    task = sinter.Task(circuit=noisy, json_metadata={"input": 0})
    with pytest.raises(ValueError, match="only apply HERALDED_ERASE"):
        sampler("Z").compiled_sampler_for_task(task)
    assert isinstance(gs.loss_circuit(code, 0.0), stim.Circuit)
