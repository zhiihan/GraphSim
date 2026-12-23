"""FusionTask and fusion_decoders: logical fusion as sinter tasks."""

import json
import math

import pytest
import sinter

import graphsim as gs

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
STAR = [(0, 1), (0, 2), (0, 3), (0, 4)]

NOISE = {"p_fail": 0.3, "p_erase": 0.05, "p_flip": 0.04}


def code(edges, input=0):
    return gs.GraphCode.from_edges(edges, input=input)


def compiled(task, method="greedy", **options):
    (sampler,) = gs.fusion_decoders((method,), **options).values()
    return sampler.compiled_sampler_for_task(task)


@pytest.mark.parametrize("method", ["greedy", "bell_fixed_pair", "optimal"])
def test_sampler_matches_the_exact_probabilities(method):
    # Two different codes, with an input that isn't vertex 0, and unequal losses.
    a, b = code(PENTAGON, input=2), code(STAR, input=1)
    loss = [0.05, 0.1, 0.0, 0.2, 0.1, 0.0, 0.15, 0.05]
    task = gs.FusionTask(a, b, loss=loss, **NOISE)
    eta = [1 - p for p in loss]
    bases = ["XX/ZZ", "YY/XX"] if method == "optimal" else None
    decoder = gs.FusionDecoder(
        a, b, transmission=eta, method=method, bases=bases, **NOISE
    )
    exact = decoder.probabilities(eta)

    shots = 20_000
    stats = compiled(task, method, bases=bases, seed=3).sample(shots)
    failed, wrong = stats.custom_counts["failed"], stats.custom_counts["wrong"]
    assert stats.errors == failed + wrong
    for count, p in (
        (stats.errors, 1 - exact["correct"]),
        (failed, 1 - exact["success"]),
    ):
        assert abs(count / shots - p) <= 5 * math.sqrt(p * (1 - p) / shots)


def test_batches_continue_one_stream():
    task = gs.FusionTask(code(PENTAGON), loss=0.1, **NOISE)
    whole = compiled(task, seed=5).sample(600)
    parts = compiled(task, seed=5)
    batches = [parts.sample(n) for n in (100, 200, 300)]
    assert sum(s.errors for s in batches) == whole.errors
    assert (
        sum(s.custom_counts["wrong"] for s in batches) == whole.custom_counts["wrong"]
    )


def test_metadata():
    task = gs.FusionTask(code(PENTAGON), p_fail=0.5, json_metadata={"code": "c5"})
    assert task.json_metadata == {
        "input": 0,
        "input_b": 0,
        "n": 4,
        "n_b": 4,
        "p_fail": 0.5,
        "p_erase": 0.0,
        "p_flip": 0.0,
        "loss": 0.0,
        "code": "c5",
    }
    with pytest.raises(ValueError, match="p_fail"):
        gs.FusionTask(code(PENTAGON), p_fail=0.5, json_metadata={"p_fail": 0.1})
    with pytest.raises(ValueError, match="one loss per code qubit"):
        gs.FusionTask(code(PENTAGON), p_fail=0.5, loss=[0.1] * 4)
    with pytest.raises(ValueError, match="loss"):
        gs.FusionTask(code(PENTAGON), p_fail=0.5, loss=1.5)
    with pytest.raises(ValueError, match="method"):
        gs.fusion_decoders(("enumerate",))


@pytest.mark.parametrize("ancilla_loss", [None, 0.02])
def test_boosted_task(ancilla_loss):
    task = gs.FusionTask(code(PENTAGON), loss=0.1, boost=1, ancilla_loss=ancilla_loss)
    assert task.json_metadata["p_fail"] == 0.25
    assert task.json_metadata["boost"] == 1
    assert task.json_metadata.get("ancilla_loss") == ancilla_loss
    decoder = gs.FusionDecoder(
        code(PENTAGON),
        transmission=0.9,
        boost=1,
        ancilla_transmission=None if ancilla_loss is None else 1 - ancilla_loss,
    )
    p = 1 - decoder.success_probability()
    shots = 20_000
    errors = compiled(task, seed=3).sample(shots).errors
    assert abs(errors / shots - p) <= 5 * math.sqrt(p * (1 - p) / shots)
    with pytest.raises(ValueError, match="ancilla_loss"):
        gs.FusionTask(code(PENTAGON), boost=1, ancilla_loss=-0.1)


def test_task_with_a_choice_of_levels():
    task = gs.FusionTask(code(PENTAGON), loss=0.1, boost=[0, 1], p_flip=[0.02, 0.03])
    assert task.json_metadata["p_fail"] == [0.5, 0.25]
    assert task.json_metadata["p_flip"] == [0.02, 0.03]
    assert task.json_metadata["boost"] == [0, 1]
    # sinter passes tasks on as JSON.
    task.json_metadata = json.loads(json.dumps(task.json_metadata))
    decoder = gs.FusionDecoder(
        code(PENTAGON), transmission=0.9, boost=[0, 1], p_flip=[0.02, 0.03]
    )
    p = 1 - decoder.probabilities()["correct"]
    shots = 20_000
    errors = compiled(task, seed=3).sample(shots).errors
    assert abs(errors / shots - p) <= 5 * math.sqrt(p * (1 - p) / shots)


def test_other_tasks_are_refused():
    with pytest.raises(ValueError, match="FusionTask"):
        compiled(gs.LossTask(code(PENTAGON), loss=0.1))
    # Flips are p_flip, so Pauli noise in the circuit would be ignored.
    task = gs.FusionTask(code(PENTAGON), p_fail=0.5)
    task.circuit.append("X_ERROR", [1], 0.1)
    with pytest.raises(ValueError, match="only apply HERALDED_ERASE, but"):
        compiled(task)


def test_collect_with_sinter():
    a = code(PENTAGON)
    stats = sinter.collect(
        num_workers=2,
        tasks=[gs.FusionTask(a, p_fail=p) for p in (0.1, 0.5)],
        decoders=["graphsim+fusion-greedy"],
        custom_decoders=gs.fusion_decoders(),
        max_shots=2_000,
    )
    rates = {s.json_metadata["p_fail"]: s.errors / s.shots for s in stats}
    assert rates[0.1] < rates[0.5]
