"""FusionTask and fusion_decoders: Monte Carlo logical fusion as sinter tasks."""

from __future__ import annotations

import secrets
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import sinter
import stim

import graphsim

from ._loss import _check_noise
from ._sampler import SeededSampler

__all__ = ["FusionTask", "fusion_decoders"]

# Prefix of the decoder names that fusion_decoders gives sinter.
_PREFIX = "graphsim+fusion-"

_METHODS = ("bell_fixed_pair", "greedy", "transversal", "optimal")


def _encoder(code: graphsim.GraphCode) -> stim.Circuit:
    stabilizers = [stim.PauliString(s) for s in code.register.stabilizer_list()]
    circuit = stim.Tableau.from_stabilizers(stabilizers).to_circuit("elimination")
    # Keep the qubit count even if the last qubit needs no gate.
    circuit.append("I", [len(stabilizers) - 1])
    return circuit


def _fusion_circuit(
    code_a: graphsim.GraphCode, code_b: graphsim.GraphCode, losses: list[float]
) -> stim.Circuit:
    """Both registers, code B's after code A's, then HERALDED_ERASE on code qubits."""
    circuit = _encoder(code_a)
    offset = circuit.num_qubits
    for inst in _encoder(code_b):
        targets = [t.value + offset for t in inst.targets_copy()]
        circuit.append(inst.name, targets)
    qubits = [*code_a.qubits, *(offset + q for q in code_b.qubits)]
    for q, p in zip(qubits, losses, strict=True):
        if p > 0:
            circuit.append("HERALDED_ERASE", [q], p)
    return circuit


def _plain(value: Any) -> Any:
    """A number, or a list where the decoder has one per boost level, as JSON gives it back."""
    return list(value) if isinstance(value, tuple) else value


class FusionTask(sinter.Task):
    """A sinter task for the logical fusion of two graph codes.

    Each shot is one adaptive decoding by :class:`graphsim.FusionDecoder`, run
    by a sampler from :func:`fusion_decoders`.

    The circuit prepares the register of ``code_a`` and then, on the next
    qubits, that of ``code_b``, and applies ``HERALDED_ERASE`` to code qubits.
    The fusion error rates are not circuit noise, so they go in the metadata,
    with the input vertices and the code sizes ``n`` and ``n_b``. A uniform
    loss is recorded as ``loss``. Entries of ``json_metadata`` are added to
    these, and can't replace them.

    Args:
        code_a: A code with one input.
        code_b: The other code. Defaults to ``code_a``.
        p_fail: Probability that a fusion fails. Defaults to 0.5, or with
            ``boost`` to the ideal ``2 ** -(boost + 1)``.
        p_erase: Probability that a fusion is erased.
        p_flip: Probability that a fusion reads one parity wrong.
        loss: Photon loss, one probability for every code qubit, or one per
            code qubit, ``code_a.qubits`` then ``code_b.qubits``.
        boost: The boost level of every fusion, or a list of levels from which
            the decoder chooses for each fusion, as in
            :class:`graphsim.FusionDecoder`. With a list, ``p_fail`` and
            ``p_flip`` can be lists too. A lost ancilla photon erases the
            fusion. Recorded in the metadata when it isn't 0.
        ancilla_loss: Loss of each ancilla photon. Defaults to that of the
            photons being fused. Recorded when given.
        json_metadata: More metadata for the task.
    """

    def __init__(
        self,
        code_a: graphsim.GraphCode,
        code_b: graphsim.GraphCode | None = None,
        *,
        p_fail: float | Sequence[float] | None = None,
        p_erase: float = 0.0,
        p_flip: float | Sequence[float] = 0.0,
        loss: float | Iterable[float] = 0.0,
        boost: int | Sequence[int] = 0,
        ancilla_loss: float | None = None,
        json_metadata: Mapping[str, Any] | None = None,
    ):
        code_b = code_a if code_b is None else code_b
        # Refuses bad rates and codes before any worker sees the task.
        if ancilla_loss is not None and not 0 <= ancilla_loss <= 1:
            raise ValueError(f"ancilla_loss must be in [0, 1], got {ancilla_loss}.")
        decoder = graphsim.FusionDecoder(
            code_a,
            code_b,
            p_fail=p_fail,
            p_erase=p_erase,
            p_flip=p_flip,
            boost=boost,
        )
        n = code_a.n + code_b.n
        uniform = isinstance(loss, int | float)
        losses = [float(loss)] * n if uniform else [float(p) for p in loss]
        if len(losses) != n:
            raise ValueError(
                f"Expected one loss per code qubit ({n}), got {len(losses)}."
            )
        for p in losses:
            if not 0 <= p <= 1:
                raise ValueError(f"Every loss must be in [0, 1], got {p}.")
        metadata: dict[str, Any] = {
            "input": int(code_a.inputs[0]),
            "input_b": int(code_b.inputs[0]),
            "n": code_a.n,
            "n_b": code_b.n,
            "p_fail": _plain(decoder.p_fail),
            "p_erase": float(p_erase),
            "p_flip": _plain(decoder.p_flip),
        }
        if uniform:
            metadata["loss"] = float(loss)
        # Left out by default, so that unboosted tasks keep their sinter ids.
        if decoder.boost:
            metadata["boost"] = _plain(decoder.boost)
        if ancilla_loss is not None:
            metadata["ancilla_loss"] = float(ancilla_loss)
        extra = dict(json_metadata or {})
        # The sampler reads these back, so an override would decode something else.
        if taken := sorted(metadata.keys() & extra.keys()):
            raise ValueError(
                f"json_metadata can't set {', '.join(taken)}: the task sets it from its arguments."
            )
        metadata.update(extra)
        super().__init__(
            circuit=_fusion_circuit(code_a, code_b, losses), json_metadata=metadata
        )


class _FusionSampler(SeededSampler):
    def __init__(
        self,
        method: str = "greedy",
        *,
        bases: Iterable[str] | None = None,
        seed: int | None = None,
    ):
        if method not in _METHODS:
            raise ValueError(
                f"The method must be one of {', '.join(_METHODS)}, not {method!r}."
            )
        self.method = method
        self.bases = None if bases is None else [str(b) for b in bases]
        self.seed = seed

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        return _CompiledFusionSampler(self, task)


def fusion_decoders(
    methods: Iterable[str] = ("greedy",),
    *,
    bases: Iterable[str] | None = None,
    seed: int | None = None,
) -> dict[str, sinter.Sampler]:
    """Samplers to pass to ``sinter.collect(custom_decoders=...)``.

    Returns ``{"graphsim+fusion-<method>": sampler}``, so tasks made by
    :class:`FusionTask` can pick them with, for example,
    ``decoders=["graphsim+fusion-greedy"]``.

    An *error* is a shot without a correct logical fusion. The custom counts
    split the errors into ``failed`` (a logical parity was not measured) and
    ``wrong`` (both were, but a flip made one wrong).

    Args:
        methods: :class:`graphsim.FusionDecoder` methods. ``"optimal"`` is for
            small codes only.
        bases: The fusion bases the decoders may use, such as ``["XX/ZZ"]``.
            Defaults to the method's own choice. The stats don't record them,
            so don't mix different bases in one CSV.
        seed: Seed of the shots. Leave it as None in sinter, so each compiled
            sampler takes a fresh random seed and worker processes never repeat
            each other's shots. With a seed, batches continue one stream:
            shot i of a compiled sampler is the same however the shots are split.
    """
    bases = None if bases is None else list(bases)
    return {
        f"{_PREFIX}{method}": _FusionSampler(method, bases=bases, seed=seed)
        for method in methods
    }


class _CompiledFusionSampler(sinter.CompiledSampler):
    def __init__(self, parent: _FusionSampler, task: sinter.Task):
        stim_circuit = (
            task.circuit
            if task.circuit is not None
            else stim.Circuit.from_file(task.circuit_path)
        )
        metadata = task.json_metadata
        needed = ("input", "input_b", "n", "p_fail", "p_erase", "p_flip")
        if not isinstance(metadata, Mapping) or any(k not in metadata for k in needed):
            raise ValueError(
                "A fusion sampler needs a task made by graphsim.FusionTask."
            )
        _check_noise(graphsim.Circuit(str(stim_circuit)), pauli=False)

        # Split the circuit back into the two blocks. Code A has n code qubits and one input.
        offset = int(metadata["n"]) + 1
        blocks = (stim.Circuit(), stim.Circuit())
        loss: dict[int, float] = {}
        for inst in stim_circuit.flattened():
            if inst.name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
                continue
            targets = [t.value for t in inst.targets_copy()]
            if inst.name == "HERALDED_ERASE":
                p = inst.gate_args_copy()[0]
                for q in targets:
                    loss[q] = 1 - (1 - loss.get(q, 0.0)) * (1 - p)
                continue
            # Gates on several pairs share one instruction, so take them one group at a time.
            width = 2 if stim.gate_data(inst.name).is_two_qubit_gate else 1
            for i in range(0, len(targets), width):
                group = targets[i : i + width]
                sides = {q >= offset for q in group}
                if len(sides) != 1:
                    raise ValueError(
                        "A fusion task's circuit can't join the two codes."
                    )
                side = int(sides.pop())
                blocks[side].append(inst.name, [q - offset * side for q in group])

        code_a, code_b = (
            graphsim.GraphCode.from_circuit(graphsim.Circuit(str(c)), int(metadata[k]))
            for c, k in zip(blocks, ("input", "input_b"), strict=True)
        )
        qubits = [*code_a.qubits, *(offset + q for q in code_b.qubits)]
        self.transmission = [1 - loss.get(q, 0.0) for q in qubits]
        ancilla_loss = metadata.get("ancilla_loss")
        self.decoder = graphsim.FusionDecoder(
            code_a,
            code_b,
            p_fail=metadata["p_fail"],
            p_erase=metadata["p_erase"],
            p_flip=metadata["p_flip"],
            transmission=self.transmission,
            method=parent.method,
            bases=parent.bases,
            boost=metadata.get("boost", 0),
            ancilla_transmission=None if ancilla_loss is None else 1 - ancilla_loss,
        )
        self.seed = parent.seed if parent.seed is not None else secrets.randbits(64)
        self.next_shot = 0

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()
        shots = max(1, suggested_shots)
        results = self.decoder.sample_shots(
            self.transmission, shots, seed=self.seed, first_shot=self.next_shot
        )
        self.next_shot += shots
        failed = int(np.count_nonzero(results == 0))
        wrong = int(np.count_nonzero(results == 2))
        return sinter.AnonTaskStats(
            shots=shots,
            errors=failed + wrong,
            seconds=time.monotonic() - t0,
            custom_counts=Counter(failed=failed, wrong=wrong),
        )
