"""LossTask and loss_decoders: Monte Carlo loss-tolerant decoding of a graph code with sinter."""

from __future__ import annotations

import collections
import secrets
import time
from collections.abc import Iterable, Mapping
from typing import Any

import sinter
import stim

import graphsim

from ._sampler import SeededSampler

__all__ = [
    "LossTask",
    "loss_circuit",
    "loss_decoders",
]

# Prefix of the decoder names that loss_decoders gives sinter.
_PREFIX = "graphsim+loss-"

_BASES = ("X", "Y", "Z", "arbitrary")
_METHODS = ("enumerate", "greedy", "optimal")


#: Pauli noise: (px, py, pz) for every code qubit, or one per code qubit.
PauliNoise = tuple[float, float, float] | Iterable[tuple[float, float, float]]


def _per_qubit_pauli(
    pauli: PauliNoise | None, n: int
) -> list[tuple[float, float, float]]:
    if pauli is None:
        return [(0.0, 0.0, 0.0)] * n
    entries = list(pauli)
    if len(entries) == 3 and all(isinstance(p, int | float) for p in entries):
        entries = [tuple(entries)] * n
    if len(entries) != n:
        raise ValueError(
            f"Expected one (px, py, pz) per code qubit ({n}), got {len(entries)}."
        )
    return [(float(px), float(py), float(pz)) for px, py, pz in entries]


def loss_circuit(
    code: graphsim.GraphCode,
    loss: float | Iterable[float],
    pauli: PauliNoise | None = None,
) -> stim.Circuit:
    """The circuit of a loss task: prepare the code's register, then apply noise to the code qubits.

    The register is the progenitor state, with the input vertex entangled
    with the code qubits, prepared from ``|0...0>`` by a Clifford circuit that
    Stim synthesizes from its stabilizers. ``loss`` is one probability for
    every code qubit, or one per code qubit (in the order of ``code.qubits``),
    applied as ``HERALDED_ERASE``. ``pauli`` is ``(px, py, pz)`` for every code
    qubit, or a list with one per code qubit, applied as ``PAULI_CHANNEL_1``.
    The circuit is valid Stim and holds the whole noise model, so it is all a
    sinter task needs, and :meth:`graphsim.GraphCode.from_circuit` gets the
    code back from it.
    """
    qubits = list(code.qubits)
    losses = (
        [float(loss)] * len(qubits)
        if isinstance(loss, int | float)
        else [float(p) for p in loss]
    )
    if len(losses) != len(qubits):
        raise ValueError(
            f"Expected one loss per code qubit ({len(qubits)}), got {len(losses)}."
        )
    stabilizers = [stim.PauliString(s) for s in code.register.stabilizer_list()]
    circuit = stim.Tableau.from_stabilizers(stabilizers).to_circuit("elimination")
    for q, noise in zip(qubits, _per_qubit_pauli(pauli, len(qubits)), strict=True):
        if any(noise):
            circuit.append("PAULI_CHANNEL_1", [q], noise)
    for q, p in zip(qubits, losses, strict=True):
        if not 0 <= p <= 1:
            raise ValueError(f"Every loss must be in [0, 1], got {p}.")
        if p > 0:
            circuit.append("HERALDED_ERASE", [q], p)
    return circuit


class LossTask(sinter.Task):
    """A sinter task that measures a logical qubit of ``code`` under qubit loss and Pauli noise.

    ``loss`` is the chance of losing a code qubit (one minus its
    transmission): one number for all of them, or one per code qubit.
    ``pauli`` is the Pauli noise, ``(px, py, pz)`` for all of them or a list
    with one per code qubit; it needs a decoder for the basis X, Y or Z. The
    circuit is :func:`loss_circuit`. The metadata records the input vertex
    (which the samplers of :func:`loss_decoders` need to rebuild the code),
    ``n`` and, for uniform noise, ``loss`` and ``pauli``. Entries of ``json_metadata`` are
    added to it, and can't replace these.
    """

    def __init__(
        self,
        code: graphsim.GraphCode,
        *,
        loss: float | Iterable[float],
        pauli: PauliNoise | None = None,
        json_metadata: Mapping[str, Any] | None = None,
    ):
        if code.k != 1:
            raise ValueError(
                f"A loss task needs a code with one input, this one has {code.k}."
            )
        metadata: dict[str, Any] = {"input": int(code.inputs[0]), "n": code.n}
        if isinstance(loss, int | float):
            metadata["loss"] = float(loss)
        if pauli is not None:
            pauli = _per_qubit_pauli(pauli, code.n)
            if len(set(pauli)) == 1:
                metadata["pauli"] = list(pauli[0])
        extra = dict(json_metadata or {})
        # The sampler reads "input" back to rebuild the code, so an override would decode another one.
        if taken := sorted(metadata.keys() & extra.keys()):
            raise ValueError(
                f"json_metadata can't set {', '.join(taken)}: the task sets it from the code and the noise."
            )
        metadata.update(extra)
        super().__init__(
            circuit=loss_circuit(code, loss, pauli), json_metadata=metadata
        )


class _LossSampler(SeededSampler):
    """A sinter sampler that decodes a graph code's logical measurement under loss.

    Each shot is one adaptive decoding by :class:`graphsim.LossDecoder`: the
    decoder picks a qubit and a basis, the qubit is lost or not, and so on
    until the logical measurement succeeds or can no longer succeed. A shot
    that fails is an *error*, so sinter's error rate is the logical loss rate.
    With Pauli noise, a shot whose corrected outcome is wrong is an error too;
    the custom counts ``lost`` and ``wrong`` tell them apart. There is no detector error model and no matching decoder; the decoder's
    own policy decides.

    The task's circuit prepares the code from ``|0...0>`` and then applies
    Pauli noise and ``HERALDED_ERASE`` to code qubits; :class:`LossTask` makes one. The code is
    rebuilt with :meth:`graphsim.GraphCode.from_circuit` from the input vertex
    in the task's metadata (``"input"``, default 0), and each code qubit's
    transmission and Pauli noise are read off the circuit.

    Args:
        basis: ``"X"``, ``"Y"``, ``"Z"`` or ``"arbitrary"``.
        method: The decoder's method. ``"greedy"`` (the default) costs
            polynomial time per shot, so it suits codes too large to enumerate.
            ``"enumerate"`` is the paper's policy and ``"optimal"`` the best
            possible one, both for small codes.
        seed: Seed of the shots. Leave it as None in sinter, so each compiled
            sampler takes a fresh random seed and worker processes never repeat
            each other's shots. With a seed, batches continue one stream:
            shot i of a compiled sampler is the same however the shots are split.
    """

    def __init__(
        self, basis: str = "Z", *, method: str = "greedy", seed: int | None = None
    ):
        if basis not in _BASES:
            raise ValueError(
                f"The basis must be one of {', '.join(_BASES)}, not {basis!r}."
            )
        if method not in _METHODS:
            raise ValueError(
                f"The method must be one of {', '.join(_METHODS)}, not {method!r}."
            )
        self.basis = basis
        self.method = method
        self.seed = seed

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        return _CompiledLossSampler(self, task)


def loss_decoders(
    bases: Iterable[str] = ("Z",),
    *,
    methods: Iterable[str] = ("greedy",),
    seed: int | None = None,
) -> dict[str, sinter.Sampler]:
    """Samplers to pass to ``sinter.collect(custom_decoders=...)``.

    Returns one sampler per method and basis, named
    ``"graphsim+loss-<method>:<basis>"``, so tasks can pick them with, for
    example, ``decoders=["graphsim+loss-greedy:Z"]``. Each shot of a sampler
    is one adaptive decoding by :class:`graphsim.LossDecoder`, and a shot that
    fails is an *error*, so sinter's error rate is the logical loss rate. If
    the task has Pauli noise, a wrong logical outcome is an error too, and the
    custom counts ``lost`` and ``wrong`` tell them apart.

    Args:
        bases: Any of ``"X"``, ``"Y"``, ``"Z"`` and ``"arbitrary"``.
        methods: The decoder's methods. ``"greedy"`` costs polynomial time per
            shot, so it suits codes too large to enumerate. ``"enumerate"`` is
            the paper's policy and ``"optimal"`` the best possible one, both
            for small codes.
        seed: Seed of the shots. Leave it as None in sinter, so worker
            processes never repeat each other's shots. With a seed, shot i of
            a compiled sampler is the same however the shots are split.
    """
    return {
        f"{_PREFIX}{method}:{basis}": _LossSampler(basis, method=method, seed=seed)
        for method in methods
        for basis in bases
    }


_PAULI_NOISE = ("X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "PAULI_CHANNEL_1")


def _check_noise(circuit: graphsim.Circuit, *, pauli: bool) -> None:
    """Only gates, then loss (and one-qubit Pauli noise, with ``pauli``).

    Other noise would make a failed shot mean something else.
    """
    allowed = ("HERALDED_ERASE", *_PAULI_NOISE) if pauli else ("HERALDED_ERASE",)
    noise = False
    for inst in circuit:
        name = inst.name
        if name in allowed:
            noise = True
        elif name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
            continue
        elif noise or name == "REPEAT" or inst.gate_args_copy():
            raise ValueError(
                "The task's circuit must prepare the code and then only apply HERALDED_ERASE"
                f"{' and one-qubit Pauli noise' if pauli else ''}, but it has {name}{' after noise' if noise else ' with arguments'}."
            )


def _pauli_noise(circuit: graphsim.Circuit) -> dict[int, tuple[float, float, float]]:
    """The Pauli noise on each qubit as (px, py, pz), with several channels on one qubit composed."""
    out: dict[int, tuple[float, float, float]] = {}
    for inst in circuit:
        if inst.name not in _PAULI_NOISE:
            continue
        args = inst.gate_args_copy()
        if inst.name == "PAULI_CHANNEL_1":
            x, y, z = args
        elif inst.name == "DEPOLARIZE1":
            x = y = z = args[0] / 3
        else:
            x, y, z = (args[0] if inst.name[0] == p else 0.0 for p in "XYZ")
        i = 1 - x - y - z
        for target in inst.targets_copy():
            a, b, c = out.get(target.value, (0.0, 0.0, 0.0))
            o = 1 - a - b - c
            out[target.value] = (
                o * x + a * i + b * z + c * y,
                o * y + b * i + a * z + c * x,
                o * z + c * i + a * y + b * x,
            )
    return out


class _CompiledLossSampler(sinter.CompiledSampler):
    def __init__(self, parent: _LossSampler, task: sinter.Task):
        stim_circuit = (
            task.circuit
            if task.circuit is not None
            else stim.Circuit.from_file(task.circuit_path)
        )
        circuit = graphsim.Circuit(str(stim_circuit))
        _check_noise(circuit, pauli=True)
        metadata = task.json_metadata if isinstance(task.json_metadata, Mapping) else {}
        code = graphsim.GraphCode.from_circuit(circuit, int(metadata.get("input", 0)))
        noise = _pauli_noise(circuit)
        pauli = [noise.get(q, (0.0, 0.0, 0.0)) for q in code.qubits]
        self.noisy = any(map(any, pauli))
        transmission = circuit.transmission()
        self.transmission = [float(transmission[q]) for q in code.qubits]
        self.decoder = graphsim.LossDecoder(
            code,
            parent.basis,
            transmission=self.transmission,
            method=parent.method,
            pauli=pauli if self.noisy else None,
        )
        self.seed = parent.seed if parent.seed is not None else secrets.randbits(64)
        self.next_shot = 0

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()
        shots = max(1, suggested_shots)
        if self.noisy:
            faults = self.decoder.sample_faults(
                self.transmission, shots, seed=self.seed, first_shot=self.next_shot
            )
            self.next_shot += shots
            lost, wrong = int((faults == 1).sum()), int((faults == 2).sum())
            return sinter.AnonTaskStats(
                shots=shots,
                errors=lost + wrong,
                seconds=time.monotonic() - t0,
                custom_counts=collections.Counter(lost=lost, wrong=wrong),
            )
        ok = self.decoder.sample_shots(
            self.transmission, shots, seed=self.seed, first_shot=self.next_shot
        )
        self.next_shot += shots
        return sinter.AnonTaskStats(
            shots=shots,
            errors=shots - int(ok.sum()),
            seconds=time.monotonic() - t0,
        )
