"""Loss-tolerant decoding of graph codes.

Photon loss erases a qubit and tells you which one. A graph code can still
perform a logical operation after some of its qubits are lost, if it has
another measurement pattern that avoids them. :class:`LossDecoder` finds those
patterns for a one-qubit code and decides, measurement by measurement, which
qubit to measure next given which earlier measurements succeeded.

This follows Bell, Pettersson and Paesani, "Optimizing graph codes for
measurement-based loss tolerance", PRX Quantum 4, 020328 (2023). The reference
implementation is https://github.com/tomjbell/LTdecode (``FastDecoder``).

The logical qubit is *teleported* to a code qubit ``t`` and ``t`` is measured
in an arbitrary basis, which makes an effective logical measurement in that
basis. A *strategy* is a Pauli pattern on the other code qubits that does it:
the product of two stabilizer elements of the register (the code together
with its input, as a Choi state) that anticommute on the input and on ``t``
and commute everywhere else. Measuring the pattern projects the input onto
``t``, up to a Pauli that the outcomes tell. Signs and Pauli corrections are
not tracked here: the decoder chooses *what* to measure.

GPL-2.0-or-later, like the rest of GraphSim.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import product

from graphsim._core import GraphCode

__all__ = ["Decoding", "LossDecoder", "Measurement", "Strategy"]

#: Arbitrary-basis measurement of the target qubit.
ARBITRARY = "arbitrary"

_MAX_QUBITS = 20


@dataclass(frozen=True)
class Measurement:
    """A single-qubit measurement to attempt: a vertex of the register and a basis.

    ``basis`` is ``"X"``, ``"Y"`` or ``"Z"`` for a Pauli measurement, or
    ``"arbitrary"`` for the target qubit, which carries the logical measurement.
    """

    qubit: int
    basis: str


@dataclass(frozen=True)
class Strategy:
    """A way to teleport the logical qubit onto ``target`` by Pauli measurements.

    ``pattern`` maps each qubit to measure to ``"X"``, ``"Y"`` or ``"Z"``; it
    never includes ``target``. ``checks`` are the two stabilizer elements (on
    the code qubits, without ``target``) whose union is the pattern.
    """

    target: int
    pattern: dict[int, str]
    checks: tuple[str, str]

    @property
    def weight(self) -> int:
        return len(self.pattern)

    def pauli_string(self, qubits: Sequence[int]) -> str:
        """The pattern as a Pauli string over ``qubits`` (identity at the target)."""
        return "".join(self.pattern.get(q, "I") for q in qubits)


@dataclass(frozen=True)
class Decoding:
    """Where a decoding has got to, given the outcomes so far.

    ``next`` is the measurement to attempt next, or None when ``finished``.
    ``success`` is None until finished, then whether the effective logical
    measurement was achieved. ``lost`` are the qubits found lost,
    ``measured`` are the (successful) measurements so far in order.
    """

    finished: bool
    success: bool | None
    next: Measurement | None
    measured: tuple[Measurement, ...]
    lost: tuple[int, ...]
    strategy: Strategy | None
    outcomes: tuple[bool, ...]


class _NeedOutcome(Exception):
    def __init__(self, measurement: Measurement):
        self.measurement = measurement


def _parse(pauli: str) -> tuple[int, int]:
    """X and Z bitmasks of a Pauli string (the sign is dropped)."""
    body = pauli.lstrip("+-i")
    x = z = 0
    for j, c in enumerate(body):
        if c in "XY":
            x |= 1 << j
        if c in "ZY":
            z |= 1 << j
        if c not in "IXYZ":
            raise ValueError(f"Unexpected character {c!r} in Pauli string {pauli!r}")
    return x, z


def _letter(x: int, z: int, q: int) -> str:
    return "IXZY"[((x >> q) & 1) | (((z >> q) & 1) << 1)]


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


class _Strat:
    """A strategy over positions 0 (the input) to n (code qubits), as bitmasks."""

    __slots__ = ("c1", "c2", "support", "target", "weight", "x", "z")

    def __init__(
        self, target: int, x: int, z: int, c1: tuple[int, int], c2: tuple[int, int]
    ):
        self.target = target
        self.x = x
        self.z = z
        self.support = x | z
        self.weight = self.support.bit_count()
        self.c1 = c1
        self.c2 = c2


class LossDecoder:
    """Decision-tree decoder for the loss tolerance of a one-qubit graph code.

    Parameters
    ----------
    code
        A :class:`~graphsim.GraphCode` with exactly one input (``k == 1``).

    Notes
    -----
    Building the decoder enumerates all 2^(n+1) elements of the stabilizer
    group of the register, so it suits codes up to about a dozen qubits, the
    size of the codes in the paper.

    The decoder is deterministic: the next measurement is a function of the
    outcomes so far, and ties between equally good strategies go to the
    last in a fixed order (target, weight, then the pattern's bits), as in
    the reference implementation. Equally good strategies can still differ in
    how well they cope with later losses, so another tie-break can give a
    slightly different success probability.

    Examples
    --------
    >>> import graphsim
    >>> reg = graphsim.GraphRegister(6)
    >>> for v in range(6):
    ...     reg.H(v)
    >>> for i in range(5):
    ...     reg.CZ(i, (i + 1) % 5)
    ...     reg.CZ(5, i)
    >>> decoder = graphsim.LossDecoder(graphsim.GraphCode(reg, inputs=[5]))
    >>> decoder.decode([]).next
    Measurement(qubit=4, basis='arbitrary')
    """

    def __init__(self, code: GraphCode):
        if code.k != 1:
            raise ValueError(
                f"LossDecoder needs a code with one logical qubit, got k = {code.k}"
            )
        if code.n + 1 > _MAX_QUBITS:
            raise ValueError(
                f"LossDecoder enumerates the 2^(n+1) stabilizer group, so n is limited to {_MAX_QUBITS - 1}"
            )
        self._code = code
        self._qubits = list(code.qubits)
        self._n = code.n
        # Position 0 is the input, position j + 1 is code qubit qubits[j].
        order = [code.inputs[0], *self._qubits]
        reg = code.register
        gens = []
        for s in reg.stabilizer_list():
            body = s.lstrip("+-i")
            gens.append(_parse("".join(body[v] for v in order)))
        self._group = self._enumerate_group(gens)
        self._strategies = self._find_strategies()
        self._pick_cache: dict[tuple, int | None] = {}
        self._remaining_cache: dict[tuple, tuple[int, ...]] = {}

    # ------------------------------------------------------------------
    # Strategies

    @staticmethod
    def _enumerate_group(gens: list[tuple[int, int]]) -> list[tuple[int, int]]:
        group = [(0, 0)]
        for gx, gz in gens:
            group += [(x ^ gx, z ^ gz) for x, z in group]
        return group

    def _is_trivial(
        self, x: int, z: int, by_support: dict[int, list[tuple[int, int]]]
    ) -> bool:
        """Is this the product of two stabilizer elements on disjoint supports?"""
        supp = x | z
        sub = (supp - 1) & supp
        while sub:
            for ax, az in by_support.get(sub, ()):
                if ax == x & sub and az == z & sub:
                    return True
            sub = (sub - 1) & supp
        return False

    def _find_strategies(self) -> list[_Strat]:
        n = self._n
        by_support: dict[int, list[tuple[int, int]]] = {}
        for x, z in self._group:
            if x | z:
                by_support.setdefault(x | z, []).append((x, z))
        strategies: list[_Strat] = []
        for t in range(1, n + 1):
            others = ((1 << (n + 1)) - 1) & ~(1 | (1 << t))
            buckets: dict[tuple[str, str], list[tuple[int, int]]] = {}
            for x, z in self._group:
                if not (x | z) & 1 or not (x | z) >> t & 1:
                    continue
                if self._is_trivial(x, z, by_support):
                    continue
                key = (_letter(x, z, 0), _letter(x, z, t))
                buckets.setdefault(key, []).append((x, z))
            found: dict[tuple[int, int], _Strat] = {}
            keys = sorted(buckets)
            for k1, k2 in product(keys, keys):
                # Different letters on the input and on the target: anticommuting there.
                if not (k1 < k2 and k1[0] != k2[0] and k1[1] != k2[1]):
                    continue
                for x1, z1 in buckets[k1]:
                    for x2, z2 in buckets[k2]:
                        if ((x1 & z2) ^ (z1 & x2)) & others:
                            continue
                        px, pz = (x1 | x2) & others, (z1 | z2) & others
                        # Where both are non-trivial they agree, as they commute there.
                        if (px, pz) not in found:
                            found[(px, pz)] = _Strat(
                                t,
                                px,
                                pz,
                                (x1 & others, z1 & others),
                                (x2 & others, z2 & others),
                            )
            strategies += sorted(found.values(), key=lambda s: (s.weight, s.x, s.z))
        return strategies

    def strategies(self) -> list[Strategy]:
        """Every measurement strategy of the code, by target and then by weight."""
        return [self._export(s) for s in self._strategies]

    def _export(self, s: _Strat) -> Strategy:
        pattern = {self._qubits[p - 1]: _letter(s.x, s.z, p) for p in _bits(s.support)}
        checks = (
            "".join(_letter(*s.c1, p) for p in range(1, self._n + 1)),
            "".join(_letter(*s.c2, p) for p in range(1, self._n + 1)),
        )
        return Strategy(self._qubits[s.target - 1], pattern, checks)

    @property
    def code(self) -> GraphCode:
        return self._code

    # ------------------------------------------------------------------
    # The decision procedure

    def _remaining(self, lost: int, arb: int, px: int, pz: int) -> tuple[int, ...]:
        """Indices of the strategies still possible after these measurements."""
        key = (lost, arb, px, pz)
        cached = self._remaining_cache.get(key)
        if cached is None:
            cached = self._filter(range(len(self._strategies)), lost, arb, px, pz)
            self._remaining_cache[key] = cached
        return cached

    def _filter(
        self, indices: Iterable[int], lost: int, arb: int, px: int, pz: int
    ) -> tuple[int, ...]:
        done = px | pz
        out = []
        for i in indices:
            s = self._strategies[i]
            if s.support & (lost | arb) or lost >> s.target & 1 or done >> s.target & 1:
                continue
            # Compatible: no qubit where both measure a different Pauli.
            if done & s.support & ((px ^ s.x) | (pz ^ s.z)):
                continue
            out.append(i)
        return tuple(out)

    def _pick(self, lost: int, arb: int, px: int, pz: int, current: int | None) -> int:
        """The best strategy, among those of the current target if there is one.

        Fewest qubits whose loss would leave no strategy, then the least
        weight, then the fewest X or Y measurements.
        """
        key = (lost, arb, px, pz, current)
        cached = self._pick_cache.get(key)
        if cached is not None:
            return cached
        remaining = self._remaining(lost, arb, px, pz)
        done = px | pz
        best = remaining[0]
        lowest_uncorrectable = lowest_weight = self._n + 1
        lowest_non_z = self._n + 1
        sub_cache: dict[int, tuple[int, ...]] = {}
        for i in remaining:
            s = self._strategies[i]
            if current is not None and s.target != current:
                continue
            if s.weight > lowest_weight:
                continue
            sub = sub_cache.get(s.target)
            if sub is None:
                sub = sub_cache[s.target] = self._filter(
                    remaining, lost, arb | 1 << s.target, px, pz
                )
            not_tolerant = sum(
                not self._filter(sub, lost | 1 << q, arb | 1 << s.target, px, pz)
                for q in _bits(s.support & ~done)
            )
            non_z = s.x.bit_count()
            if (not_tolerant, s.weight, non_z) <= (
                lowest_uncorrectable,
                lowest_weight,
                lowest_non_z,
            ):
                best, lowest_uncorrectable, lowest_weight, lowest_non_z = (
                    i,
                    not_tolerant,
                    s.weight,
                    non_z,
                )
        self._pick_cache[key] = best
        return best

    def _run(
        self, ask: Callable[[Measurement], bool]
    ) -> tuple[bool, _Strat | None, int, list[Measurement]]:
        """Run the decision procedure, calling ``ask`` for each measurement to attempt."""
        lost = arb = px = pz = 0
        measured: list[Measurement] = []
        current: int | None = None
        remaining = self._remaining(lost, arb, px, pz)
        if not remaining:
            return False, None, lost, measured
        strat = self._strategies[self._pick(lost, arb, px, pz, current)]
        current = strat.target
        target_measured = False

        def finished() -> tuple[bool, bool]:
            if (
                (px ^ strat.x) & strat.support == 0
                and (pz ^ strat.z) & strat.support == 0
                and arb >> current & 1
            ):
                return True, True
            if not remaining:
                return True, False
            return False, False

        done_, ok = False, False
        while not done_:
            while not target_measured:
                strat = self._strategies[self._pick(lost, arb, px, pz, current)]
                current = strat.target
                if arb >> current & 1:
                    target_measured = True
                else:
                    if ask(Measurement(self._qubits[current - 1], ARBITRARY)):
                        arb |= 1 << current
                        measured.append(
                            Measurement(self._qubits[current - 1], ARBITRARY)
                        )
                        target_measured = True
                    else:
                        lost |= 1 << current
                    remaining = self._remaining(lost, arb, px, pz)
                done_, ok = finished()
                if remaining:
                    strat = self._strategies[self._pick(lost, arb, px, pz, current)]
                    current = strat.target
                    target_measured = bool(arb >> current & 1)
                if done_:
                    break
            if done_:
                break
            q = min(_bits(strat.support & ~(px | pz)))
            letter = _letter(strat.x, strat.z, q)
            if ask(Measurement(self._qubits[q - 1], letter)):
                px |= strat.x & (1 << q)
                pz |= strat.z & (1 << q)
                measured.append(Measurement(self._qubits[q - 1], letter))
            else:
                lost |= 1 << q
            remaining = self._remaining(lost, arb, px, pz)
            if remaining:
                strat = self._strategies[self._pick(lost, arb, px, pz, current)]
                current = strat.target
                target_measured = bool(arb >> current & 1)
            done_, ok = finished()
        return ok, strat if ok else None, lost, measured

    def decode(self, outcomes: Sequence[bool] = ()) -> Decoding:
        """Replay a decoding from the outcomes of its measurements so far.

        ``outcomes[i]`` says whether the i-th measurement the decoder asked
        for succeeded (True) or its qubit was lost (False). The result says
        what to measure next, or that decoding has finished. Call it again
        with one more outcome after each attempt::

            outcomes = []
            while not (d := decoder.decode(outcomes)).finished:
                outcomes.append(attempt(d.next.qubit, d.next.basis))
        """
        outcomes = tuple(bool(o) for o in outcomes)
        asked = 0

        def ask(m: Measurement) -> bool:
            nonlocal asked
            if asked == len(outcomes):
                raise _NeedOutcome(m)
            asked += 1
            return outcomes[asked - 1]

        try:
            ok, strat, lost, measured = self._run(ask)
        except _NeedOutcome as need:
            # Recompute the state seen so far for the report.
            lost_q, measured_q = self._replay(outcomes)
            return Decoding(
                False,
                None,
                need.measurement,
                tuple(measured_q),
                tuple(lost_q),
                None,
                outcomes,
            )
        if asked != len(outcomes):
            raise ValueError(
                f"Decoding finished after {asked} measurements but {len(outcomes)} outcomes were given"
            )
        return Decoding(
            True,
            ok,
            None,
            tuple(measured),
            tuple(self._qubits[q - 1] for q in _bits(lost)),
            self._export(strat) if strat is not None else None,
            outcomes,
        )

    def _replay(
        self, outcomes: tuple[bool, ...]
    ) -> tuple[list[int], list[Measurement]]:
        asked: list[Measurement] = []

        def ask(m: Measurement) -> bool:
            if len(asked) == len(outcomes):
                raise _NeedOutcome(m)
            asked.append(m)
            return outcomes[len(asked) - 1]

        try:
            self._run(ask)
        except _NeedOutcome:
            pass
        lost = [m.qubit for m, ok in zip(asked, outcomes, strict=True) if not ok]
        return lost, [m for m, ok in zip(asked, outcomes, strict=True) if ok]

    # ------------------------------------------------------------------
    # Statistics

    def sample(self, transmission: float, rng: random.Random | None = None) -> Decoding:
        """Decode once, with each measurement succeeding with probability ``transmission``.

        Pass a :class:`random.Random` for reproducible shots.
        """
        if not 0 <= transmission <= 1:
            raise ValueError("transmission must be in [0, 1]")
        rng = rng or random.Random()
        outcomes: list[bool] = []
        while not (d := self.decode(outcomes)).finished:
            outcomes.append(rng.random() < transmission)
        return d

    def outcome_counts(self) -> dict[tuple[int, int], int]:
        """Walk the whole decision tree and count its successful leaves.

        Returns ``{(successes, losses): leaves}``: each way decoding can
        succeed uses that many successful and lost measurements. Cached.
        """
        if not hasattr(self, "_counts"):
            counts: Counter[tuple[int, int]] = Counter()
            stack: list[tuple[bool, ...]] = [()]
            while stack:
                outcomes = stack.pop()
                d = self.decode(outcomes)
                if d.finished:
                    if d.success:
                        counts[(sum(outcomes), len(outcomes) - sum(outcomes))] += 1
                else:
                    stack.append((*outcomes, True))
                    stack.append((*outcomes, False))
            self._counts = dict(sorted(counts.items()))
        return self._counts

    def success_probability(self, transmission: float) -> float:
        """The probability of an effective logical measurement when each qubit survives with probability ``transmission``.

        Exact: the sum over the decision tree's successful leaves.
        """
        if not 0 <= transmission <= 1:
            raise ValueError("transmission must be in [0, 1]")
        return sum(
            leaves * transmission**s * (1 - transmission) ** f
            for (s, f), leaves in self.outcome_counts().items()
        )
