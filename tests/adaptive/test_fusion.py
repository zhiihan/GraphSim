"""FusionDecoder: loss-tolerant logical fusion of two graph codes."""

import re

import numpy as np
import pytest
import stim

import graphsim

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]


def pentagon():
    return graphsim.GraphCode.from_edges(PENTAGON, 0)


def five_qubit():
    edges = [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)]
    return graphsim.GraphCode.from_edges(edges, 5)


def pentagon_with_vops():
    """The pentagon code with local Cliffords on some code qubits, so signs and Y matter."""
    reg = graphsim.GraphRegister(5)
    for v in range(5):
        reg.H(v)
    for a, b in PENTAGON:
        reg.CZ(a, b)
    reg.S(1)
    reg.H(2)
    reg.S(3)
    reg.H(3)
    return graphsim.GraphCode(reg, [0])


# Bell et al. (PRX Quantum 4, 020328) Fig. 9b, pentagon (n = 4) with 50% fusions, read off the figure.
PAPER_ADAPTIVE_N4 = {0.001: 0.93, 0.01: 0.92, 0.0324: 0.868, 0.0541: 0.814}
PAPER_TRANSVERSAL_N4 = {0.0541: 0.713, 0.0904: 0.583, 0.1028: 0.545}


def test_bases():
    names = graphsim.FusionBasis.all()
    assert len(names) == 36 == len(set(names))
    assert names[0] == "XX/ZZ"
    b = graphsim.FusionBasis("XZ/ZX")
    assert (b.pa, b.pb, b.qa, b.qb) == ("X", "Z", "Z", "X")
    assert b.partner("X") == "Z" and b.partner("Z") == "X" and b.partner("Y") == "Y"
    for bad in ["XX/XX", "XXZZ", "XA/ZZ", "XX/ZZZ"]:
        with pytest.raises(ValueError):
            graphsim.FusionBasis(bad)


def test_pentagon_matches_bell_fig9b():
    code = pentagon()
    adaptive = graphsim.FusionDecoder(code, p_fail=0.5, method="bell_fixed_pair")
    for loss, p in PAPER_ADAPTIVE_N4.items():
        assert adaptive.success_probability(1 - loss) == pytest.approx(p, abs=0.012)
    for loss, p in PAPER_TRANSVERSAL_N4.items():
        transversal = graphsim.FusionDecoder(
            code, p_fail=0.5, method="transversal", transmission=1 - loss
        )
        assert transversal.success_probability(1 - loss) == pytest.approx(p, abs=0.012)
    # Without loss, four tries at a 50% fusion: at most 1 - 1/16.
    assert adaptive.success_probability(1.0) <= 1 - 1 / 16 + 1e-12


def test_optimal_is_best_on_pentagon():
    code = pentagon()
    bases = ["XX/ZZ", "YY/XX"]
    for eta in [0.8, 0.95]:
        opt = graphsim.FusionDecoder(
            code, p_fail=0.5, method="optimal", transmission=eta, bases=bases
        )
        p_opt = opt.success_probability(eta)
        for method in ["bell_fixed_pair", "greedy", "transversal"]:
            d = graphsim.FusionDecoder(
                code, p_fail=0.5, method=method, transmission=eta, bases=bases
            )
            assert d.success_probability(eta) <= p_opt + 1e-12


def test_monte_carlo_matches_exact():
    code = five_qubit()
    d = graphsim.FusionDecoder(
        code, p_fail=0.3, p_erase=0.05, p_flip=0.1, method="greedy", transmission=0.9
    )
    exact = d.probabilities(0.9)
    assert exact["correct"] < exact["success"]
    shots = d.sample_shots(0.9, 4000, seed=7)
    n = len(shots)
    for rate, p in [
        ((shots > 0).mean(), exact["success"]),
        ((shots == 1).mean(), exact["correct"]),
    ]:
        assert abs(rate - p) < 4 * np.sqrt(p * (1 - p) / n) + 1e-9
    # Batches reproduce the same shots.
    again = np.concatenate(
        [
            d.sample_shots(0.9, 1500, seed=7),
            d.sample_shots(0.9, 2500, seed=7, first_shot=1500),
        ]
    )
    assert (again == shots).all()


def shift_circuit(text, offset):
    """Shift every qubit target of Stim text by offset (rec[...] targets are left alone)."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        shifted = [parts[0]]
        for tok in parts[1:]:
            m = re.fullmatch(r"(!?)([XYZ]?)(\d+)", tok)
            shifted.append(
                f"{m.group(1)}{m.group(2)}{int(m.group(3)) + offset}" if m else tok
            )
        out.append(" ".join(shifted))
    return "\n".join(out)


def check_on_simulator(decoder, state, flips_a=""):
    """Prepare the logical Bell pair (with Paulis `flips_a` on A's input), run the decoding
    with Stim and check that the parities it reads are the expected ones, on every shot."""
    a, b = decoder.code_a, decoder.code_b
    off = a.n + a.k
    ina, inb = a.inputs[0], off + b.inputs[0]
    prep = f"H {ina}\nCX {ina} {inb}\n"
    for p in flips_a:
        prep += f"{p} {ina}\n"
    enc_a = str(a.encoder_circuit())
    enc_b = shift_circuit(str(b.encoder_circuit()), off)
    num_enc = (
        stim.Circuit(enc_a).num_measurements + stim.Circuit(enc_b).num_measurements
    )
    circ = stim.Circuit(prep + enc_a + "\n" + enc_b + "\n" + str(state.circuit()))
    want_xx = int("Z" in flips_a or "Y" in flips_a)
    want_zz = int("X" in flips_a or "Y" in flips_a)
    for row in circ.compile_sampler(seed=1).sample(8):
        results = [int(v) for v in row[num_enc:]]
        assert state.logical_outcomes(results) == (want_xx, want_zz)


@pytest.mark.parametrize(
    "make", [pentagon, five_qubit, pentagon_with_vops], ids=["pentagon", "five", "vops"]
)
@pytest.mark.parametrize("method", ["greedy", "bell_fixed_pair", "transversal"])
def test_decoded_parities_are_right_on_a_simulator(make, method):
    code = make()
    d = graphsim.FusionDecoder(
        code, p_fail=0.4, p_erase=0.05, method=method, transmission=0.85
    )
    checked = 0
    for seed in range(60):
        s = d.sample(0.85, seed=seed)
        if not s.success:
            continue
        for flips in ["", "X", "Z", "Y"]:
            check_on_simulator(d, s, flips)
        checked += 1
    assert checked > 5


def test_every_basis_reads_the_right_parities():
    code = pentagon_with_vops()
    succeeded = 0
    for name in graphsim.FusionBasis.all():
        d = graphsim.FusionDecoder(code, p_fail=0.5, method="greedy", bases=[name])
        for first in ["fail", "success"]:
            s = d.initial_state()
            # The decoder's own choices; the first fusion fails or succeeds, everything after succeeds.
            fused = 0
            while (act := d.next_action(s)) is not None:
                if act.is_fusion:
                    s = s.apply(act, first if fused == 0 else "success")
                    fused += 1
                else:
                    s = s.apply(act, True)
            if s.success:
                succeeded += 1
                check_on_simulator(d, s, "")
                check_on_simulator(d, s, "Y")
    assert succeeded == 72


def test_flips():
    code = pentagon()
    d = graphsim.FusionDecoder(code, p_fail=0.5, method="greedy")
    s = d.initial_state()
    # Failure basis Z (reads Z_a, Z_b): only XX can flip.
    s1 = s.fuse(1, 1, "XX/ZZ", "ZZ", outcome="success", flipped=True)
    assert s1.history[0][0].flippable == "XX"
    assert s1.history[0][0].failure == "ZZ"
    with pytest.raises(ValueError):
        s.fuse(1, 1, "XX/ZZ", "P", outcome="fail", flipped=True)
    # Finish with every other pair fused successfully (not flipped).
    for v in [2, 3, 4]:
        s1 = s1.fuse(v, v, "XX/ZZ", "Z", outcome="success")
    assert s1.success
    xx, _ = s1.logical_operators()
    # The XX read uses the flipped XX parity when its restriction to the pair is XX or YY (= -XX ZZ).
    uses_flipped_xx = xx[1] in "XY"
    assert s1.logical_error == uses_flipped_xx
    # The flipped parity is XX; the ZZ read never uses it.
    d2 = graphsim.FusionDecoder(
        code, p_fail=0.2, p_flip=0.2, method="greedy", transmission=0.95
    )
    p = d2.probabilities(0.95)
    assert 0 < p["correct"] < p["success"] <= min(p["xx"], p["zz"]) + 1e-12


def test_state_api():
    code = pentagon()
    d = graphsim.FusionDecoder(code, p_fail=0.5, method="bell_fixed_pair")
    s = d.initial_state()
    assert not s.success and s.possible
    assert d.next_action(s).is_fusion
    acts = s.actions()
    assert sum(not a.is_fusion for a in acts) == 3 * 8
    assert sum(a.is_fusion for a in acts) == 4 * 4 * 3  # pairs x (failure X, Y or Z)
    s = s.measure("A", 1, "X", arrived=False)
    assert s.lost == [("A", 1)]
    with pytest.raises(ValueError):
        s.measure("A", 1, "Z")
    with pytest.raises(ValueError):
        s.fuse(9, 1)
    other = graphsim.FusionDecoder(code, p_fail=0.5)
    with pytest.raises(ValueError):
        other.next_action(s)
    # Losing every qubit of A ends it.
    for v in [2, 3, 4]:
        s = s.measure(0, v, "Z", arrived=False)
    assert not s.possible and d.next_action(s) is None
    with pytest.raises(ValueError):
        graphsim.FusionDecoder(code, method="nope")
    with pytest.raises(ValueError):
        graphsim.FusionDecoder(
            code, five_qubit(), method="transversal"
        )  # different sizes need pairs
    t = graphsim.FusionDecoder(
        code, five_qubit(), method="transversal", pairs=[(1, 0), (2, 1), (3, 2), (4, 3)]
    )
    assert t.pairs == [(1, 0), (2, 1), (3, 2), (4, 3)]
    assert len(t.transversal_fusions()) == 4


def test_branches_give_the_probabilities():
    """Summing over branches, with the policy's actions, is what probabilities() computes."""
    d = graphsim.FusionDecoder(
        pentagon(), p_fail=0.3, p_erase=0.05, p_flip=0.1, method="greedy"
    )
    eta = 0.9
    total = {"success": 0.0, "correct": 0.0, "xx": 0.0, "zz": 0.0}
    memo = {}

    def value(state):
        action = d.next_action(state)
        if action is None:
            return np.array(
                [
                    state.success,
                    state.success and not state.logical_error,
                    state.xx_recovered,
                    state.zz_recovered,
                ],
                float,
            )
        key = state.key()
        if key not in memo:
            branches = d.branches(state, action, eta)
            assert all(p > 0 for p, _ in branches)
            assert sum(p for p, _ in branches) == pytest.approx(1)
            memo[key] = sum(p * value(s) for p, s in branches)
        return memo[key]

    exact = d.probabilities(eta)
    got = dict(zip(total, value(d.initial_state()), strict=True))
    assert got == pytest.approx({k: exact[k] for k in total})


def test_branch_outcomes():
    d = graphsim.FusionDecoder(
        pentagon(), p_fail=0.25, p_erase=0.0625, p_flip=0.125, transmission=0.5
    )
    s = d.initial_state()
    fusion = next(a for a in s.actions() if a.is_fusion)
    # Success, flipped, failed, erased, and a photon lost.
    probabilities = [p for p, _ in d.branches(s, fusion)]
    assert probabilities == pytest.approx(
        [0.25 * 0.5625, 0.25 * 0.125, 0.25 * 0.25, 0.25 * 0.0625, 0.75]
    )
    single = next(a for a in s.actions() if not a.is_fusion)
    assert [p for p, _ in d.branches(s, single, 0.9)] == pytest.approx([0.9, 0.1])
    assert len({fusion, single, s.actions()[0]}) == 2 + (s.actions()[0] != single)


def test_key_and_terminal():
    d = graphsim.FusionDecoder(pentagon(), p_fail=0.5, method="greedy")
    s = d.initial_state()
    a = s.fuse(1, 1).measure("A", 2, "X")
    b = s.measure("A", 2, "X").fuse(1, 1)
    assert a.key() == b.key() and hash(a.key()) == hash(b.key())
    assert s.fuse(1, 1).key() != s.fuse(1, 1, flipped=True).key()
    assert s.fuse(1, 1).key() != s.fuse(1, 1, outcome="fail").key()
    # An erased fusion reads nothing, the same as losing both qubits.
    lost = s.measure("A", 1, "Z", arrived=False).measure("B", 1, "Z", arrived=False)
    assert s.fuse(1, 1, outcome="erased").key() == lost.key()
    assert not s.terminal and s.actions()
    while (action := d.next_action(s)) is not None:
        s = s.apply(action, "success" if action.is_fusion else True)
    assert s.success and s.terminal and s.actions() == []
