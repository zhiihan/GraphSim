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
    # With one fusion and single-qubit measurements there is no check: a flip goes unnoticed.
    one = d.initial_state()
    flipped = False
    while (act := d.next_action(one)) is not None:
        one = one.apply(act, "success", flipped=act.is_fusion)
        flipped |= act.is_fusion
    assert flipped and one.num_fusions == 1 and one.checks() == []
    assert one.logical_error and one.accepted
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


FLIP_BASES = ["XX/ZZ", "YY/XX"]


def flip_decoder(code, method, eta, weight, p_fail=0.4, p_flip=0.06, **kwargs):
    if method != "greedy":
        kwargs["bases"] = FLIP_BASES
    return graphsim.FusionDecoder(
        code,
        p_fail=p_fail,
        p_flip=p_flip,
        method=method,
        transmission=eta,
        flip_weight=weight,
        **kwargs,
    )


@pytest.mark.parametrize("make", [pentagon_with_vops, five_qubit], ids=["vops", "five"])
@pytest.mark.parametrize("method", ["greedy", "bell_fixed_pair", "transversal"])
def test_flip_correction_on_a_simulator(make, method):
    """Flip the recorded parities as the state says, and decode the real measurement record."""
    code = make()
    d = flip_decoder(code, method, 0.95, 5.0, p_flip=0.2)
    off = code.n + code.k
    enc = (
        str(code.encoder_circuit())
        + "\n"
        + shift_circuit(str(code.encoder_circuit()), off)
    )
    num_enc = stim.Circuit(enc).num_measurements
    ina, inb = code.inputs[0], off + code.inputs[0]
    seen = {"checked": 0, "error": 0, "caught": 0}
    for seed in range(150):
        s = d.sample(seed=seed)
        if not s.success:
            continue
        # The parity a flip makes wrong: record r (P_a P_b) or r + 1 (Q_a Q_b) of its MPP.
        wrong, r = [], 0
        for act, outcome, flipped in s.history:
            if act.is_fusion and outcome == "success":
                if flipped:
                    reads_p = act.failure == act.basis.pa + act.basis.pb
                    wrong.append(r + 1 if reads_p else r)
                r += 2
            elif act.is_fusion and outcome == "fail":
                r += 2
            elif not act.is_fusion and outcome == "success":
                r += 1
        prep = f"H {ina}\nCX {ina} {inb}\nZ {ina}\n"  # X_a X_b = -1, Z_a Z_b = +1
        circ = stim.Circuit(prep + enc + "\n" + str(s.circuit()))
        for row in circ.compile_sampler(seed=seed).sample(3):
            clean = [int(v) for v in row[num_enc:]]
            assert s.logical_outcomes(clean) == (1, 0)
            results = list(clean)
            for i in wrong:
                results[i] ^= 1
            assert (s.logical_outcomes(results) != (1, 0)) == s.logical_error
            assert s.confidence(results) == pytest.approx(s.confidence())
            seen["caught"] += bool(wrong) and s.confidence(results) != s.confidence(
                clean
            )
        seen["checked"] += bool(s.checks())
        seen["error"] += s.logical_error
    assert min(seen.values()) > 5, seen


@pytest.mark.parametrize("method", ["greedy", "bell_fixed_pair", "transversal"])
def test_flip_probabilities_match_branches(method):
    """probabilities() agrees with walking every branch, flips included, one state at a time."""
    d = flip_decoder(pentagon(), method, 0.9, 10.0)
    total = {"success": 0.0, "correct": 0.0, "wrong": 0.0}
    stack = [(1.0, d.initial_state())]
    while stack:
        p, s = stack.pop()
        act = d.next_action(s)
        if act is not None:
            stack += [(p * q, t) for q, t in d.branches(s, act)]
        elif s.success:
            total["success"] += p
            if s.accepted:
                total["wrong" if s.logical_error else "correct"] += p
    exact = d.probabilities()
    for k, v in total.items():
        assert exact[k] == pytest.approx(v, abs=1e-12)
    assert exact["correct"] + exact["wrong"] < exact["success"]  # some are rejected
    shots = d.sample_shots(0.9, 4000, seed=3)
    for code, p in [
        (0, 1 - exact["success"]),
        (1, exact["correct"]),
        (2, exact["wrong"]),
        (3, exact["success"] - exact["correct"] - exact["wrong"]),
    ]:
        assert abs((shots == code).mean() - p) < 4 * np.sqrt(p * (1 - p) / 4000) + 1e-9


@pytest.mark.parametrize("eta", [1.0, 0.95])
def test_flip_weight_pays_off(eta):
    weight = 20.0

    def value(p):
        return p["correct"] - weight * p["wrong"]

    def run(method, w):
        d = flip_decoder(pentagon(), method, eta, w, p_fail=0.25, p_flip=0.015)
        return d.probabilities()

    best = value(run("optimal", weight))
    for method in ["greedy", "bell_fixed_pair", "transversal"]:
        plain, aware = run(method, 0.0), run(method, weight)
        assert value(aware) > value(plain)
        assert aware["wrong"] < 0.6 * plain["wrong"]
        if method != "greedy":  # greedy may use more bases than this optimal one
            assert value(aware) <= best + 1e-12
        # Without checks, a success rests on one fusion or more: 2% of them flip.
        assert plain["wrong"] >= 0.02 * plain["success"] - 1e-12
    if eta == 1.0:
        assert value(run("transversal", weight)) == pytest.approx(best)


def test_flip_weight_edges():
    code = pentagon()
    # Nothing can flip: the weight changes nothing.
    for method in ["greedy", "bell_fixed_pair", "transversal"]:
        a = flip_decoder(code, method, 0.9, 0.0, p_flip=0.0)
        b = flip_decoder(code, method, 0.9, 50.0, p_flip=0.0)
        assert a.probabilities() == b.probabilities()
    d = flip_decoder(code, "bell_fixed_pair", 0.9, 7.0)
    assert d.flip_weight == 7.0
    for bad in [-1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            graphsim.FusionDecoder(code, flip_weight=bad)
    s = d.initial_state()
    assert not s.accepted
    for f in (s.checks, s.confidence):
        with pytest.raises(ValueError):
            f()
    # The failure basis decides which parity can flip, so it is part of the key.
    assert s.fuse(1, 1, failure="P").key() != s.fuse(1, 1, failure="Q").key()
    # After success, a flip-aware decoding can go on until the qubits run out.
    for v in [1, 2, 3]:
        s = s.fuse(v, v)
    assert s.success and not s.terminal and s.actions()
    s = s.fuse(4, 4)
    assert s.terminal and s.actions() == [] and d.next_action(s) is None


@pytest.mark.parametrize("boost", [0, 1, 2])
def test_a_lost_ancilla_erases_a_boosted_fusion(boost):
    photons, p_fail, eta = 2 ** (boost + 1), 2.0 ** -(boost + 1), 0.9
    d = graphsim.FusionDecoder(pentagon(), boost=boost)
    assert (d.boost, d.p_fail, d.ancilla_transmission) == (boost, p_fail, None)
    s = d.initial_state()
    fusion = next(a for a in s.actions() if a.is_fusion)
    got = {t.history[-1][1]: (p, t) for p, t in d.branches(s, fusion, eta)}
    expected = {
        "success": (1 - p_fail) * eta**photons,
        "fail": p_fail * eta**photons,
        "lost": 1 - eta**2,
    }
    if boost:
        expected["erased"] = eta**2 - eta**photons
        assert got["erased"][1].lost == [("A", fusion.a), ("B", fusion.b)]
    assert {k: p for k, (p, _) in got.items()} == pytest.approx(expected)


def test_ancilla_transmission():
    code = pentagon()
    s = graphsim.FusionDecoder(code, boost=1).initial_state()
    fusion = next(a for a in s.actions() if a.is_fusion)

    def success(eta, **kwargs):
        d = graphsim.FusionDecoder(code, boost=1, **kwargs)
        branches = d.branches(d.initial_state(), fusion, eta)
        return next((p for p, t in branches if t.history[-1][1] == "success"), 0)

    # By default the two ancillas are as lossy as the two photons being fused.
    eta = [1.0] * 8
    eta[code.qubits.index(fusion.a)] = 0.8
    eta[4 + code.qubits.index(fusion.b)] = 0.5
    assert success(eta) == pytest.approx(0.75 * 0.4**2)
    assert success(eta, ancilla_transmission=0.9) == pytest.approx(0.75 * 0.4 * 0.81)
    assert success(1.0, ancilla_transmission=0.0) == 0
    assert success(0.0) == 0


@pytest.mark.parametrize(
    "method", ["bell_fixed_pair", "greedy", "transversal", "optimal"]
)
@pytest.mark.parametrize("flip_weight", [0, 20])
def test_boost_matches_rates_set_by_hand(method, flip_weight):
    """At one transmission, boosting is the same as rates that already count the ancillas."""
    code = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 0)], 0)
    eta, p_flip = 0.93, 0.02
    ancillas = eta**2
    common = {"method": method, "transmission": eta, "flip_weight": flip_weight}
    boosted = graphsim.FusionDecoder(code, boost=1, p_flip=p_flip, **common)
    by_hand = graphsim.FusionDecoder(
        code,
        p_fail=0.25 * ancillas,
        p_erase=1 - ancillas,
        p_flip=p_flip * ancillas,
        **common,
    )
    exact = boosted.probabilities(eta)
    assert exact == pytest.approx(by_hand.probabilities(eta))
    shots = boosted.sample_shots(eta, 20_000, seed=4)
    for got, p in [
        ((shots > 0).mean(), exact["success"]),
        ((shots == 1).mean(), exact["correct"]),
    ]:
        assert abs(got - p) <= 5 * np.sqrt(p * (1 - p) / len(shots))


def test_boost_arguments():
    code = pentagon()
    assert graphsim.FusionDecoder(code).p_fail == 0.5
    assert graphsim.FusionDecoder(code, boost=1, p_fail=0.3).p_fail == 0.3
    assert "boost=2" in repr(graphsim.FusionDecoder(code, boost=2))
    for bad in [{"boost": -1}, {"boost": 11}, {"ancilla_transmission": 1.5}]:
        with pytest.raises(ValueError, match=next(iter(bad))):
            graphsim.FusionDecoder(code, **bad)


def test_choosing_the_boost_level_of_each_fusion():
    d = graphsim.FusionDecoder(pentagon(), boost=[1, 0], transmission=0.9)
    assert (d.boost, d.p_fail, d.p_flip) == ((0, 1), (0.5, 0.25), (0, 0))
    s = d.initial_state()
    fusions = [a for a in s.actions() if a.is_fusion]
    # Per pair of qubits: 6 pairings, 3 failure bases and 2 levels.
    assert len(fusions) == len(set(fusions)) == 16 * 6 * 3 * 2
    plain, boosted = (next(a for a in fusions if a.boost == k) for k in (0, 1))
    assert plain != boosted
    assert "boost" not in repr(plain) and repr(boosted).endswith(", boost 1)")
    for fusion, p in [(plain, 0.5 * 0.9**2), (boosted, 0.75 * 0.9**4)]:
        assert d.branches(s, fusion)[0][0] == pytest.approx(p)
        assert s.apply(fusion, "success").history[-1][0] == fusion
    # Without flips the level of a fusion that succeeded makes no difference.
    assert s.apply(plain, "success").key() == s.apply(boosted, "success").key()
    assert s.fuse(1, 1).history[-1][0].boost == 0
    assert s.fuse(1, 1, boost=1).history[-1][0].boost == 1
    with pytest.raises(ValueError, match="no fusions at boost level 2"):
        s.fuse(1, 1, boost=2)

    flips = graphsim.FusionDecoder(pentagon(), boost=[0, 1], p_flip=[0.1, 0.01])
    s = flips.initial_state()
    assert s.fuse(1, 1).key() != s.fuse(1, 1, boost=1).key()


@pytest.mark.parametrize("method", ["greedy", "transversal", "optimal"])
@pytest.mark.parametrize("flip_weight", [0, 20])
def test_choice_of_level_matches_branches(method, flip_weight):
    """probabilities() and the sampler agree with a walk over branches when levels are mixed."""
    code = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 0)], 0)
    d = graphsim.FusionDecoder(
        code,
        boost=[0, 1],
        p_flip=[0.05, 0.02],
        flip_weight=flip_weight,
        transmission=0.92,
        method=method,
        bases=["XX/ZZ", "YY/XX"],
    )
    memo = {}

    def value(state):
        action = d.next_action(state)
        if action is None:
            right = state.success and state.accepted and not state.logical_error
            return np.array([state.success, right], float)
        key = state.key()
        if key not in memo:
            memo[key] = sum(p * value(s) for p, s in d.branches(state, action))
        return memo[key]

    exact = d.probabilities()
    assert value(d.initial_state()) == pytest.approx(
        [exact["success"], exact["correct"]]
    )
    shots = d.sample_shots(0.92, 20_000, seed=2)
    p = exact["success"]
    assert abs((shots > 0).mean() - p) <= 5 * np.sqrt(p * (1 - p) / len(shots))


@pytest.mark.parametrize("flip_weight", [0, 20])
def test_optimal_choice_of_level_is_at_least_the_best_fixed_one(flip_weight):
    def score(boost, p_flip, eta):
        d = graphsim.FusionDecoder(
            pentagon(),
            boost=boost,
            p_flip=p_flip,
            flip_weight=flip_weight,
            transmission=eta,
            method="optimal",
            bases=["XX/ZZ", "YY/XX"],
        )
        p = d.probabilities()
        return p["correct"] - flip_weight * p["wrong"]

    mixed = score([0, 1], [0.01, 0.015], 0.93)
    fixed = max(score(0, 0.01, 0.93), score(1, 0.015, 0.93))
    assert mixed > fixed + 1e-3


def test_boost_level_arguments():
    code = pentagon()
    for bad, match in [
        ({"boost": []}, "at least one level"),
        ({"boost": [0, 0]}, "twice"),
        ({"boost": [0, 1], "p_fail": 0.5}, "one value per level"),
        ({"boost": [0, 1], "p_flip": [0.1]}, "one value per boost level"),
    ]:
        with pytest.raises(ValueError, match=match):
            graphsim.FusionDecoder(code, **bad)
