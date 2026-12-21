"""Tests for LossDecoder.State: a loss decoding stepped one attempt at a time by the caller.

Following state.policy_action() from initial_state() must be exactly the decoding
that decode(outcomes) replays, for every method and basis; the masks must agree
with the list of logical operators; and states stepped by another policy (an
outside agent) must stay consistent. Codes have at most 7 qubits, for speed.
"""

import copy
import itertools
import random

import numpy as np
import pytest

import graphsim

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
BASES = ["X", "Y", "Z", "arbitrary"]


def code_of(num_vertices, edges):
    reg = graphsim.GraphRegister(num_vertices)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return graphsim.GraphCode(reg, [0])


def pentagon():
    """The five-qubit ring code on vertices 0-4, with the input (vertex 5) joined to vertex 0."""
    return graphsim.GraphCode.from_edges([*PENTAGON, (5, 0)], 5)


def random_codes(count, seed, min_vertices=4, max_vertices=7):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        nv = rng.randint(min_vertices, max_vertices)
        edges = [p for p in itertools.combinations(range(nv), 2) if rng.random() < 0.45]
        try:
            out.append(code_of(nv, edges))
        except ValueError:
            continue
    return out


def decoders(code, basis, seed=0):
    rng = random.Random(seed)
    n = code.n
    uneven = [rng.uniform(0.5, 0.95) for _ in range(n)]
    yield graphsim.LossDecoder(code, basis, method="enumerate")
    yield graphsim.LossDecoder(code, basis, transmission=uneven, method="enumerate")
    yield graphsim.LossDecoder(code, basis, method="greedy")
    yield graphsim.LossDecoder(code, basis, method="greedy", transmission=uneven)
    if basis != "arbitrary" or n <= 6:
        yield graphsim.LossDecoder(code, basis, method="optimal", transmission=uneven)


def walk(decoder):
    """Every path of the decision tree, stepping a State with the decoder's policy:
    yields (outcomes, state at the end, decode(outcomes))."""
    stack = [([], decoder.initial_state())]
    while stack:
        outcomes, state = stack.pop()
        d = decoder.decode(outcomes)
        action = state.policy_action()
        assert d.key() == state.key()
        assert decoder.next_action(d) == action
        if action is None:
            yield outcomes, state, d
            continue
        assert decoder.next_action(state) == action
        for arrived in (True, False):
            stack.append(([*outcomes, arrived], state.apply(action, arrived)))


@pytest.mark.parametrize("basis", BASES)
def test_policy_steps_match_decode(basis):
    for i, code in enumerate([pentagon(), *random_codes(6, seed=1)]):
        for decoder in decoders(code, basis, seed=i):
            for outcomes, state, d in walk(decoder):
                assert [e[1] for e in state.history] == outcomes
                assert state.measured == d.measured
                assert state.lost == d.lost
                if d.success:
                    assert state.success and state.terminal
                if basis != "arbitrary":
                    # Exact for a Pauli: the policy stops exactly when nothing is left or it has succeeded.
                    assert state.success == d.success
                    assert state.terminal
                    if d.success:
                        assert state.logical_operator() is not None
                elif d.success:
                    assert state.strategy() is not None
                    assert repr(state.strategy()) == repr(d.strategy())


def test_policy_steps_match_sample():
    code = pentagon()
    for basis in BASES:
        decoder = graphsim.LossDecoder(code, basis, method="greedy")
        for shot in range(50):
            d = decoder.sample(0.7, seed=shot)
            arrived = {a.qubit for a in d.measured}
            state = decoder.initial_state()
            while (action := state.policy_action()) is not None:
                state = state.apply(action, action.qubit in arrived)
            assert state.measured == d.measured
            assert state.lost == d.lost


def brute_possible(ops, status, code):
    """Some logical operator is the identity on lost qubits and the identity or the measured Pauli elsewhere."""
    for op in ops:
        letters = op[1:]
        ok = True
        for q, st in enumerate(status):
            if st == 1 and letters[q] != "I":
                ok = False
            elif st in (2, 3, 4) and letters[q] not in ("I", "XYZ"[st - 2]):
                ok = False
        if ok:
            return True
    return False


@pytest.mark.parametrize("basis", ["X", "Y", "Z"])
def test_pauli_masks_match_enumeration(basis):
    rng = random.Random(3)
    for code in [pentagon(), *random_codes(5, seed=2)]:
        decoder = graphsim.LossDecoder(code, basis, method="enumerate")
        ops = decoder.logical_operators()
        for _ in range(30):
            state = decoder.initial_state()
            while not state.terminal:
                status = state.status()
                assert state.possible == brute_possible(ops, status, code)
                mask = state.action_mask()
                assert mask.shape == (code.n, 4) and mask.dtype == np.bool_
                assert not mask[:, 3].any()
                for q in range(code.n):
                    for b in range(3):
                        after = status.copy()
                        if after[q] == 0:
                            after[q] = 2 + b
                            assert mask[q, b] == brute_possible(ops, after, code)
                        else:
                            assert not mask[q, b]
                acts = state.actions()
                assert len(acts) == int(mask.sum())
                state = state.apply(rng.choice(acts), rng.random() < 0.7)
            # Success: some operator lies inside the measured qubits (untouched ones count as lost).
            assert state.success == brute_possible(
                ops, [st if st else 1 for st in state.status()], code
            )


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("method", ["enumerate", "greedy", "optimal"])
def test_policy_takes_over_after_other_attempts(basis, method):
    """An outside agent makes a few attempts, then a built-in policy finishes: it must not hang or repeat a qubit."""
    rng = random.Random(4)
    for code in [pentagon(), *random_codes(4, seed=5, max_vertices=6)]:
        decoder = graphsim.LossDecoder(
            code, basis, method="enumerate", transmission=0.8
        )
        for _ in range(20):
            state = decoder.initial_state()
            for _ in range(rng.randint(0, 3)):
                acts = state.actions()
                if not acts:
                    break
                state = state.apply(rng.choice(acts), rng.random() < 0.8)
            steps = 0
            while (action := state.policy_action(method)) is not None:
                state = state.apply(action, rng.random() < 0.8)
                steps += 1
                assert steps <= code.n
            if state.success:
                assert state.terminal


def follow(decoder, state, eta):
    """The exact success probability of the decoder's policy from a state."""
    action = decoder.next_action(state)
    if action is None:
        return float(state.success)
    return eta * follow(decoder, state.apply(action, True), eta) + (1 - eta) * follow(
        decoder, state.apply(action, False), eta
    )


def test_greedy_keeps_a_target_measured_without_asking_it():
    """Greedy finishes the target that is already measured, whoever chose to measure it."""
    eta = 0.9
    cycle = code_of(5, PENTAGON)  # the pentagon code: the input is on the ring
    for code in [cycle, *random_codes(20, seed=11, max_vertices=6)]:
        decoder = graphsim.LossDecoder(code, "arbitrary", method="greedy")
        asked = decoder.initial_state()
        action = decoder.next_action(asked)
        if action is None:
            continue
        on = asked.apply(action, True)
        off = decoder.initial_state().apply(action, True)  # the policy wasn't asked
        assert on.key() == off.key()
        assert follow(decoder, off, eta) >= follow(decoder, on, eta) - 1e-12
    decoder = graphsim.LossDecoder(cycle, "arbitrary", method="greedy")
    state = decoder.initial_state().measure(1, "arbitrary")
    assert decoder.next_action(state).basis != "arbitrary"
    assert follow(decoder, state, eta) == pytest.approx(0.972)


def test_states_are_values():
    decoder = graphsim.LossDecoder(pentagon(), "Z", method="greedy")
    s0 = decoder.initial_state()
    a = s0.policy_action()
    s1 = s0.apply(a, True)
    s2 = s0.apply(a, False)
    assert s0.history == [] and s0.round == 0
    assert s1.round == s2.round == 1
    assert s1.key() != s2.key()
    s3 = copy.copy(s1)
    assert s3.key() == s1.key() and s3.history == s1.history


def test_key_ignores_order():
    decoder = graphsim.LossDecoder(pentagon(), "X", method="enumerate")
    a = decoder.initial_state().measure(0, "X").measure(2, "Z", arrived=False)
    b = decoder.initial_state().measure(2, "Y", arrived=False).measure(0, "X")
    assert a.key() == b.key()
    assert hash(a.key()) == hash(b.key())
    assert a.lost == b.lost == [2]
    assert list(a.status()) == [2, 0, 1, 0, 0]


def test_step_round():
    decoder = graphsim.LossDecoder(pentagon(), "arbitrary", method="enumerate")
    s = decoder.initial_state().step_round([(0, "arbitrary", True), (1, "Z", False)])
    assert s.round == 1
    assert [(e[0].qubit, e[0].basis, e[1], e[2]) for e in s.history] == [
        (0, "arbitrary", True, 0),
        (1, "Z", False, 0),
    ]
    s = s.step_round([(s.actions()[0], True)])
    assert s.round == 2 and s.history[-1][2] == 1 and len(s.history) == 3
    with pytest.raises(ValueError, match="already"):
        s.step_round([(3, "X", True), (3, "Z", True)])
    with pytest.raises(ValueError, match="already"):
        s.measure(0, "X")
    with pytest.raises(ValueError, match="not a code qubit"):
        s.measure(5, "X")
    with pytest.raises(ValueError, match="basis"):
        graphsim.LossDecoder(
            pentagon(), "X", method="enumerate"
        ).initial_state().measure(0, "arbitrary")


def test_policy_action_methods():
    decoder = graphsim.LossDecoder(pentagon(), "Y", method="greedy")
    s = decoder.initial_state()
    assert s.policy_action() == s.policy_action("greedy")
    with pytest.raises(ValueError, match="enumerate"):
        s.policy_action("enumerate")
    with pytest.raises(ValueError, match="transmission"):
        s.policy_action("optimal")
    with pytest.raises(ValueError, match="method"):
        s.policy_action("best")
    # An enumerate decoder with a transmission can run all three.
    decoder = graphsim.LossDecoder(
        pentagon(), "Y", transmission=0.8, method="enumerate"
    )
    s = decoder.initial_state()
    for method in ("enumerate", "greedy", "optimal"):
        assert s.policy_action(method) is not None


def test_optimal_policy_success_matches_decoder():
    """Driving States with policy 'optimal' from another decoder gives the optimal success probability."""
    code = pentagon()
    for basis in BASES:
        eta = 0.75
        ref = graphsim.LossDecoder(
            code, basis, method="optimal", transmission=eta
        ).success_probability(eta)
        decoder = graphsim.LossDecoder(code, basis, method="greedy", transmission=eta)

        def value(state, eta=eta):
            action = state.policy_action("optimal")
            if action is None:
                return 1.0 if state.success else 0.0
            return eta * value(state.apply(action, True)) + (1 - eta) * value(
                state.apply(action, False)
            )

        assert value(decoder.initial_state()) == pytest.approx(ref)


def test_state_keeps_decoder_alive():
    state = graphsim.LossDecoder(pentagon(), "X", method="enumerate").initial_state()
    import gc

    gc.collect()
    assert len(state.actions()) > 0
    state = state.apply(state.policy_action(), True)
    assert state.round == 1


def test_observation():
    decoder = graphsim.LossDecoder(pentagon(), "arbitrary", method="enumerate")
    obs = decoder.initial_state().measure(0, "arbitrary").observation()
    assert obs["status"].tolist() == [5, 0, 0, 0, 0]
    assert obs["adjacency"].shape == (5, 5) and obs["adjacency"].sum() == 10
    assert obs["input_adjacency"].tolist() == [1, 0, 0, 0, 0]
    assert obs["action_mask"].shape == (5, 4)
    assert not obs["action_mask"][0].any()
    assert obs["round"] == 1


@pytest.mark.parametrize("basis", BASES)
def test_branches_give_the_success_probability(basis):
    """Summing over branches, with the policy's actions, is the decoder's own exact value."""
    for i, code in enumerate([pentagon(), *random_codes(3, seed=8, max_vertices=6)]):
        for decoder in decoders(code, basis, seed=i):
            for transmission in (None, 0.7):

                def value(state, d=decoder, t=transmission):
                    action = d.next_action(state)
                    if action is None:
                        return float(state.success)
                    branches = d.branches(state, action, t)
                    assert sum(p for p, _ in branches) == pytest.approx(1)
                    return sum(p * value(s) for p, s in branches)

                exact = decoder.success_probability(transmission)
                assert value(decoder.initial_state()) == pytest.approx(exact)


def test_branches_leave_out_probability_zero():
    decoder = graphsim.LossDecoder(pentagon(), "Z")  # no transmission: nothing is lost
    state = decoder.initial_state()
    ((p, after),) = decoder.branches(state, decoder.next_action(state))
    assert p == 1 and after.lost == [] and len(after.measured) == 1
    ((p, after),) = decoder.branches(state, decoder.next_action(state), 0.0)
    assert p == 1 and len(after.lost) == 1 and after.measured == []
