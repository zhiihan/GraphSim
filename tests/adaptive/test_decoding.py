"""Tests for graphsim.LossDecoder: loss-tolerant decoding of one-qubit graph codes."""

import itertools

import pytest
import stim

import graphsim


def make_code(num_vertices: int, edges, input_vertex: int = 0) -> graphsim.GraphCode:
    reg = graphsim.GraphRegister(num_vertices)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return graphsim.GraphCode(reg, [input_vertex])


# 5-ring with the input joined to every vertex: the [[5, 1, 3]] code.
FIVE_RING = make_code(
    6, [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)], input_vertex=5
)

# Graphs (input = vertex 0) and the successful leaves {(successes, losses): leaves}
# that the reference implementation, https://github.com/tomjbell/LTdecode
# (FastDecoder), finds for them.
REFERENCE = [
    (
        7,
        [
            (0, 4),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 5),
            (2, 6),
            (3, 5),
            (3, 6),
            (4, 6),
            (5, 6),
        ],
        {(3, 0): 1, (4, 1): 1, (4, 2): 1, (5, 1): 1},
    ),
    (
        5,
        [(0, 1), (0, 3), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        {(3, 0): 1, (3, 1): 3},
    ),
    (
        6,
        [(0, 1), (0, 5), (1, 2), (2, 3), (2, 4), (3, 4), (3, 5)],
        {(3, 0): 1, (4, 1): 3},
    ),
    (
        6,
        [(0, 2), (0, 4), (0, 5), (1, 4), (1, 5), (3, 4)],
        {(2, 0): 1, (3, 1): 1, (3, 2): 1},
    ),
    (
        5,
        [(0, 1), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3)],
        {(3, 0): 1, (3, 1): 3},
    ),
]


@pytest.mark.parametrize(("n", "edges", "expected"), REFERENCE)
def test_matches_reference_implementation(n, edges, expected):
    assert (
        graphsim.LossDecoder(
            make_code(n, edges), "arbitrary", method="enumerate"
        ).outcome_counts()
        == expected
    )


def test_five_qubit_code():
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    assert decoder.outcome_counts() == {(4, 0): 1, (4, 1): 4}
    eta = 0.8
    assert decoder.success_probability(eta) == pytest.approx(
        eta**4 + 4 * eta**4 * (1 - eta)
    )
    assert decoder.success_probability(0) == 0
    assert decoder.success_probability(1) == 1


def test_strategies_are_stabilizer_products():
    """Each strategy is the union of two stabilizers of the register.

    Placing a check on the code qubits, there must be letters for the input and the target
    that make it commute with every generator (so it is a stabilizer element), and the two
    checks must differ on both of those qubits (so they anticommute there).
    """
    code = FIVE_RING
    gens = [stim.PauliString(s) for s in code.register.stabilizer_list()]
    strategies = graphsim.LossDecoder(
        code, "arbitrary", method="enumerate"
    ).strategies()
    assert strategies
    inp = code.inputs[0]
    for strat in strategies:
        assert strat.target in code.qubits and strat.target not in strat.pattern
        assert strat.pauli_string(code.qubits).count("I") == code.n - strat.weight
        ends = []
        for check in strat.checks:
            assert check[code.qubits.index(strat.target)] == "I"
            options = []
            for at_input in "XYZ":
                for at_target in "XYZ":
                    p = stim.PauliString(code.n + code.k)
                    for q, letter in zip(code.qubits, check, strict=True):
                        p[q] = letter
                    p[inp], p[strat.target] = at_input, at_target
                    if all(p.commutes(g) for g in gens):
                        options.append((at_input, at_target))
            assert len(options) == 1
            ends.append(options[0])
        assert ends[0][0] != ends[1][0] and ends[0][1] != ends[1][1]
        for j, q in enumerate(code.qubits):
            letters = {strat.checks[0][j], strat.checks[1][j]} - {"I"}
            assert len(letters) <= 1
            assert strat.pattern.get(q, "I") == (letters.pop() if letters else "I")


def test_decode_follows_outcomes():
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    d = decoder.decode([])
    assert decoder.next_action(d).basis == "arbitrary" and not d.success
    outcomes: list[bool] = []
    while decoder.next_action(d) is not None:
        outcomes.append(True)
        d = decoder.decode(outcomes)
    strategy = d.strategy()
    assert d.success and d.lost == [] and strategy is not None
    assert len(d.measured) == 4 and d.measured[0].basis == "arbitrary"
    assert d.measured[0].qubit == strategy.target
    assert {m.qubit: m.basis for m in d.measured[1:]} == strategy.pattern


def test_loss_of_the_target_changes_it():
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    first = decoder.next_action(decoder.decode([]))
    d = decoder.decode([False])
    assert d.lost == [first.qubit]
    assert decoder.next_action(d).qubit != first.qubit


def test_too_many_outcomes():
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    full = [True] * 4
    assert decoder.next_action(decoder.decode(full)) is None
    with pytest.raises(ValueError, match="outcomes were given"):
        decoder.decode([*full, True])


def test_tree_probabilities_sum_to_one():
    decoder = graphsim.LossDecoder(
        make_code(*REFERENCE[0][:2]), "arbitrary", method="enumerate"
    )
    eta = 0.7
    total = 0.0
    stack: list[tuple[bool, ...]] = [()]
    while stack:
        o = stack.pop()
        d = decoder.decode(o)
        if decoder.next_action(d) is None:
            total += eta ** sum(o) * (1 - eta) ** (len(o) - sum(o))
        else:
            stack += [(*o, True), (*o, False)]
    assert total == pytest.approx(1)


def test_success_probability_is_monotone():
    decoder = graphsim.LossDecoder(
        make_code(*REFERENCE[0][:2]), "arbitrary", method="enumerate"
    )
    probs = [decoder.success_probability(i / 20) for i in range(21)]
    assert probs[0] == 0 and probs[-1] == 1
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(probs))


def test_sample_is_reproducible_and_agrees_with_the_exact_value():
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    a, b = decoder.sample(0.9, seed=1), decoder.sample(0.9, seed=1)
    assert (a.measured, a.lost, a.success) == (b.measured, b.lost, b.success)
    shots = 2000
    wins = sum(decoder.sample(0.9, seed=seed).success for seed in range(shots))
    assert wins / shots == pytest.approx(decoder.success_probability(0.9), abs=0.04)
    assert decoder.sample(1.0, seed=3).success
    assert not decoder.sample(0.0, seed=3).success


def test_local_cliffords_do_not_change_the_strategies():
    """A Hadamard on a code qubit swaps its X and Z letters in every strategy."""
    reg = FIVE_RING.register
    reg.H(0)
    other = graphsim.LossDecoder(
        graphsim.GraphCode(reg, [5]), "arbitrary", method="enumerate"
    )
    base = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    swap = str.maketrans("XZ", "ZX")

    def key(s: graphsim.LossDecoder.Strategy, swapped: bool):
        return (
            s.target,
            tuple(
                sorted(
                    (q, p.translate(swap) if swapped and q == 0 else p)
                    for q, p in s.pattern.items()
                )
            ),
        )

    assert sorted(key(s, True) for s in base.strategies()) == sorted(
        key(s, False) for s in other.strategies()
    )


def test_errors():
    reg = graphsim.GraphRegister(4)
    for v in range(4):
        reg.H(v)
    reg.CZ(0, 2)
    reg.CZ(1, 3)
    reg.CZ(0, 1)
    with pytest.raises(ValueError, match="one logical qubit"):
        graphsim.LossDecoder(
            graphsim.GraphCode(reg, [0, 1]), "arbitrary", method="enumerate"
        )
    decoder = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    with pytest.raises(ValueError, match="transmission"):
        decoder.success_probability(1.5)
    with pytest.raises(ValueError, match="transmission"):
        decoder.sample(-0.1, seed=1)


def test_bell_pair_needs_no_pauli_measurements():
    """The input of a two-qubit graph is teleported onto its neighbor by measuring only that neighbor."""
    decoder = graphsim.LossDecoder(
        make_code(2, [(0, 1)]), "arbitrary", method="enumerate"
    )
    (strat,) = decoder.strategies()
    assert strat.pattern == {} and strat.target == 1
    assert decoder.outcome_counts() == {(1, 0): 1}
    assert decoder.success_probability(0.3) == pytest.approx(0.3)


def test_pentagon_arbitrary_basis_is_23_percent():
    """Fig. 4 of the paper: 4 eta^3 - 3 eta^4 for an arbitrary basis, break-even at about 23% loss."""
    code = make_code(5, [(i, (i + 1) % 5) for i in range(5)])
    assert code.n == 4 and code.k == 1
    decoder = graphsim.LossDecoder(code, "arbitrary", method="enumerate")
    assert decoder.outcome_counts() == {(3, 0): 1, (3, 1): 3}
    for i in range(101):
        eta = i / 100
        assert decoder.success_probability(eta) == pytest.approx(
            4 * eta**3 - 3 * eta**4, abs=1e-14
        )
    assert decoder.break_even_loss() == pytest.approx(0.2324, abs=1e-4)
    # A Pauli measurement of the same code breaks even later: 38%.
    assert graphsim.LossDecoder(code, "X", method="enumerate").break_even_loss() > 0.38
    assert decoder.break_even_loss() < 0.24


def test_arbitrary_basis_needs_one_logical_qubit():
    reg = graphsim.GraphRegister(8)
    for v in range(8):
        reg.H(v)
    for a, b in [
        (0, 2),
        (0, 3),
        (1, 3),
        (1, 4),
        (2, 5),
        (3, 6),
        (4, 7),
        (5, 6),
        (6, 7),
        (2, 4),
    ]:
        reg.CZ(a, b)
    code = graphsim.GraphCode(reg, [0, 1])
    with pytest.raises(ValueError, match="one logical qubit"):
        graphsim.LossDecoder(code, "arbitrary", method="enumerate")
    assert graphsim.LossDecoder(code, "Y", 1, method="enumerate").outcome_counts()


def test_wrong_mode_methods():
    pauli = graphsim.LossDecoder(FIVE_RING, "Z", method="enumerate")
    arbitrary = graphsim.LossDecoder(FIVE_RING, "arbitrary", method="enumerate")
    with pytest.raises(RuntimeError, match="strategies"):
        pauli.strategies()
    with pytest.raises(RuntimeError, match="logical operators"):
        arbitrary.logical_operators()
    assert arbitrary.next_action(arbitrary.initial_state()).basis == "arbitrary"
    assert pauli.next_action(pauli.initial_state()).basis in "XYZ"


@pytest.mark.parametrize(
    "code",
    [FIVE_RING] + [make_code(n, edges) for n, edges, _ in REFERENCE],
    ids=["five-ring"] + [f"reference-{i}" for i in range(len(REFERENCE))],
)
def test_arbitrary_strategies_leave_a_bell_pair_on_the_register(code):
    """Replay every arbitrary-basis strategy on a real GraphRegister.

    Everything except the target is measured in X, Y or Z (Clifford), so the register can do
    it. Qubits outside the pattern are lost. Afterwards the input and the target must be
    joined to each other and to nothing else: a Bell pair up to local Cliffords, which
    teleports the logical state onto the target for any measurement angle.
    """
    strategies = graphsim.LossDecoder(
        code, "arbitrary", method="enumerate"
    ).strategies()
    assert strategies
    inp = code.inputs[0]
    for strat in strategies:
        reg = code.register.copy()
        for q, basis in strat.pattern.items():
            reg.measure(q, basis=basis)
        adj = reg.adjacency_list()
        assert set(adj[inp]) == {strat.target}
        assert set(adj[strat.target]) == {inp}
