"""Tests for the LossDecoder methods that do not enumerate: "greedy" and "optimal".

"greedy" answers whether decoding has succeeded (and, for a Pauli, whether it
still can) by linear algebra on the stabilizer generators, and picks the next
operator heuristically. "optimal" is the best adaptive policy at a given
transmission, by dynamic programming over the measured and lost qubits. Both are
compared with "enumerate" (the paper's policy) on codes of at most 7 qubits, which
keeps the tests fast.
"""

import itertools
import random

import pytest

import graphsim

PENTAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]


def build(num_vertices, edges, seed=None):
    reg = graphsim.GraphRegister(num_vertices, seed=seed)
    for v in range(num_vertices):
        reg.H(v)
    for a, b in edges:
        reg.CZ(a, b)
    return reg


def code_of(num_vertices, edges):
    return graphsim.GraphCode(build(num_vertices, edges), [0])


def connected(num_vertices, edges):
    adj = {v: set() for v in range(num_vertices)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen, stack = {0}, [0]
    while stack:
        for w in adj[stack.pop()] - seen:
            seen.add(w)
            stack.append(w)
    return len(seen) == num_vertices


def random_graphs(count, seed, min_vertices=4, max_vertices=8):
    """Connected random graphs, input at vertex 0, that define a code."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        nv = rng.randint(min_vertices, max_vertices)
        edges = [p for p in itertools.combinations(range(nv), 2) if rng.random() < 0.45]
        if not connected(nv, edges):
            continue
        try:
            code_of(nv, edges)
        except ValueError:
            continue
        out.append((nv, edges))
    return out


GRAPHS = random_graphs(12, seed=1)


@pytest.mark.parametrize("basis", ["X", "Y", "Z", "arbitrary"])
def test_pentagon_is_exact_for_every_method(basis):
    """2 eta^2 - eta^4 for a Pauli and 4 eta^3 - 3 eta^4 for the arbitrary basis (PRX Quantum 4, 020328)."""
    code = code_of(5, PENTAGON)

    def expected(eta):
        return 4 * eta**3 - 3 * eta**4 if basis == "arbitrary" else 2 * eta**2 - eta**4

    greedy = graphsim.LossDecoder(code, basis, method="greedy")
    assert greedy.method == "greedy" and greedy.policy == "greedy"
    for i in range(101):
        eta = i / 100
        assert greedy.success_probability(eta) == pytest.approx(
            expected(eta), abs=1e-14
        )
    for eta in (0.5, 0.7, 0.9):
        optimal = graphsim.LossDecoder(code, basis, method="optimal", transmission=eta)
        assert optimal.success_probability() == pytest.approx(expected(eta), abs=1e-14)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_star_and_complete_graphs(n):
    star = code_of(n + 1, [(0, i) for i in range(1, n + 1)])
    complete = code_of(n + 1, list(itertools.combinations(range(n + 1), 2)))
    for loss in (0.1, 0.4):
        eta = 1 - loss
        for method in ("greedy", "optimal"):
            kw = {"transmission": eta} if method == "optimal" else {}
            assert graphsim.LossDecoder(
                star, "X", method=method, **kw
            ).success_probability(eta) == pytest.approx(1 - loss**n)
            assert graphsim.LossDecoder(
                star, "Z", method=method, **kw
            ).success_probability(eta) == pytest.approx(eta**n)
            assert graphsim.LossDecoder(
                complete, "Y", method=method, **kw
            ).success_probability(eta) == pytest.approx(1 - loss**n)


@pytest.mark.parametrize("basis", ["X", "Y", "Z", "arbitrary"])
def test_optimal_is_never_beaten(basis):
    """The optimal policy succeeds at least as often as the paper's and the greedy heuristic."""
    eta = 0.75
    gaps = {"enumerate": [], "greedy": []}
    for nv, edges in GRAPHS:
        code = code_of(nv, edges)
        best = graphsim.LossDecoder(
            code, basis, method="optimal", transmission=eta
        ).success_probability()
        for method, gap in gaps.items():
            p = graphsim.LossDecoder(code, basis, method=method).success_probability(
                eta
            )
            assert p <= best + 1e-12
            gap.append(best - p)
    # Most codes are decoded optimally by both heuristics; neither is far off on average.
    for gap in gaps.values():
        assert sum(g < 1e-12 for g in gap) >= len(gap) // 2
        assert sum(gap) / len(gap) < 0.05


def test_optimal_tree_matches_its_value():
    """Walking the optimal decision tree gives back the value of the dynamic program, also per qubit."""
    code = code_of(6, [(0, 1), (0, 5), (1, 2), (2, 3), (2, 4), (3, 4), (3, 5)])
    eta = [0.9, 0.6, 0.8, 0.7, 0.95]
    for basis in ("Z", "arbitrary"):
        d = graphsim.LossDecoder(code, basis, method="optimal", transmission=eta)
        assert d.policy == "optimal"
        tree = 0.0
        for ok, gone in d.success_leaves():
            term = 1.0
            for q in ok:
                term *= eta[code.qubits.index(q)]
            for q in gone:
                term *= 1 - eta[code.qubits.index(q)]
            tree += term
        assert d.success_probability() == pytest.approx(tree, abs=1e-14)
        # At least as good as the transmission-aware enumeration.
        aware = graphsim.LossDecoder(code, basis, transmission=eta, method="enumerate")
        assert d.success_probability() >= aware.success_probability() - 1e-12


def local_complement(edges, v):
    adj = {frozenset(e) for e in edges}
    nbrs = sorted({w for e in adj if v in e for w in e if w != v})
    for a, b in itertools.combinations(nbrs, 2):
        adj ^= {frozenset((a, b))}
    return [tuple(sorted(e)) for e in adj]


def test_optimal_arbitrary_basis_is_local_clifford_invariant():
    """Paper App. D: the best arbitrary-basis tolerance does not change under local complementation.

    The heuristics' tie-breaks are not invariant, which is why an LC class needs the optimal policy.
    """
    eta = 0.8
    for nv, edges in GRAPHS[:4]:
        p = graphsim.LossDecoder(
            code_of(nv, edges), "arbitrary", method="optimal", transmission=eta
        )
        for v in range(1, nv):
            lc = local_complement(edges, v)
            if not connected(nv, lc):
                continue
            q = graphsim.LossDecoder(
                code_of(nv, lc), "arbitrary", method="optimal", transmission=eta
            )
            assert q.success_probability() == pytest.approx(
                p.success_probability(), abs=1e-12
            )


@pytest.mark.parametrize("method", ["greedy", "optimal"])
@pytest.mark.parametrize("pauli", "XYZ")
def test_logical_outcome_matches_the_register(method, pauli):
    """After a successful decoding the input is in the right eigenstate, with the value the decoder read."""
    input_basis = {"X": "Z", "Y": "Y", "Z": "X"}[pauli]
    eta = 0.7
    used = set()
    for nv, edges in [(5, PENTAGON), *GRAPHS[:4]]:
        code = code_of(nv, edges)
        kw = {"transmission": eta} if method == "optimal" else {}
        decoder = graphsim.LossDecoder(code, pauli, method=method, **kw)
        for shot in range(60):
            rng = random.Random(shot)
            reg = build(nv, edges, seed=shot)
            state, results = decoder.initial_state(), []
            while (action := decoder.next_action(state)) is not None:
                ok = rng.random() < eta
                state = state.apply(action, ok)
                if ok:
                    results.append(reg.measure(action.qubit, action.basis))
            if state.success:
                used.add(state.logical_operator())
                assert reg.measure(0, basis=input_basis) == state.logical_outcome(
                    results
                )
    assert len(used) > 3


@pytest.mark.parametrize("method", ["greedy", "optimal"])
def test_arbitrary_strategies_leave_a_bell_pair(method):
    """Measuring a completed strategy's pattern leaves the input and the target joined only to each other."""
    eta = 0.7
    checked = 0
    for nv, edges in [(5, PENTAGON), *GRAPHS[:6]]:
        code = code_of(nv, edges)
        kw = {"transmission": eta} if method == "optimal" else {}
        decoder = graphsim.LossDecoder(code, "arbitrary", method=method, **kw)
        for seed in range(20):
            d = decoder.sample(eta, seed=seed)
            if not d.success:
                continue
            s = d.strategy()
            assert s.target not in s.pattern and s.target not in d.lost
            measured = {m.qubit: m.basis for m in d.measured}
            assert measured[s.target] == "arbitrary"
            reg = build(nv, edges)
            for q, letter in s.pattern.items():
                assert measured[q] == letter
                reg.measure(q, basis=letter)
            adj = reg.adjacency_list()
            assert list(adj[0]) == [s.target] and list(adj[s.target]) == [0]
            checked += 1
    assert checked > 20


def test_greedy_decodes_a_large_code_quickly():
    """No enumeration: a 30-qubit code builds at once and decodes reproducibly."""
    rng = random.Random(3)
    nv = 31
    edges = sorted(
        {
            tuple(sorted((v, w)))
            for v in range(nv)
            for w in rng.sample(range(nv), 2)
            if w != v
        }
    )
    code = code_of(nv, edges)
    assert code.n == 30
    for basis in ("Z", "arbitrary"):
        d = graphsim.LossDecoder(code, basis, method="greedy")
        shots = [d.sample(0.85, seed=seed) for seed in range(5)]
        assert [s.success for s in shots] == [
            d.sample(0.85, seed=seed).success for seed in range(5)
        ]
        assert any(s.success for s in shots)
        assert d.sample(1.0, seed=0).success


def test_run_on_a_lossy_shot():
    """the greedy method plugs into run like the others."""
    code = code_of(5, PENTAGON)
    c = graphsim.Circuit()
    c += code.encoder_circuit()
    c.append("HERALDED_ERASE", [1], 1.0)
    decoder = graphsim.LossDecoder(code, "Z", method="greedy")
    shot = c.simulate_shot(seed=0)
    state, results = decoder.run(shot.register, shot.lost)
    assert state.success and state.lost == [1] and state.logical_outcome(results) == 0


def test_methods_errors():
    code = code_of(5, PENTAGON)
    with pytest.raises(ValueError, match="method must be"):
        graphsim.LossDecoder(code, "X", method="bogus")
    with pytest.raises(ValueError, match="pass one"):
        graphsim.LossDecoder(code, "X", method="optimal")
    nine = code_of(10, [(i, i + 1) for i in range(9)])
    with pytest.raises(ValueError, match="limited to 8 code qubits"):
        graphsim.LossDecoder(nine, "X", method="optimal", transmission=0.9)
    greedy = graphsim.LossDecoder(code, "X", method="greedy")
    with pytest.raises(RuntimeError, match="Only method 'enumerate'"):
        greedy.logical_operators()
    with pytest.raises(RuntimeError, match="Only method 'enumerate'"):
        graphsim.LossDecoder(code, "arbitrary", method="greedy").strategies()
    with pytest.raises(ValueError, match="outcomes were given"):
        greedy.decode([True, True, True])
    assert "method=" not in repr(greedy)  # the default
    assert "method='enumerate'" in repr(
        graphsim.LossDecoder(code, "X", method="enumerate")
    )
    huge = code_of(65, [(i, i + 1) for i in range(64)])
    with pytest.raises(ValueError, match="at most 63 code qubits"):
        graphsim.LossDecoder(huge, "X", method="greedy")


def test_loss_distance_is_not_the_code_distance():
    """The fewest losses that can make a decoder fail, against GraphCode.distance."""
    pentagon = code_of(5, PENTAGON)
    assert pentagon.distance() == 2
    for basis in ("X", "Y", "Z", "arbitrary"):
        for method in ("enumerate", "greedy", "optimal"):
            kw = {"transmission": 0.8} if method == "optimal" else {}
            assert (
                graphsim.LossDecoder(
                    pentagon, basis, method=method, **kw
                ).loss_distance()
                == 2
            )
    # A star graph: distance 1, but X survives all losses but one.
    star = code_of(5, [(0, i) for i in range(1, 5)])
    assert star.distance() == 1
    x = graphsim.LossDecoder(star, "X", method="enumerate")
    assert x.loss_distance() == 4
    assert x.loss_distance(max_losses=3) is None
    assert x.loss_distance(max_losses=4) == 4
    assert graphsim.LossDecoder(star, "Z", method="greedy").loss_distance() == 1
    # The [[5, 1, 3]] code: distance 3, but two losses can stop each logical measurement.
    five = graphsim.GraphRegister(6)
    for v in range(6):
        five.H(v)
    for i in range(5):
        five.CZ(i, (i + 1) % 5)
        five.CZ(5, i)
    five = graphsim.GraphCode(five, [5])
    assert five.distance() == 3
    assert [
        graphsim.LossDecoder(five, b, method="enumerate").loss_distance()
        for b in ("X", "Y", "Z", "arbitrary")
    ] == [2, 2, 2, 2]


def test_loss_distance_agrees_with_the_tree():
    """It is the fewest losses on a failing path, as a full tree walk finds it."""
    for nv, edges in GRAPHS[:6]:
        code = code_of(nv, edges)
        for basis in ("Z", "arbitrary"):
            d = graphsim.LossDecoder(code, basis, method="greedy")
            fewest = None
            stack = [[]]
            while stack:
                outcomes = stack.pop()
                r = d.decode(outcomes)
                if d.next_action(r) is not None:
                    stack += [[*outcomes, True], [*outcomes, False]]
                elif not r.success and (fewest is None or len(r.lost) < fewest):
                    fewest = len(r.lost)
            assert d.loss_distance() == fewest


def test_enumerate_warns_for_more_than_nine_code_qubits():
    ring = [(i, (i + 1) % 11) for i in range(11)]  # input 0 and 10 code qubits
    code = graphsim.GraphCode.from_edges(ring, 0)
    with pytest.warns(RuntimeWarning, match="2\\^n"):
        graphsim.LossDecoder(code, "Z", method="enumerate")
    graphsim.LossDecoder(code, "Z", method="greedy")  # no warning


def test_register_is_an_alias_for_greedy():
    code = code_of(5, PENTAGON)
    assert graphsim.LossDecoder(code, "Z", method="register").method == "greedy"
