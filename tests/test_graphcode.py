"""Tests for graphsim.GraphCode: codes defined by a register with input vertices.

The register on n + k qubits must be (I ⊗ E)|Φ+>, with the inputs as the
reference half. The tests rebuild that state from what GraphCode reports and
compare it with the register (signs included), check the distance by brute
force, and run the encoder circuit in Stim and in GraphSim.
"""

import itertools

import pytest
import stim
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import graphsim


def embed(pauli: str, positions, num_qubits: int) -> stim.PauliString:
    """A Pauli string on the code qubits, placed at the given positions."""
    out = stim.PauliString(num_qubits)
    p = stim.PauliString(pauli)
    for j, q in enumerate(positions):
        out[q] = p[j]
    out.sign = p.sign
    return out


def choi_generators(
    code: graphsim.GraphCode, logical_x=None, logical_z=None
) -> list[stim.PauliString]:
    """The n + k generators of (H ⊗ E)|Φ+> that the code says the register has.

    The input of logical qubit i carries Z alongside its logical X and X
    alongside its logical Z, like a |+> joined to the code qubits by CZs.
    """
    N = code.n + code.k
    lx = code.logical_x() if logical_x is None else logical_x
    lz = code.logical_z() if logical_z is None else logical_z
    gens = [embed(s, code.qubits, N) for s in code.stabilizers()]
    for i, v in enumerate(code.inputs):
        for logical, letter in ((lx[i], "Z"), (lz[i], "X")):
            g = embed(logical, code.qubits, N)
            g[v] = letter
            gens.append(g)
    return gens


def register_tableau(reg: graphsim.GraphRegister) -> stim.Tableau:
    return stim.Tableau.from_stabilizers(
        [stim.PauliString(s) for s in reg.stabilizer_list()]
    )


def same_state(a: list[stim.PauliString], b: list[stim.PauliString]) -> bool:
    ta = stim.Tableau.from_stabilizers(a, allow_redundant=False)
    tb = stim.Tableau.from_stabilizers(b, allow_redundant=False)
    return ta.to_stabilizers(canonicalize=True) == tb.to_stabilizers(canonicalize=True)


def check_code(code: graphsim.GraphCode, reg: graphsim.GraphRegister) -> None:
    n, k = code.n, code.k
    stabs = [stim.PauliString(s) for s in code.stabilizers()]
    lx = [stim.PauliString(s) for s in code.logical_x()]
    lz = [stim.PauliString(s) for s in code.logical_z()]
    assert len(stabs) == n - k and len(lx) == len(lz) == k
    for s in stabs:
        assert all(s.commutes(t) for t in stabs + lx + lz)
    for i in range(k):
        for j in range(k):
            assert lx[i].commutes(lx[j]) and lz[i].commutes(lz[j])
            assert lx[i].commutes(lz[j]) == (i != j)
    # Together they describe exactly the register's state, signs included.
    reg_gens = [stim.PauliString(s) for s in reg.stabilizer_list()]
    assert same_state(choi_generators(code), reg_gens)


def brute_force_distance(code: graphsim.GraphCode) -> int:
    stabs = [stim.PauliString(s) for s in code.stabilizers()]
    logicals = [stim.PauliString(s) for s in code.logical_x() + code.logical_z()]
    best = code.n + 1
    for letters in itertools.product("IXYZ", repeat=code.n):
        p = stim.PauliString("".join(letters))
        w = p.weight
        if (
            0 < w < best
            and all(p.commutes(s) for s in stabs)
            and not all(p.commutes(lg) for lg in logicals)
        ):
            best = w
    return best


def encoder_choi_check(code: graphsim.GraphCode) -> None:
    """Encode the halves of Bell pairs with Stim and with GraphSim."""
    N, k = code.n + code.k, code.k
    refs = list(range(N, N + k))
    bell = stim.Circuit()
    for i, v in enumerate(code.inputs):
        bell.append("H", [refs[i]])
        bell.append("CX", [refs[i], v])
    full = bell + stim.Circuit(str(code.encoder_circuit()))

    expected = [embed(s, code.qubits, N + k) for s in code.stabilizers()]
    for i in range(k):
        for logical, letter in ((code.logical_x()[i], "X"), (code.logical_z()[i], "Z")):
            g = embed(logical, code.qubits, N + k)
            g[refs[i]] = letter
            expected.append(g)

    for seed in range(3):
        sim = stim.TableauSimulator(seed=seed)
        sim.do(full)
        assert all(sim.peek_observable_expectation(g) == 1 for g in expected)

        shot = graphsim.Circuit(str(full)).simulate_shot(seed)
        sim = stim.TableauSimulator()
        sim.set_num_qubits(N + k)
        sim.do_tableau(register_tableau(shot.register), list(range(N + k)))
        assert all(sim.peek_observable_expectation(g) == 1 for g in expected)


def from_stabilizer_code(stabilizers, logical_x, logical_z):
    """A register holding (H ⊗ E)|Φ+> for a code, prepared by a GraphSim circuit."""
    n, k = len(stim.PauliString(logical_x[0])), len(logical_x)
    N = n + k
    gens = [stim.PauliString(s + "I" * k) for s in stabilizers]
    for i in range(k):
        for logical, letter in ((logical_x[i], "Z"), (logical_z[i], "X")):
            g = stim.PauliString(logical + "I" * k)
            g[n + i] = letter
            gens.append(g)
    circuit = stim.Tableau.from_stabilizers(gens).to_circuit("elimination")
    reg = graphsim.Circuit(str(circuit)).simulate_shot(0).register
    return reg, list(range(n, N))


def cyclic(word):
    return [word[-i:] + word[:-i] for i in range(len(word))]


KNOWN_CODES = {
    "five_qubit": (cyclic("XZZXI")[:4], ["XXXXX"], ["ZZZZZ"], (5, 1, 3)),
    "steane": (
        ["XIXIXIX", "IXXIIXX", "IIIXXXX", "ZIZIZIZ", "IZZIIZZ", "IIIZZZZ"],
        ["XXXXXXX"],
        ["ZZZZZZZ"],
        (7, 1, 3),
    ),
    "shor": (
        [
            "ZZIIIIIII",
            "IZZIIIIII",
            "IIIZZIIII",
            "IIIIZZIII",
            "IIIIIIZZI",
            "IIIIIIIZZ",
            "XXXXXXIII",
            "IIIXXXXXX",
        ],
        ["ZZZZZZZZZ"],
        ["XXXXXXXXX"],
        (9, 1, 3),
    ),
    "four_two_two": (["XXXX", "ZZZZ"], ["XXII", "XIXI"], ["ZIZI", "ZZII"], (4, 2, 2)),
    "repetition": (["ZZI", "IZZ"], ["XXX"], ["ZII"], (3, 1, 1)),
    "signed": (["-ZZI", "IZZ"], ["-XXX"], ["-ZII"], (3, 1, 1)),
}


@pytest.mark.parametrize("name", sorted(KNOWN_CODES))
def test_known_codes(name):
    stabilizers, lx, lz, (n, k, d) = KNOWN_CODES[name]
    reg, inputs = from_stabilizer_code(stabilizers, lx, lz)
    code = graphsim.GraphCode(reg, inputs)
    assert (code.n, code.k, code.distance()) == (n, k, d)
    assert code.qubits == list(range(n)) and code.inputs == inputs
    check_code(code, reg)
    # Same code as the one given, signs included.
    given_gens = [stim.PauliString(s + "I" * k) for s in stabilizers]
    for i in range(k):
        for logical, letter in ((lx[i], "Z"), (lz[i], "X")):
            g = stim.PauliString(logical + "I" * k)
            g[n + i] = letter
            given_gens.append(g)
    assert same_state(choi_generators(code), given_gens)
    witness = code.min_weight_logical()
    assert witness is not None and stim.PauliString(witness).weight == d
    encoder_choi_check(code)


def ring_with_hub():
    """The [[5,1,3]] graph code: a 5-cycle, and an input joined to every vertex."""
    reg = graphsim.GraphRegister(6)
    for v in range(6):
        reg.H(v)
    for i in range(5):
        reg.CZ(i, (i + 1) % 5)
        reg.CZ(5, i)
    return reg


def test_five_qubit_graph_code():
    reg = ring_with_hub()
    code = graphsim.GraphCode(reg, [5])
    assert (code.n, code.k, code.distance()) == (5, 1, 3)
    assert repr(code) == "graphsim.GraphCode(n=5, k=1, inputs=[5])"
    assert code.distance(max_weight=2) is None
    assert code.min_weight_logical(max_weight=2) is None
    assert code.distance(max_weight=3) == 3
    check_code(code, reg)
    encoder_choi_check(code)


def test_graph_convention():
    # For a graph state, the logical Z of an input is Z on its neighbors, and
    # logical |0> is the graph state on the code qubits projected onto Z = +1
    # (Hwang and Heo, arXiv:1511.05647). The logical X is the code part of
    # K_b for the lightest neighbor b of the input.
    reg = ring_with_hub()
    code = graphsim.GraphCode(reg, [5])
    assert code.logical_z() == ["+ZZZZZ"]
    assert code.logical_x() == ["+XZIIZ"]  # K_0 = X_0 Z_1 Z_4 Z_5
    # Encoding |0>: the encoder leaves the code qubits with logical Z = +1.
    s = stim.TableauSimulator()
    s.do(stim.Circuit(str(code.encoder_circuit())))
    assert s.peek_observable_expectation(stim.PauliString("+ZZZZZI")) == 1


def test_logicals_follow_the_graph():
    # Two inputs: 5 joined to 0 and 2, 6 joined to 3, on the code graph
    # 0-1-2-3-4 with a chord 0-3. Z on the neighbors of each input.
    reg = graphsim.GraphRegister(7)
    for v in range(7):
        reg.H(v)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3), (5, 0), (5, 2), (6, 3)]:
        reg.CZ(a, b)
    code = graphsim.GraphCode(reg, [5, 6])
    assert code.logical_z() == ["+ZIZII", "+IIIZI"]
    check_code(code, reg)
    encoder_choi_check(code)


def test_canonical_logicals():
    reg = ring_with_hub()
    code = graphsim.GraphCode(reg, [5])
    cx, cz = code.canonical_logicals()
    assert (cx, cz) == (["+IIZXZ"], ["-IIYZY"])
    # The same logical operators, up to stabilizers.
    stabs = [stim.PauliString(s) for s in code.stabilizers()]
    for a, b in ((cx[0], code.logical_x()[0]), (cz[0], code.logical_z()[0])):
        sim = stim.TableauSimulator()
        sim.do_tableau(
            stim.Tableau.from_stabilizers([*stabs, stim.PauliString(a)]), list(range(5))
        )
        assert sim.peek_observable_expectation(stim.PauliString(b)) == 1
    # Another graph for the same state (a neighborhood inversion keeps the
    # state but changes the graph and VOPs) gives the same canonical form.
    other = reg.copy()
    other.invert_neighborhood(0)
    other.invert_neighborhood(5)
    assert other.adjacency_list() != reg.adjacency_list()
    assert graphsim.GraphCode(other, [5]).canonical_logicals() == (cx, cz)


def test_code_copies_register():
    reg = ring_with_hub()
    code = graphsim.GraphCode(reg, [5])
    reg.CZ(0, 2)
    assert code.distance() == 3
    assert code.register.adjacency_list() != reg.adjacency_list()


def test_invalid_inputs():
    reg = ring_with_hub()
    with pytest.raises(ValueError, match="at least one input"):
        graphsim.GraphCode(reg, [])
    with pytest.raises(ValueError, match="out of range"):
        graphsim.GraphCode(reg, [6])
    with pytest.raises(ValueError, match="listed twice"):
        graphsim.GraphCode(reg, [5, 5])
    with pytest.raises(ValueError, match="no code qubits"):
        graphsim.GraphCode(reg, list(range(6)))
    # An isolated input is not entangled with anything.
    lonely = graphsim.GraphRegister(3)
    for v in range(3):
        lonely.H(v)
    lonely.CZ(0, 1)
    with pytest.raises(
        ValueError, match=r"not maximally entangled.*\+X on inputs 2 alone"
    ):
        graphsim.GraphCode(lonely, [2])
    # Two inputs joined to the same single vertex: rank 2 of 4.
    star = graphsim.GraphRegister(4)
    for v in range(4):
        star.H(v)
    star.CZ(0, 2)
    star.CZ(0, 3)
    star.CZ(0, 1)
    with pytest.raises(ValueError, match="rank 3, not 4"):
        graphsim.GraphCode(star, [2, 3])


@st.composite
def graph_codes(draw, max_qubits=7):
    """A random graph with random VOPs and a random set of inputs."""
    N = draw(st.integers(2, max_qubits))
    reg = graphsim.GraphRegister(N)
    for v in range(N):
        reg.H(v)
    for a, b in itertools.combinations(range(N), 2):
        if draw(st.booleans()):
            reg.add_edge(a, b)
    for v in range(N):
        reg.VOP(v, graphsim.LocCliffOp(draw(st.integers(0, 23))))
    k = draw(st.integers(1, max(1, N // 2)))
    inputs = draw(st.permutations(range(N)))[:k]
    return reg, inputs


def input_rank(reg, inputs) -> int:
    """Rank of the stabilizer's columns on the inputs, over GF(2)."""
    rows = []
    for s in reg.stabilizer_list():
        p = stim.PauliString(s)
        bits = 0
        for j, v in enumerate(inputs):
            x, z = p[v] in (1, 2), p[v] in (2, 3)
            bits |= x << (2 * j) | z << (2 * j + 1)
        rows.append(bits)
    rank = 0
    for bit in range(2 * len(inputs)):
        piv = next((r for r in rows if r >> bit & 1), None)
        if piv is None:
            continue
        rows = [r ^ piv if r >> bit & 1 else r for r in rows if r is not piv]
        rank += 1
    return rank


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(graph_codes())
def test_random_graph_codes(case):
    reg, inputs = case
    if input_rank(reg, inputs) < 2 * len(inputs):
        with pytest.raises(ValueError, match="not maximally entangled"):
            graphsim.GraphCode(reg, inputs)
        return
    code = graphsim.GraphCode(reg, inputs)
    assert code.inputs == inputs
    check_code(code, reg)
    # Canonical logicals describe the same code, and are stable under a
    # change of graph that keeps the state.
    cx, cz = code.canonical_logicals()
    reg_gens = [stim.PauliString(s) for s in reg.stabilizer_list()]
    assert same_state(choi_generators(code, cx, cz), reg_gens)
    other = reg.copy()
    for v in range(other.num_qubits()):
        other.invert_neighborhood(v)
    assert graphsim.GraphCode(other, inputs).canonical_logicals() == (cx, cz)
    d = code.distance()
    assert d == brute_force_distance(code)
    assert stim.PauliString(code.min_weight_logical()).weight == d
    encoder_choi_check(code)


def test_grid_code_distance():
    reg = graphsim.GraphRegister(17)
    for v in range(17):
        reg.H(v)
    # A 4x4 grid with one input joined to a corner: distance stays small but
    # the search runs on 16 code qubits.
    for r in range(4):
        for c in range(4):
            v = 4 * r + c
            if c < 3:
                reg.CZ(v, v + 1)
            if r < 3:
                reg.CZ(v, v + 4)
    reg.CZ(16, 0)
    code = graphsim.GraphCode(reg, [16])
    assert code.distance() == brute_force_distance_small_weight(code, 3)


def brute_force_distance_small_weight(code, max_w):
    stabs = [stim.PauliString(s) for s in code.stabilizers()]
    logicals = [stim.PauliString(s) for s in code.logical_x() + code.logical_z()]
    for w in range(1, max_w + 1):
        for support in itertools.combinations(range(code.n), w):
            for letters in itertools.product("XYZ", repeat=w):
                p = stim.PauliString(code.n)
                for q, letter in zip(support, letters, strict=True):
                    p[q] = letter
                if all(p.commutes(s) for s in stabs) and not all(
                    p.commutes(lg) for lg in logicals
                ):
                    return w
    return None


def test_many_copies_weight_search():
    # Five copies of the [[5,1,3]] graph code: [[25,5,3]]. With 30 generators,
    # walking the group would take 2^30 steps, so this runs the search by
    # weight up to 3.
    reg = graphsim.GraphRegister(0)
    for _ in range(5):
        reg = reg + ring_with_hub()
    inputs = [6 * c + 5 for c in range(5)]
    code = graphsim.GraphCode(reg, inputs)
    assert (code.n, code.k) == (25, 5)
    assert code.distance() == 3
    assert code.distance(max_weight=2) is None
    witness = stim.PauliString(code.min_weight_logical())
    assert witness.weight == 3
    check_code(code, reg)


# --- Building a code from edges, a circuit or a graph library ---

PENTAGON_EDGES = [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)]


def pentagon_by_register() -> graphsim.GraphCode:
    reg = graphsim.GraphRegister(6)
    for v in range(6):
        reg.H(v)
    for a, b in PENTAGON_EDGES:
        reg.CZ(a, b)
    return graphsim.GraphCode(reg, inputs=[5])


def assert_same_code(a: graphsim.GraphCode, b: graphsim.GraphCode) -> None:
    assert (a.n, a.k, a.inputs, a.qubits) == (b.n, b.k, b.inputs, b.qubits)
    assert a.stabilizers() == b.stabilizers()
    assert a.canonical_logicals() == b.canonical_logicals()


def test_from_edges_matches_register():
    code = graphsim.GraphCode.from_edges(PENTAGON_EDGES, input=5)
    assert_same_code(code, pentagon_by_register())
    assert (code.n, code.k, code.distance()) == (5, 1, 3)


def test_from_edges_isolated_vertices_via_num_vertices():
    # Vertex 6 is isolated: an extra code qubit in |+>, which adds the stabilizer X on it.
    code = graphsim.GraphCode.from_edges(PENTAGON_EDGES, input=5, num_vertices=7)
    assert code.n == 6
    assert "IIIIIX" in {st[1:] for st in code.stabilizers()}
    assert code.distance() == 3


@pytest.mark.parametrize(
    "edges, input, kwargs, message",
    [
        ([(0, 1), (1, 0)], 0, {}, "listed twice"),
        ([(0, 0)], 0, {}, "self-loop"),
        ([(0, 3)], 0, {"num_vertices": 3}, "num_vertices"),
        ([(0, 1), (1, 2)], 5, {"num_vertices": 3}, "num_vertices"),
        ([(0, 1)], 2, {}, "not maximally entangled"),  # input 2 is isolated
    ],
)
def test_from_edges_errors(edges, input, kwargs, message):
    with pytest.raises(ValueError, match=message):
        graphsim.GraphCode.from_edges(edges, input, **kwargs)


def test_from_circuit_matches_register():
    text = "H 0 1 2 3 4 5\n" + "\n".join(f"CZ {a} {b}" for a, b in PENTAGON_EDGES)
    assert_same_code(
        graphsim.GraphCode.from_circuit(graphsim.Circuit(text), input=5),
        pentagon_by_register(),
    )


def test_from_circuit_uses_any_clifford_gate():
    # CZ a b written as H b; CX a b; H b, plus an S pair that cancels.
    lines = ["H 0 1 2 3 4 5", "S 3", "S_DAG 3"]
    for a, b in PENTAGON_EDGES:
        lines += [f"H {b}", f"CX {a} {b}", f"H {b}"]
    code = graphsim.GraphCode.from_circuit(graphsim.Circuit("\n".join(lines)), input=5)
    assert_same_code(code, pentagon_by_register())


def test_from_circuit_ignores_noise_and_loss():
    lines = ["H 0 1 2 3 4 5", "X_ERROR(0.3) 0", "HERALDED_ERASE(0.5) 1"]
    lines += [f"CZ {a} {b}" for a, b in PENTAGON_EDGES]
    code = graphsim.GraphCode.from_circuit(graphsim.Circuit("\n".join(lines)), input=5)
    assert_same_code(code, pentagon_by_register())


def test_from_circuit_errors():
    with pytest.raises(ValueError, match="at least 2 qubits"):
        graphsim.GraphCode.from_circuit(graphsim.Circuit("H 0"), input=0)
    with pytest.raises(ValueError, match="not maximally entangled"):
        graphsim.GraphCode.from_circuit(
            graphsim.Circuit("H 0 1"), input=0
        )  # product state
    with pytest.raises(ValueError):
        graphsim.GraphCode.from_circuit(
            graphsim.Circuit("H 0 1\nCZ 0 1"), input=2
        )  # out of range


def test_from_circuit_measured_input_is_rejected():
    circuit = graphsim.Circuit("H 0 1 2\nCZ 0 1 1 2\nM 0")
    with pytest.raises(ValueError, match="not maximally entangled"):
        graphsim.GraphCode.from_circuit(circuit, input=0)


def test_graph_code_from_networkx():
    nx = pytest.importorskip("networkx")
    graph = nx.Graph()
    graph.add_edges_from((f"v{a}", f"v{b}") for a, b in PENTAGON_EDGES if a != 5)
    graph.add_edges_from(("in", f"v{i}") for i in range(5))
    code, labels = graphsim.graph_code_from_graph(graph, input="in")
    assert len(labels) == 6
    assert labels[code.inputs[0]] == "in"
    assert sorted(labels[v] for v in code.qubits) == [f"v{i}" for i in range(5)]
    assert code.distance() == 3
    assert_same_code(
        code,
        graphsim.GraphCode.from_edges(
            [(labels.index(a), labels.index(b)) for a, b in graph.edges],
            labels.index("in"),
        ),
    )


def test_graph_code_from_networkx_integer_nodes_is_identity():
    nx = pytest.importorskip("networkx")
    graph = nx.Graph(PENTAGON_EDGES)
    code, labels = graphsim.graph_code_from_graph(graph, input=5)
    assert sorted(labels) == list(range(6))
    assert code.distance() == 3


def test_graph_code_from_rustworkx():
    rx = pytest.importorskip("rustworkx")
    graph = rx.PyGraph()
    graph.add_nodes_from(range(6))
    graph.add_edges_from_no_data(PENTAGON_EDGES)
    code, labels = graphsim.graph_code_from_graph(graph, input=5)
    assert labels == list(range(6))
    assert_same_code(code, pentagon_by_register())


def test_graph_code_from_graph_errors():
    nx = pytest.importorskip("networkx")
    with pytest.raises(ValueError, match="undirected"):
        graphsim.graph_code_from_graph(nx.DiGraph([(0, 1)]), input=0)
    with pytest.raises(ValueError, match="not a node"):
        graphsim.graph_code_from_graph(nx.Graph(PENTAGON_EDGES), input="x")
    with pytest.raises(ValueError, match="self-loop"):
        graphsim.graph_code_from_graph(nx.Graph([(0, 0), (0, 1)]), input=0)
    with pytest.raises(TypeError):
        graphsim.graph_code_from_graph([(0, 1)], input=0)
