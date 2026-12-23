import numpy as np
import pytest

import graphsim


def test_stabilizers_ghz():
    """Test a 3-qubit GHZ state (Star graph)"""
    gr = graphsim.GraphRegister(3)

    gr.H(0)
    gr.H(1)
    gr.H(2)

    gr.CZ(0, 1)
    gr.CZ(0, 2)

    assert gr.stabilizer_list() == ["+XZZ", "+ZXI", "+ZIX"]


def test_linear_cluster_4():
    """Test a 4-qubit linear chain: 0-1-2-3"""
    gr = graphsim.GraphRegister(4)
    for i in range(4):
        gr.H(i)

    gr.CZ(0, 1)
    gr.CZ(1, 2)
    gr.CZ(2, 3)

    # For a linear cluster, the stabilizer for qubit i is Z_{i-1} X_i Z_{i+1}
    expected = [
        "+XZII",  # Q0: X on 0, Z on neighbor 1
        "+ZXZI",  # Q1: X on 1, Z on neighbors 0, 2
        "+IZXZ",  # Q2: X on 2, Z on neighbors 1, 3
        "+IIZX",  # Q3: X on 3, Z on neighbor 2
    ]
    assert gr.stabilizer_list() == expected


def test_local_clifford_rotations():
    """Test how local gates (S, X) change the stabilizer representation"""
    gr = graphsim.GraphRegister(1)
    assert gr.stabilizer_list() == ["+Z"]

    gr.H(0)  # Starts in |+>, stabilizer is +X
    assert gr.stabilizer_list() == ["+X"]

    gr.S(0)  # S transforms X -> Y
    assert gr.stabilizer_list() == ["+Y"]

    gr.S(0)  # S again transforms Y -> -X
    assert gr.stabilizer_list() == ["-X"]


@pytest.mark.parametrize(
    "gate, images",
    [
        # The images of X, Y and Z.
        ("Y", ["-X", "+Y", "-Z"]),
        ("S_DAG", ["-Y", "+X", "+Z"]),
        ("SQRT_X", ["+X", "+Z", "-Y"]),
        ("SQRT_X_DAG", ["+X", "-Z", "+Y"]),
        ("SQRT_Y", ["-Z", "+Y", "+X"]),
        ("SQRT_Y_DAG", ["+Z", "+Y", "-X"]),
    ],
)
def test_gate_images(gate, images):
    for prepare, image in zip(["H", "HS", ""], images, strict=True):
        gr = graphsim.GraphRegister(1)
        for g in prepare:
            getattr(gr, g)(0)
        getattr(gr, gate)(0)
        assert gr.stabilizer_list() == [image]


def test_disconnected_qubits():
    """Test qubits that have no edges between them"""
    gr = graphsim.GraphRegister(2)
    gr.H(0)
    gr.H(1)

    # No CZ gates, so stabilizers should just be X on each qubit
    assert gr.stabilizer_list() == ["+XI", "+IX"]


def test_adjacency_list():
    gr = graphsim.GraphRegister(4)

    gr.H(0)
    gr.H(1)
    gr.H(2)
    gr.H(3)

    gr.CZ(0, 1)
    gr.CZ(0, 2)

    assert gr.adjacency_list() == [{1, 2}, {0}, {0}, set()]


def test_adjacency_matrix_large():
    """Rows kept as sorted lists and rows kept as bitsets, in one matrix."""
    n = 600
    gr = graphsim.GraphRegister(n)
    edges = [(0, q) for q in range(1, n, 3)] + [(5, 7), (598, 599)]
    expected = np.zeros((n, n), dtype=np.uint8)
    for a, b in edges:
        gr.add_edge(a, b)
        expected[a, b] = expected[b, a] = 1
    matrix = gr.adjacency_matrix()
    assert matrix.dtype == np.uint8
    assert np.array_equal(matrix, expected)


def test_adjacency_matrix():
    gr = graphsim.GraphRegister(4)

    gr.H(0)
    gr.H(1)
    gr.H(2)
    gr.H(3)

    gr.CZ(0, 1)
    gr.CZ(0, 2)

    assert np.allclose(
        gr.adjacency_matrix(),
        np.array(
            [
                [0, 1, 1, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        ),
    )


@pytest.mark.parametrize("id1", ["I", "X", "Y", "Z"])
@pytest.mark.parametrize("id2", ["A", "B", "C", "D", "E", "F"])
def test_apply_local_op(id1: str, id2: str):
    local_op_id = id1 + id2

    g = graphsim.GraphRegister(1)
    g.H(0)

    g.VOP(0, graphsim.LocCliffOp(local_op_id))
    assert g.vop_list()[0] == local_op_id


def test_remove_edge():
    g = graphsim.GraphRegister(2)
    g.H(0)
    g.H(1)
    g.CZ(0, 1)
    g.del_edge(0, 1)

    assert g.adjacency_list() == [set(), set()]


def test_add_edge():
    g = graphsim.GraphRegister(2)
    g.add_edge(0, 1)

    assert g.adjacency_list() == [{1}, {0}]


def test_toggle_edge():
    g = graphsim.GraphRegister(2)
    g.toggle_edge(0, 1)

    assert g.adjacency_list() == [{1}, {0}]

    g.toggle_edge(0, 1)

    assert g.adjacency_list() == [set(), set()]


def test_force_measurement():
    g = graphsim.GraphRegister(1)
    g.H(0)
    assert g.measure(0, force=0, basis="Z") == 0

    g = graphsim.GraphRegister(1)
    g.H(0)
    assert g.measure(0, force=1, basis="Z") == 1


@pytest.mark.parametrize(
    "opname",
    [
        ("measure", (2,)),
        ("lc_rewrite", (2,)),
        ("local_complement", (2,)),
    ],
)
def test_out_of_bounds(opname: tuple[str, tuple[int]]):
    g = graphsim.GraphRegister(2)
    with pytest.raises(IndexError) as e:
        getattr(g, opname[0])(*opname[1])
    assert e.type is IndexError


def test_auto_expand_edges():
    g = graphsim.GraphRegister(2)
    g.add_edge(2, 4)
    assert len(g) == 5
    assert g.adjacency_list() == [set(), set(), {4}, set(), {2}]

    g = graphsim.GraphRegister(2)
    g.del_edge(2, 4)
    assert len(g) == 5
    assert g.adjacency_list() == [set(), set(), set(), set(), set()]

    g = graphsim.GraphRegister(2)
    g.toggle_edge(2, 4)
    assert len(g) == 5
    assert g.adjacency_list() == [set(), set(), {4}, set(), {2}]


def test_default_constructor():
    g = graphsim.GraphRegister()
    assert len(g) == 0
    assert g.num_qubits() == 0


def test_auto_expand_gates():
    g = graphsim.GraphRegister()
    g.H(3)
    assert len(g) == 4
    assert (
        g.vop_list()[3] == "IA"
    )  # H * H = I (Since QubitVertex initializes with H, H on 3 changes its VOP to H*H = I, i.e., "IA")

    g = graphsim.GraphRegister(2)
    g.CZ(2, 5)
    assert len(g) == 6

    g = graphsim.GraphRegister(2)
    g.CX(5, 1)
    assert len(g) == 6

    g = graphsim.GraphRegister(2)
    g.H(4)
    g.VOP(4, graphsim.LocCliffOp("XA"))
    assert g.vop_list()[4] == "XA"
    assert len(g) == 5


def test_merge():
    a = graphsim.GraphRegister(5)
    a.H(0)
    a.H(1)
    a.H(2)
    a.CZ(0, 1)
    a.CZ(0, 2)
    a.add_edge(0, 1)
    a.add_edge(0, 2)

    b = graphsim.GraphRegister(3)
    b.add_edge(0, 1)
    b.S(0)
    b.S(0)
    b.S(2)

    c = a + b  # a.merge(b)

    assert np.allclose(b.adjacency_matrix(), c.adjacency_matrix()[-len(b) :, -len(b) :])
    assert b.stabilizer_list() == [
        sign[0] + p[-len(b) :]
        for p, sign in zip(
            c.stabilizer_list()[-len(b) :], b.stabilizer_list(), strict=True
        )
    ]

    assert np.allclose(a.adjacency_matrix(), c.adjacency_matrix()[: len(a), : len(a)])
    assert a.stabilizer_list() == [
        p[: len(a) + 1] for p in c.stabilizer_list()[: len(a)]
    ]  # These are different because there is a sign, e.g. '+IXX'


def test_zero_size_register():
    gr = graphsim.GraphRegister(0)
    assert len(gr) == 0
    assert gr.num_qubits() == 0
    assert gr.stabilizer_list() == []
    assert gr.adjacency_list() == []
    assert gr.vop_list() == []
    assert gr.adjacency_matrix().shape == (0, 0)

    # Check that merge works
    gr2 = graphsim.GraphRegister(2)
    merged = gr + gr2
    assert len(merged) == 2

    merged2 = gr2 + gr
    assert len(merged2) == 2


def test_negative_size_register():
    with pytest.raises(TypeError):
        graphsim.GraphRegister(-1)

    with pytest.raises(TypeError):
        graphsim.GraphRegister(2.5)


def test_local_complement_only_edges():
    # Setup a state 1 - 0 - 2
    g = graphsim.GraphRegister(3)
    g.H(0)
    g.H(1)
    g.H(2)
    g.CZ(0, 1)
    g.CZ(0, 2)

    # Save the original VOPs
    original_vops = g.vop_list()

    # Perform local complementation on 0
    g.local_complement(0)

    # Check edges: 1 and 2 should now be connected
    assert g.adjacency_list() == [{1, 2}, {0, 2}, {0, 1}]

    # Check VOPs: should be unchanged
    assert g.vop_list() == original_vops

    # Compare with lc_rewrite (which adjusts VOPs)
    g2 = graphsim.GraphRegister(3)
    g2.H(0)
    g2.H(1)
    g2.H(2)
    g2.CZ(0, 1)
    g2.CZ(0, 2)
    g2.lc_rewrite(0)

    # Adjacencies should be the same
    assert g2.adjacency_list() == g.adjacency_list()
    # VOPs should be different (adjusted)
    assert g2.vop_list() != original_vops


def test_identity_gate():
    g = graphsim.GraphRegister(2)
    g.I(4)
    assert len(g) == 5


def _random_measurements(gr, n, rounds=40):
    """Make |+> states, entangle them, and measure in random-looking bases."""
    out = []
    for r in range(rounds):
        for q in range(n):
            gr.H(q)
        for q in range(n - 1):
            gr.CZ(q, q + 1)
        out.append(gr.measure(r % n, "XYZ"[r % 3]))
    return out


def test_seeded_registers_repeat():
    a = _random_measurements(graphsim.GraphRegister(5, seed=123), 5)
    b = _random_measurements(graphsim.GraphRegister(5, seed=123), 5)
    c = _random_measurements(graphsim.GraphRegister(5, seed=124), 5)
    assert a == b
    assert a != c


def test_copy_keeps_random_stream():
    gr = graphsim.GraphRegister(4, seed=9)
    _random_measurements(gr, 4, rounds=3)
    clone = gr + graphsim.GraphRegister(0)
    assert _random_measurements(gr, 4) == _random_measurements(clone, 4)


def test_unseeded_registers_differ():
    runs = {tuple(_random_measurements(graphsim.GraphRegister(5), 5)) for _ in range(5)}
    assert len(runs) > 1


@pytest.mark.parametrize("method", ["CZ", "CX", "add_edge", "toggle_edge"])
def test_same_qubit_pairs_raise(method):
    gr = graphsim.GraphRegister(2)
    with pytest.raises(ValueError):
        getattr(gr, method)(1, 1)


def test_del_edge_on_same_qubit_does_nothing():
    gr = graphsim.GraphRegister(2)
    gr.del_edge(1, 1)
    assert gr.adjacency_list() == [set(), set()]


def test_conjugate_leaves_the_operator_unchanged():
    x = graphsim.LocCliffOp(1)
    image, sign = x.conjugate(graphsim.LocCliffOp(10))  # H X H = Z
    assert image.get_name() == "ZA" and sign == "+"
    assert x.get_name() == "XA"
    assert graphsim._core.lco_X.get_name() == "XA"


def test_mult_phase_of_paulis():
    x, y, z = (graphsim.LocCliffOp(i) for i in (1, 2, 3))
    assert graphsim.LocCliffOp.mult_phase(x, y) == " i"  # XY = iZ
    assert graphsim.LocCliffOp.mult_phase(y, x) == "-i"
    assert graphsim.LocCliffOp.mult_phase(z, z) == "+"


@pytest.mark.parametrize(
    "call",
    [
        lambda: graphsim.LocCliffOp(24),
        lambda: graphsim.LocCliffOp(4, 0),
        lambda: graphsim.LocCliffOp(0, 6),
        lambda: setattr(graphsim.LocCliffOp(0), "op", 24),
        lambda: graphsim.LocCliffOp(10).conjugate(graphsim.LocCliffOp(1)),
        lambda: graphsim.LocCliffOp.mult_phase(
            graphsim.LocCliffOp(10), graphsim.LocCliffOp(1)
        ),
        lambda: graphsim.GraphRegister(2).measure(0, force=2),
        lambda: graphsim.GraphRegister(2).measure(0, force=-1),
    ],
    ids=[
        "op-24",
        "sign-4",
        "perm-6",
        "set-op-24",
        "conjugate-non-pauli",
        "mult-phase-non-pauli",
        "measure-force-2",
        "measure-force-minus-1",
    ],
)
def test_invalid_arguments_raise(call):
    with pytest.raises(ValueError):
        call()


def test_star_import_and_version():
    namespace = {}
    exec("from graphsim import *", namespace)
    assert namespace["__version__"] == graphsim.__version__


def test_measure_takes_the_basis_first():
    g = graphsim.GraphRegister(1)
    g.H(0)
    assert g.measure(0, "X") == 0
    assert g.measure(0) in (0, 1)
    with pytest.raises(TypeError):
        g.measure(0, "X", 0)  # force is keyword-only
    with pytest.raises(TypeError):
        graphsim.GraphRegister(5, 42)  # only seed= seeds it
