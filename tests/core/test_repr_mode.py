"""graphsim.set_repr_mode, and the views that ignore it."""

import itertools

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import stim
from hypothesis import given, settings
from matplotlib.colors import to_hex
from strategies import apply, circuits

import graphsim
from graphsim._palette import ZX_COLORS

matplotlib.use("Agg")

VOP_TEXT = """<GraphRegister>
Adjacency List: 
Vertex 0: VOp ZA, neighbors 1 2 
Vertex 1: VOp YC, neighbors 0 
Vertex 2: VOp YB, neighbors 0 
"""

STABILIZER_TEXT = """<GraphRegister>
Stabilizer Graph: 
Vertex 0: solid, minus, neighbors 1 2 
Vertex 1: hollow, neighbors 0 
Vertex 2: solid, loop, neighbors 0 
"""


ZX_TEXT = """<GraphRegister>
ZX Diagram: 
Vertex 0: green Z, phase pi, neighbors 1 2 
Vertex 1: red X, phase 0, neighbors 0 
Vertex 2: green Z, phase pi/2, neighbors 0 
"""


@pytest.fixture(autouse=True)
def _restore_mode():
    yield
    graphsim.set_repr_mode("vop")


@pytest.fixture
def reg():
    reg = graphsim.GraphRegister(3)
    for q in range(3):
        reg.H(q)
    reg.CZ(0, 1)
    reg.CZ(0, 2)
    reg.Z(0)
    reg.H(1)
    reg.S(2)
    return reg


def test_vop_mode_is_the_default(reg):
    assert graphsim.repr_mode() == "vop"
    assert repr(reg) == str(reg) == VOP_TEXT


def test_the_mode_reaches_existing_registers_and_can_be_put_back(reg):
    graphsim.set_repr_mode("stabilizer")
    assert graphsim.repr_mode() == "stabilizer"
    assert repr(reg) == str(reg) == STABILIZER_TEXT
    graphsim.set_repr_mode("zx")
    assert graphsim.repr_mode() == "zx"
    assert repr(reg) == str(reg) == ZX_TEXT
    graphsim.set_repr_mode("vop")
    assert repr(reg) == VOP_TEXT


@pytest.mark.parametrize("mode", ["vop", "stabilizer", "zx"])
def test_the_views_ignore_the_mode(reg, mode):
    graphsim.set_repr_mode(mode)
    assert repr(reg.vop_graph()) == VOP_TEXT
    assert repr(reg.stabilizer_graph()) == STABILIZER_TEXT
    assert repr(reg.zx_graph()) == ZX_TEXT


def test_the_views_hold_the_data_and_do_not_follow_the_register(reg):
    vop, stabilizer, zx = reg.vop_graph(), reg.stabilizer_graph(), reg.zx_graph()
    reg.measure(0, "Z")
    assert vop.vops == ["ZA", "YC", "YB"]
    assert vop.adjacency == stabilizer.adjacency == [{1, 2}, {0}, {0}]
    assert stabilizer.hollow == [False, True, False]
    assert stabilizer.loop == [False, False, True]
    assert stabilizer.negative == [True, False, False]
    assert zx.adjacency == stabilizer.adjacency
    assert zx.spiders == ["Z", "X", "Z"]
    assert zx.phases == [2, 0, 1]


def test_an_unknown_mode_is_refused():
    graphsim.set_repr_mode("stabilizer")
    with pytest.raises(ValueError, match="'stabilizer' or 'zx', not 'tableau'"):
        graphsim.set_repr_mode("tableau")
    assert graphsim.repr_mode() == "stabilizer"


def test_an_empty_register_has_every_form():
    reg = graphsim.GraphRegister()
    assert repr(reg.vop_graph()) == "<GraphRegister>\nAdjacency List: \n"
    assert repr(reg.stabilizer_graph()) == "<GraphRegister>\nStabilizer Graph: \n"
    assert repr(reg.zx_graph()) == "<GraphRegister>\nZX Diagram: \n"


def zx_state(spiders, phases, edges):
    """The state of a ZX diagram; edges maps (u, v) to whether it is a Hadamard edge.

    A Z spider copies its bit to every leg; an X spider is one with H on each leg.
    """
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    leg = [h if s == "X" else np.eye(2) for s in spiders]
    wire = {
        (u, v): leg[u] @ (h if hadamard else np.eye(2)) @ leg[v]
        for (u, v), hadamard in edges.items()
    }
    n = len(spiders)
    state = np.zeros((2,) * n, dtype=complex)
    for bits in itertools.product((0, 1), repeat=n):
        amplitude = np.prod([1j ** (p * b) for p, b in zip(phases, bits, strict=True)])
        for (u, v), m in wire.items():
            amplitude = amplitude * m[bits[u], bits[v]]
        state[bits] = amplitude
    for v in range(n):
        state = np.moveaxis(np.tensordot(leg[v], state, axes=(1, v)), 0, v)
    state = state.ravel()
    return state / np.linalg.norm(state)


def assert_state(state, reg):
    for g in reg.stabilizer_list():
        u = stim.PauliString(g).to_unitary_matrix(endian="big")
        assert np.allclose(u @ state, state, atol=1e-5), g


def drawn_zx(reg):
    """Read spiders, phases and edges back from the colors and labels drawn."""
    n = len(reg)
    ax = graphsim.draw(reg, mode="zx", layout="circle")
    nodes = [p for p in ax.patches if hasattr(p, "radius")]
    kinds = {to_hex(ZX_COLORS["z"]): "Z", to_hex(ZX_COLORS["x"]): "X"}
    spiders = [kinds[to_hex(p.get_facecolor())] for p in nodes]
    quarters = {"": 0, "π/2": 1, "π": 2, "3π/2": 3}
    phases = [quarters[t.get_text().partition("\n")[2]] for t in ax.texts]
    assert len(spiders) == len(phases) == n
    at = {tuple(p.center): v for v, p in enumerate(nodes)}
    edges = {}
    for p in ax.patches:
        if not hasattr(p, "radius"):
            a, b = p._posA_posB
            color = to_hex(p.get_edgecolor())
            edges[at[tuple(a)], at[tuple(b)]] = color == to_hex(ZX_COLORS["edge"])
    plt.close(ax.figure)
    return spiders, phases, edges


@settings(max_examples=100, deadline=None)
@given(circuits(max_qubits=6))
def test_the_zx_text_and_drawing_are_the_state(case):
    n, ops = case
    reg = graphsim.GraphRegister(n)
    apply(reg, ops)
    zx = reg.zx_graph()
    edges = {
        (u, v): zx.spiders[u] == zx.spiders[v]
        for u, nbrs in enumerate(zx.adjacency)
        for v in nbrs
        if u < v
    }
    assert_state(zx_state(zx.spiders, zx.phases, edges), reg)
    assert drawn_zx(reg) == (zx.spiders, zx.phases, edges)
