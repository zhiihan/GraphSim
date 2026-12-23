"""graphsim.set_repr_mode, and the two views that ignore it."""

import pytest

import graphsim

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
    graphsim.set_repr_mode("vop")
    assert repr(reg) == VOP_TEXT


@pytest.mark.parametrize("mode", ["vop", "stabilizer"])
def test_the_views_ignore_the_mode(reg, mode):
    graphsim.set_repr_mode(mode)
    assert repr(reg.vop_graph()) == VOP_TEXT
    assert repr(reg.stabilizer_graph()) == STABILIZER_TEXT


def test_the_views_hold_the_data_and_do_not_follow_the_register(reg):
    vop, stabilizer = reg.vop_graph(), reg.stabilizer_graph()
    reg.measure(0, "Z")
    assert vop.vops == ["ZA", "YC", "YB"]
    assert vop.adjacency == stabilizer.adjacency == [{1, 2}, {0}, {0}]
    assert stabilizer.hollow == [False, True, False]
    assert stabilizer.loop == [False, False, True]
    assert stabilizer.negative == [True, False, False]


def test_an_unknown_mode_is_refused():
    graphsim.set_repr_mode("stabilizer")
    with pytest.raises(ValueError, match="'vop' or 'stabilizer', not 'zx'"):
        graphsim.set_repr_mode("zx")
    assert graphsim.repr_mode() == "stabilizer"


def test_an_empty_register_has_both_forms():
    reg = graphsim.GraphRegister()
    assert repr(reg.vop_graph()) == "<GraphRegister>\nAdjacency List: \n"
    assert repr(reg.stabilizer_graph()) == "<GraphRegister>\nStabilizer Graph: \n"
