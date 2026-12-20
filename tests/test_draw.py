import matplotlib
import matplotlib.pyplot as plt
import pytest

import graphsim

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _cluster(n):
    reg = graphsim.GraphRegister(n)
    for q in range(n):
        reg.H(q)
    for q in range(n - 1):
        reg.CZ(q, q + 1)
    return reg


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def test_vop_mode_writes_the_vop_names():
    ax = graphsim.draw(_cluster(4), labels="vop")
    assert _texts(ax) == ["IA"] * 4
    # one patch per edge and per node
    assert len(ax.patches) == 3 + 4


def test_labels_default_to_index_and_vop():
    assert _texts(graphsim.draw(_cluster(2))) == ["0\nIA", "1\nIA"]


def test_labels():
    assert _texts(graphsim.draw(_cluster(3), labels="index")) == ["0", "1", "2"]
    assert _texts(graphsim.draw(_cluster(2), labels="both")) == ["0\nIA", "1\nIA"]
    assert _texts(graphsim.draw(_cluster(2), labels="none")) == []


def test_vop_mode_colors_by_vop():
    reg = _cluster(2)
    reg.S(1)
    ax = graphsim.draw(reg)
    fills = [p.get_facecolor() for p in ax.patches if hasattr(p, "radius")]
    assert fills[0] != fills[1]


def test_stabilizer_mode_draws_signs_and_loops():
    reg = graphsim.GraphRegister(2)
    reg.H(0)
    reg.H(1)
    reg.CZ(0, 1)
    reg.Z(0)
    reg.S(1)  # a sign on 0 and a loop on 1
    ax = graphsim.draw(reg, mode="stabilizer", labels="none")
    assert _texts(ax) == ["\u2212"]
    circles = [p for p in ax.patches if hasattr(p, "radius")]
    assert len(circles) == 3  # two nodes and one loop


def test_zx_mode_writes_phases():
    reg = graphsim.GraphRegister(2)
    reg.H(0)
    reg.H(1)
    reg.CZ(0, 1)
    reg.Z(0)
    reg.S(1)
    assert _texts(graphsim.draw(reg, mode="zx")) == ["0\nπ", "1\nπ/2"]


def test_every_vop_can_be_drawn_as_a_stabilizer_graph():
    # D and F VOPs are rewritten by local complementation.
    for name in ("ID", "XD", "YD", "ZD", "IF", "XF", "YF", "ZF"):
        reg = _cluster(3)
        reg.VOP(1, graphsim.LocCliffOp(name))
        graphsim.draw(reg, mode="stabilizer")


def test_code_inputs_are_marked():
    reg = _cluster(5)
    code = graphsim.GraphCode(reg, inputs=[0])
    ax = graphsim.draw(code)
    rings = [p.get_edgecolor() for p in ax.patches if hasattr(p, "radius")]
    assert rings[0] != rings[1]
    assert rings[1] == rings[2]


@pytest.mark.parametrize("name", ["force", "circle", "grid", "tree", "rings"])
def test_layouts_are_deterministic(name):
    reg = _cluster(6)
    reg.CZ(0, 5)
    a = graphsim.draw(reg, layout=name)
    b = graphsim.draw(reg, layout=name)
    centers = lambda ax: [p.center for p in ax.patches if hasattr(p, "radius")]  # noqa: E731
    assert centers(a) == centers(b)
    assert len(set(centers(a))) == 6


def test_bad_arguments():
    with pytest.raises(ValueError, match="mode"):
        graphsim.draw(_cluster(3), mode="pretty")
    with pytest.raises(ValueError, match="layout"):
        graphsim.draw(_cluster(3), layout="spiral")
    with pytest.raises(ValueError, match="positions"):
        graphsim.draw(_cluster(3), positions=[(0, 0)])
    with pytest.raises(ValueError, match="theme"):
        graphsim.draw(_cluster(3), theme="neon")
    with pytest.raises(ValueError, match="labels"):
        graphsim.draw(_cluster(3), labels="all")
