"""Every build must give the same graph, not just an equivalent state.

GraphSim used to pick "the first neighbor" from a hash set during X
measurements and CZ gates. Hash-set order differs between C++ standard
libraries, so the Linux, macOS, Windows and WebAssembly builds could store
different (equivalent) graphs, and graph edits such as toggle_edge or
local_complementation then gave different states. It now picks the
lowest-numbered neighbor.
"""

import json
from pathlib import Path

import pytest
from gen_determinism_fixture import run

import graphsim

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "determinism.json").read_text()
)


@pytest.mark.parametrize("case", CASES, ids=range(len(CASES)))
def test_same_graph_as_fixture(case):
    gr = run(case["n"], case["ops"])
    assert [sorted(a) for a in gr.adjacency_list()] == case["adjacency"]
    assert gr.vop_list() == case["vops"]


def test_x_measurement_uses_lowest_neighbor():
    # Star with center 0 and leaves 1..5, inserted in an order unlikely to
    # match any hash-set order.
    gr = graphsim.GraphRegister(6)
    for q in range(6):
        gr.H(q)
    for leaf in (5, 3, 1, 4, 2):
        gr.CZ(0, leaf)
    gr.measure(0, 0, "X")
    # Measuring the center in X with neighbor 1 chosen leaves 1 connected
    # to the other leaves.
    adj = [sorted(a) for a in gr.adjacency_list()]
    assert adj == [[], [2, 3, 4, 5], [1], [1], [1], [1]]
