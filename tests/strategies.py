"""Hypothesis strategies for random GraphSim circuits.

A circuit is a list of operations, each a tuple of a GraphRegister method name
and its arguments, e.g. ("CZ", 0, 3). A measurement is ("measure", qubit, basis,
force), where force is None (a random outcome), 0 or 1.
"""

from hypothesis import strategies as st

import graphsim

SINGLE_GATES = [
    *("H", "S", "S_DAG", "X", "Y", "Z"),
    *("SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG"),
]
PAIR_GATES = ["CZ", "CX"]
# Change the graph without being a quantum operation on the state.
GRAPH_SINGLE = ["local_complement"]
GRAPH_PAIR = ["add_edge", "del_edge", "toggle_edge"]


@st.composite
def circuits(
    draw,
    min_qubits=1,
    max_qubits=12,
    min_ops=0,
    max_ops=80,
    *,
    graph_edits=False,
    forced_only=False,
):
    """Draw (n, ops): a number of qubits and a circuit on them.

    Operations are single-qubit Cliffords, CZ and CX, neighborhood inversions
    (which rewrite the graph but keep the state) and X, Y or Z measurements.
    With graph_edits, also edge edits and local complementations, which change
    the state in a way that depends on the stored graph. With forced_only,
    every measurement has a forced outcome, so the circuit is reproducible.
    """
    n = draw(st.integers(min_qubits, max_qubits))
    qubit = st.integers(0, n - 1)
    pair = st.lists(qubit, min_size=2, max_size=2, unique=True).map(tuple)
    single = [*SINGLE_GATES, "lc_rewrite"]
    double = list(PAIR_GATES)
    if graph_edits:
        single += GRAPH_SINGLE
        double += GRAPH_PAIR
    force = st.sampled_from([0, 1] if forced_only else [None, 0, 1])

    options = [
        st.tuples(st.sampled_from(single), qubit),
        st.tuples(st.just("measure"), qubit, st.sampled_from("XYZ"), force),
    ]
    if n > 1:
        options.append(st.tuples(st.sampled_from(double), pair).map(_flatten))
    ops = draw(st.lists(st.one_of(options), min_size=min_ops, max_size=max_ops))
    return n, ops


def _flatten(op):
    name, (a, b) = op
    return (name, a, b)


def apply(gr: graphsim.GraphRegister, ops) -> None:
    for name, *args in ops:
        if name == "measure":
            qubit, basis, force = args
            gr.measure(qubit, basis, force=force)
        else:
            getattr(gr, name)(*args)
