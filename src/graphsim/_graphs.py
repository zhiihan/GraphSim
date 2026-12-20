"""Build a GraphCode from a networkx or rustworkx graph."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

from graphsim._core import GraphCode


def graph_code_from_graph(
    graph: Any, input: Hashable
) -> tuple[GraphCode, list[Hashable]]:
    """The code of a graph state given as a networkx or rustworkx graph.

    ``input`` is the progenitor qubit, a node of the graph. Only one progenitor
    qubit is supported for now, so the code is an [[n, 1, d]] code on the other
    nodes.

    Neither library is imported: the graph only needs the methods of
    ``networkx.Graph`` (``nodes``, ``edges``) or ``rustworkx.PyGraph``
    (``node_indices()``, ``edge_list()``). Directed graphs are refused.

    Nodes become vertices 0..N-1 of the register, in the order the graph lists
    them. Returns ``(code, labels)``: ``labels[v]`` is the node of vertex ``v``,
    so ``code.inputs`` and ``code.qubits`` translate back to your nodes with
    ``[labels[v] for v in code.qubits]``. ``input`` is given as a node, not a
    vertex.

    Raises ValueError for a directed graph, a self-loop, a repeated edge, an
    input that is not a node, or an input that is not maximally entangled with
    the other nodes.
    """
    if type(graph).__name__ == "PyDiGraph" or (
        callable(getattr(graph, "is_directed", None)) and graph.is_directed()
    ):
        raise ValueError("A graph code needs an undirected graph.")
    if hasattr(graph, "node_indices"):  # rustworkx
        labels = list(graph.node_indices())
        edges = [(int(a), int(b)) for a, b in graph.edge_list()]
    elif hasattr(graph, "nodes") and hasattr(graph, "edges"):  # networkx
        labels = list(graph.nodes)
        edges = [(a, b) for a, b, *_ in graph.edges]
    else:
        raise TypeError(
            f"Expected a networkx or rustworkx graph, got {type(graph).__name__}."
        )

    index = {label: v for v, label in enumerate(labels)}
    if input not in index:
        raise ValueError(f"Input {input!r} is not a node of the graph.")
    vertex_edges = [(index[a], index[b]) for a, b in edges]
    code = GraphCode.from_edges(vertex_edges, index[input], num_vertices=len(labels))
    return code, labels
