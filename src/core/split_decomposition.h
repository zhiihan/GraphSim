// split_decomposition.h

/*!\file
The split decomposition of a register's graph: the unique tree of cliques, stars
and prime graphs (Cunningham).

A split of a connected graph is a cut (A, B), with at least two vertices on each
side, whose edges join every vertex of some A' in A to every vertex of some B' in
B. Cutting there replaces each side's view of the other by one extra vertex, a
marker. The decomposition cuts along the strong splits, the ones that no other
split crosses.

GPL-2.0-or-later, like the rest of GraphSim.
*/

#ifndef SPLIT_DECOMPOSITION_H
#define SPLIT_DECOMPOSITION_H

#include <cstddef>
#include <set>
#include <utility>
#include <vector>

#include "core/graphsim.h"

enum class SplitKind { single, clique, star, prime };

//! One node of the tree: a small graph on qubits and markers.
struct SplitNode {
    SplitKind kind = SplitKind::single;
    /*! Ascending. For an n-qubit register, an entry below n is a qubit and one
    from n up is a marker. */
    std::vector<VertexIndex> vertices;
    //! The center of a star, otherwise empty.
    std::optional<VertexIndex> center;
    /*! Only for a prime node, whose edges have no pattern: (a, b) with a < b,
    ascending. */
    std::vector<std::pair<VertexIndex, VertexIndex>> prime_edges;

    //! The edges of any kind of node, as (a, b) with a < b, ascending.
    std::vector<std::pair<VertexIndex, VertexIndex>> edges() const;
    //! The node's graph state. Vertex i stands for vertices[i].
    GraphRegister graph_register() const;
};

struct SplitDecomposition {
    size_t num_qubits = 0;
    /*! In a fixed order that depends only on the graph: components by their
    smallest qubit, and each tree in preorder from the node of that qubit. */
    std::vector<SplitNode> nodes;
    //! The edges of the tree: pair k is (num_qubits + 2k, num_qubits + 2k + 1).
    std::vector<std::pair<VertexIndex, VertexIndex>> marker_pairs;

    /*! For each marker pair, the smaller side of its split (the one with the
    smallest qubit when they are equal), within the connected component. */
    std::vector<std::set<VertexIndex>> splits() const;
    bool is_distance_hereditary() const;
    //! Whether the graph is prime: connected, with 5 or more qubits and no split.
    bool is_prime() const { return nodes.size() == 1 && nodes[0].kind == SplitKind::prime; }
    //! The original graph, with identity VOPs.
    GraphRegister recompose() const;
};

enum class SplitMethod {
    /*! Insert the vertices one by one, in LBFS order, into the decomposition
    (Gioan, Paul, Tedder and Corneil, arXiv:1104.3283). Almost linear in
    vertices plus edges. */
    incremental,
    /*! Look for a split across one edge at a time, on bitset rows:
    O(n^3 / 64). */
    edge_tests,
};

//! Decompose the register's graph. VOPs are ignored. Both methods agree.
SplitDecomposition split_decomposition(const GraphRegister &gr, SplitMethod method = SplitMethod::incremental);

#endif // SPLIT_DECOMPOSITION_H
