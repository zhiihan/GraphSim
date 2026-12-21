// graphcode.h
//
// Quantum error-correcting codes defined by a graph state with input vertices.
//
// A register on n + k qubits, with k of them marked as inputs, defines an
// [[n, k]] code on the other n qubits (Schlingemann and Werner,
// quant-ph/0012111): the register's state is (H ⊗ E)|Φ+>, where E encodes the
// k input qubits into the n code qubits. Stabilizer elements that are the
// identity on the inputs are the code's stabilizers; the element that is Z_i
// (or X_i) on input i and the identity on the other inputs is, on the code
// qubits, the logical X (or Z) of logical qubit i. For a graph state, the
// logical Z of an input is then Z on its neighbors, as in Hwang and Heo
// (arXiv:1511.05647), and the code's |0...0> is the graph state on the code
// qubits projected onto Z̄ = +1. Any stabilizer state works, VOPs included,
// so every stabilizer code arises this way.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_GRAPHCODE_H
#define GRAPHSIM_GRAPHCODE_H

#include <cstdint>
#include <optional>
#include <utility>
#include <string>
#include <vector>

#include "circuit/circuit.h"
#include "core/graphsim.h"

namespace graphsim {

/*! A Pauli operator i^phase * P_0 ⊗ P_1 ⊗ ..., stored as X and Z bit rows. A
qubit with both bits set holds Y (not XZ). */
struct PauliRow {
    std::vector<uint64_t> x, z;
    unsigned phase = 0;  //!< power of i, read modulo 4

    PauliRow() = default;
    explicit PauliRow(size_t num_qubits);
    bool xbit(size_t q) const { return (x[q >> 6] >> (q & 63)) & 1; }
    bool zbit(size_t q) const { return (z[q >> 6] >> (q & 63)) & 1; }
    void set(size_t q, char pauli);
    char letter(size_t q) const;
    //! Replace this row by this * other, phase included.
    void multiply_by(const PauliRow &other);
    bool commutes_with(const PauliRow &other) const;
};

class GraphCode {
  public:
    /*! The code of a register with the given input vertices. Throws
    std::invalid_argument when there are no inputs, an input is repeated or
    out of range, or the inputs are not maximally entangled with the other
    qubits (then the encoder would not be an isometry). */
    GraphCode(const GraphRegister &reg, const std::vector<VertexIndex> &inputs);

    /*! The code of the graph state with the given edges, with one input
    vertex. The register has num_vertices qubits (default: one more than the
    largest vertex in the edges, or in input). Only one input (the progenitor
    qubit) is supported, so the code is an [[n, 1, d]] code. Throws
    std::invalid_argument for a self-loop, a repeated edge or a vertex out of
    range, and for an input that is not maximally entangled with the rest. */
    static GraphCode from_edges(const std::vector<std::pair<VertexIndex, VertexIndex>> &edges, VertexIndex input,
                                std::optional<size_t> num_vertices = std::nullopt);

    /*! The code of the state a circuit prepares from |0...0>, with one input
    qubit (the progenitor qubit, see from_edges). The circuit is run once
    without noise, so noise channels and heralded loss are ignored; any
    random measurement outcomes come from the given seed. Throws
    std::invalid_argument when the circuit has too few qubits or the input
    is out of range or not maximally entangled with the others. */
    static GraphCode from_circuit(const Circuit &circuit, VertexIndex input, uint64_t seed = 0);

    /*! The concatenation of two codes with one logical qubit each: code qubit i
    of `outer` is encoded in a copy of `inner`, so a Pauli on it becomes that
    logical Pauli of the copy. The input is vertex 0, and code qubit j of copy i
    is vertex 1 + i inner.n() + j. */
    static GraphCode concatenate(const GraphCode &outer, const GraphCode &inner);

    size_t n() const { return qubits_.size(); }
    size_t k() const { return inputs_.size(); }
    const std::vector<VertexIndex> &inputs() const { return inputs_; }
    //! The code qubits: every vertex that is not an input, in increasing order.
    const std::vector<VertexIndex> &qubits() const { return qubits_; }
    const GraphRegister &graph_register() const { return reg_; }

    //! n - k stabilizer generators on the code qubits, in canonical form.
    std::vector<std::string> stabilizers() const;
    //! Logical X and Z of each logical qubit, on the code qubits.
    std::vector<std::string> logical_x() const;
    std::vector<std::string> logical_z() const;
    /*! The logical X and Z operators reduced by the stabilizers (whose
    pivot columns they clear), so that they depend only on the code: two
    registers that define the same code, with the same logical operators up
    to stabilizers, give the same strings. */
    std::pair<std::vector<std::string>, std::vector<std::string>> canonical_logicals() const;

    /*! The code distance: the least weight of a logical operator that is not
    a stabilizer. With max_weight, returns nothing when every such operator
    has more than max_weight qubits (the search stops there). */
    std::optional<size_t> distance(std::optional<size_t> max_weight = std::nullopt) const;
    //! A logical operator of least weight, found by the same search.
    std::optional<std::string> min_weight_logical(std::optional<size_t> max_weight = std::nullopt) const;

    /*! A circuit that encodes k qubits. Logical qubit i starts on qubit
    inputs()[i] and every other qubit starts in |0>. The circuit applies H to
    the inputs, puts the code qubits in |+>, applies the CZs of the graph,
    measures the inputs in X and
    fixes the outcomes with classical feedback, so that afterwards the code
    qubits hold the encoded state, with X_i and Z_i mapped to logical_x()[i]
    and logical_z()[i]. Valid Stim. */
    Circuit encoder_circuit() const;

  private:
    GraphRegister reg_;
    std::vector<VertexIndex> inputs_, qubits_;
    std::vector<PauliRow> stabilizers_;  //!< on code qubits (column j = qubits_[j])
    std::vector<PauliRow> logical_x_, logical_z_;
    std::vector<size_t> stabilizer_pivots_;  //!< column of each stabilizer's pivot

    struct Search {
        std::optional<size_t> weight;
        PauliRow witness;
    };
    Search search(std::optional<size_t> max_weight) const;
};

} // namespace graphsim

#endif // GRAPHSIM_GRAPHCODE_H
