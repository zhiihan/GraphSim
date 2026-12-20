// pauli_decoder.h
//
// Loss-tolerant measurement of a logical Pauli operator of a graph code,
// after Bell, Pettersson and Paesani, "Optimizing graph codes for
// measurement-based loss tolerance", PRX Quantum 4, 020328 (2023), Sec. II A
// and Algorithm 1.
//
// To measure a logical operator A (X, Y or Z of one logical qubit) we measure
// code qubits one by one in Pauli bases. A qubit may turn out to be lost, and
// we only learn that when we try to measure it. The measurements made so far
// (a Pauli on each measured qubit, "lost" on the others that were tried) leave
// a set of logical operators L[A]_M that can still be read out: those that are
// the identity on every lost qubit and, on every measured qubit, the identity
// or the Pauli that was measured. Decoding succeeds as soon as one of them has
// all its support on measured qubits (its eigenvalue is the product of those
// outcomes) and fails when none is left. In between, the next qubit to
// measure comes from the lightest operator that is left. The next measurement
// is a function of the earlier outcomes alone, so the decoder is a decision
// tree that can be walked exactly: the logical success probability is a
// polynomial in the qubit transmission probability.
//
// L[A] has 2^(n-k) operators (A times each stabilizer), so this suits the
// small codes of the paper. It is limited to 7 code qubits.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_PAULI_DECODER_H
#define GRAPHSIM_PAULI_DECODER_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "graphcode.h"

namespace graphsim {

//! A single-qubit Pauli measurement to attempt on a vertex of the register.
struct PauliMeasurement {
    VertexIndex qubit;
    char basis;  //!< 'X', 'Y' or 'Z'
    bool operator==(const PauliMeasurement &o) const { return qubit == o.qubit && basis == o.basis; }
};

//! Where a decoding has got to, given the outcomes of the attempts so far.
struct PauliDecoding {
    bool finished = false;
    bool success = false;                   //!< meaningful once finished
    std::optional<PauliMeasurement> next;   //!< what to attempt next, unless finished
    std::vector<PauliMeasurement> measured; //!< the successful measurements, in order
    std::vector<VertexIndex> lost;          //!< qubits found lost, in order
    //! On success, the logical operator read out, as a Pauli string over the
    //! code qubits (in the order of GraphCode::qubits()) with its sign.
    std::string logical_operator;

    /*! The value of the logical measurement as a bit (0 for eigenvalue +1),
    from the outcome bit of each measurement in `measured`, in order. Only after
    success. */
    int logical_outcome(const std::vector<int> &results) const;

    // Internal: sign bit and support of the operator, as code-qubit positions.
    int operator_sign = 0;
    std::vector<size_t> operator_positions;
    std::vector<size_t> measured_positions;
};

class PauliDecoder {
  public:
    //! The most code qubits a decoder is built for.
    static constexpr size_t kMaxCodeQubits = 7;

    /*! A decoder for logical qubit `logical` of the code, measuring the
    logical Pauli `pauli` ('X', 'Y' or 'Z'). Throws std::invalid_argument for
    another letter, an index out of range, or a code with more than
    kMaxCodeQubits code qubits. */
    PauliDecoder(const GraphCode &code, char pauli, size_t logical = 0);

    char pauli() const { return pauli_; }
    size_t logical() const { return logical_; }
    const GraphCode &code() const { return code_; }
    //! The logical operators that measure the Pauli: A times each stabilizer.
    std::vector<std::string> logical_operators() const;

    /*! Replay a decoding from the outcomes of its attempts so far:
    outcomes[i] says whether the i-th measurement the decoder asked for
    succeeded (true) or its qubit was lost (false). */
    PauliDecoding decode(const std::vector<bool> &outcomes = {}) const;

    //! Decode once with each attempt succeeding with the given probability. Reproducible from the seed.
    PauliDecoding sample(double transmission, uint64_t seed) const;

    /*! Walk the whole decision tree: the number of successful leaves with each
    number of successful measurements and of losses, {(successes, losses): leaves}. */
    const std::map<std::pair<size_t, size_t>, uint64_t> &outcome_counts() const;

    //! Exact probability of a successful logical measurement when each qubit is transmitted with probability eta.
    double success_probability(double transmission) const;

    /*! The break-even loss: the physical loss rate below which the logical
    loss rate is lower than the physical one, or nothing if the code never
    does better than a bare qubit. */
    std::optional<double> break_even_loss() const;

  private:
    struct Op {
        uint32_t x, z;
        unsigned phase;  //!< power of i; 0 or 2 for a Hermitian operator
        uint32_t support() const { return x | z; }
    };
    struct State {
        uint32_t lost = 0, measured = 0, mx = 0, mz = 0;
    };
    GraphCode code_;
    char pauli_;
    size_t logical_;
    std::vector<Op> ops_;
    mutable std::optional<std::map<std::pair<size_t, size_t>, uint64_t>> counts_;

    bool valid(const Op &op, const State &s) const;
    //! The operator to work on next or, when one is fully measured, to read out.
    struct Choice {
        bool none = false;      //!< no operator is left: failure
        bool complete = false;  //!< the operator is fully measured: success
        Op op{};
    };
    Choice choose(const State &s) const;
    std::string op_string(const Op &op) const;
    void walk(State s, size_t successes, size_t losses, std::map<std::pair<size_t, size_t>, uint64_t> &out) const;
};

} // namespace graphsim

#endif // GRAPHSIM_PAULI_DECODER_H
