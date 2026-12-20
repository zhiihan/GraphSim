// loss_decoder.h
//
// Loss-tolerant measurement of a logical qubit of a graph code, after Bell,
// Pettersson and Paesani, "Optimizing graph codes for measurement-based loss
// tolerance", PRX Quantum 4, 020328 (2023), Sec. II and Algorithms 1 and 2.
// The reference implementation is https://github.com/tomjbell/LTdecode.
//
// A qubit may turn out to be lost, and we only learn that when we try to
// measure it. A LossDecoder measures code qubits one at a time and decides,
// from which earlier attempts succeeded, what to try next. Its choices are a
// function of the earlier outcomes alone, so it is a decision tree that can be
// walked exactly: the probability of success is a polynomial in the
// transmission probability of a qubit.
//
// Two kinds of logical measurement share this engine; they differ in what a
// *strategy* is, when it has succeeded, and how the next qubit is chosen.
//
//  - A logical Pauli X, Y or Z of one logical qubit (Algorithm 1). A strategy
//    is a logical operator, one of the 2^(n-k) operators A * s for the
//    stabilizers s. It is still possible while it is the identity on every
//    lost qubit and, on every measured qubit, the identity or the Pauli that
//    was measured. It has succeeded when all its support is measured, and its
//    eigenvalue is the product of the outcomes. The next qubit comes from the
//    lightest operator that is left.
//
//  - A logical measurement in an arbitrary basis (Algorithm 2), for a code
//    with one logical qubit. The logical qubit is teleported onto a code
//    qubit t, the target, which is measured in the arbitrary basis. A strategy
//    is a target and a Pauli pattern on the other code qubits: the product of
//    two stabilizers of the register (the code with its input) that
//    anticommute on the input and on t and commute everywhere else
//    ("stabilizer pathfinding conditions", Ref. [22] of the paper). It has
//    succeeded when the target and the whole pattern are measured. The
//    target is chosen first; then strategies are switched as qubits are lost.
//
// Enumerating strategies takes time and memory exponential in n, so the
// decoder is limited to 7 code qubits.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_LOSS_DECODER_H
#define GRAPHSIM_LOSS_DECODER_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "graphcode.h"

namespace graphsim {

//! A single-qubit measurement to attempt on a vertex of the register.
struct LossMeasurement {
    VertexIndex qubit;
    //! "X", "Y" or "Z" for a Pauli measurement, "arbitrary" for the target of an arbitrary-basis measurement.
    std::string basis;
    bool operator==(const LossMeasurement &o) const { return qubit == o.qubit && basis == o.basis; }
};

/*! A way to teleport the logical qubit onto `target` by Pauli measurements
(arbitrary-basis decoding). `pattern` is a Pauli on each qubit to measure, never
the target; `checks` are the two stabilizers (on the code qubits, identity on
the target) whose union it is. */
struct LossStrategy {
    VertexIndex target;
    std::vector<std::pair<VertexIndex, char>> pattern;
    std::pair<std::string, std::string> checks;
    size_t weight() const { return pattern.size(); }
};

//! Where a decoding has got to, given the outcomes of the attempts so far.
struct LossDecoding {
    bool finished = false;
    bool success = false;                    //!< meaningful once finished
    std::optional<LossMeasurement> next;     //!< what to attempt next, unless finished
    std::vector<LossMeasurement> measured;   //!< the successful measurements, in order
    std::vector<VertexIndex> lost;           //!< qubits found lost, in order
    //! Pauli decoding, on success: the logical operator read out, as a signed Pauli string over the code qubits.
    std::string logical_operator;
    //! Arbitrary-basis decoding, on success: the strategy that was completed.
    std::optional<LossStrategy> strategy;

    /*! Pauli decoding, after success: the value of the logical measurement as
    a bit (0 for eigenvalue +1), from the outcome bit of each measurement in
    `measured`, in order. */
    int logical_outcome(const std::vector<int> &results) const;

    // Internal: the sign of the operator and its support as code-qubit positions.
    int operator_sign = 0;
    std::vector<size_t> operator_positions;
    std::vector<size_t> measured_positions;
};

class LossDecoder {
  public:
    //! The most code qubits a decoder is built for.
    static constexpr size_t kMaxCodeQubits = 7;

    /*! A decoder for the logical measurement `basis`: "X", "Y" or "Z" for a logical Pauli
    of logical qubit `logical`, or "arbitrary" for a measurement in an arbitrary basis,
    which needs a code with one logical qubit. Throws std::invalid_argument for another
    basis, a logical qubit out of range, more than kMaxCodeQubits code qubits, or an
    arbitrary-basis measurement of a code with more than one logical qubit. */
    LossDecoder(const GraphCode &code, const std::string &basis, size_t logical = 0);

    const std::string &basis() const { return basis_; }
    size_t logical() const { return logical_; }
    const GraphCode &code() const { return code_; }
    bool is_pauli() const { return basis_ != "arbitrary"; }

    //! Pauli bases: the logical operators that measure the Pauli, A times each stabilizer.
    std::vector<std::string> logical_operators() const;
    //! Arbitrary basis: every strategy, by target and then by weight.
    std::vector<LossStrategy> strategies() const;

    /*! Replay a decoding from the outcomes of its attempts so far: outcomes[i]
    says whether the i-th measurement the decoder asked for succeeded (true) or
    its qubit was lost (false). */
    LossDecoding decode(const std::vector<bool> &outcomes = {}) const;

    //! Decode once with each attempt succeeding with the given probability. Reproducible from the seed.
    LossDecoding sample(double transmission, uint64_t seed) const;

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
    // ----- Pauli bases -----
    struct Op {
        uint32_t x, z;
        unsigned phase;  //!< power of i; 0 or 2 for a Hermitian operator
        uint32_t support() const { return x | z; }
    };
    struct PauliState {
        uint32_t lost = 0, measured = 0, mx = 0, mz = 0;
    };
    struct Choice {
        bool none = false;      //!< no operator is left: failure
        bool complete = false;  //!< the operator is fully measured: success
        Op op{};
    };
    bool valid(const Op &op, const PauliState &s) const;
    Choice choose(const PauliState &s) const;
    std::string op_string(const Op &op) const;
    LossDecoding decode_pauli(const std::vector<bool> &outcomes) const;

    // ----- Arbitrary basis -----
    // Bit j of every mask is code qubit j.
    struct Strat {
        size_t target;
        uint32_t x, z, support;
        int weight;
        uint32_t c1x, c1z, c2x, c2z;  //!< the two checks
    };
    struct ArbState {
        uint32_t lost = 0, arb = 0, px = 0, pz = 0;
        bool operator<(const ArbState &o) const {
            return std::tie(lost, arb, px, pz) < std::tie(o.lost, o.arb, o.px, o.pz);
        }
    };
    void find_strategies();
    LossStrategy export_strategy(const Strat &s) const;
    std::vector<size_t> filter(const std::vector<size_t> &indices, uint32_t lost, uint32_t arb, uint32_t px,
                               uint32_t pz) const;
    bool any_left(const std::vector<size_t> &indices, uint32_t lost, uint32_t arb, uint32_t px, uint32_t pz) const;
    const std::vector<size_t> &remaining(const ArbState &s) const;
    size_t pick(const ArbState &s, int current) const;
    LossDecoding decode_arbitrary(const std::vector<bool> &outcomes) const;

    GraphCode code_;
    std::string basis_;
    size_t logical_;
    std::vector<Op> ops_;                  //!< Pauli bases
    std::vector<Strat> strategies_;        //!< arbitrary basis
    mutable std::map<ArbState, std::vector<size_t>> remaining_cache_;
    mutable std::map<std::pair<ArbState, int>, size_t> pick_cache_;
    mutable std::optional<std::map<std::pair<size_t, size_t>, uint64_t>> counts_;
};

} // namespace graphsim

#endif // GRAPHSIM_LOSS_DECODER_H
