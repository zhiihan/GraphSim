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
// Building a decoder enumerates the stabilizer group, so its time and memory
// grow as 2^n: a few milliseconds at 7 code qubits, but every extra qubit
// doubles it (and the arbitrary basis grows faster still). Qubit sets are
// 64-bit masks over the input and the code qubits, hence at most 63 code
// qubits; in practice the cost stops you long before that.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_LOSS_DECODER_H
#define GRAPHSIM_LOSS_DECODER_H

#include <cstdint>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "graphcode.h"

namespace graphsim {

//! A single-qubit measurement to attempt on a vertex of the register.
struct LossAttempt {
    VertexIndex qubit;
    //! "X", "Y" or "Z" for a Pauli measurement, "arbitrary" for the target of an arbitrary-basis measurement.
    std::string basis;
    bool operator==(const LossAttempt &o) const { return qubit == o.qubit && basis == o.basis; }
    //! The circuit instruction (MX, MY or M) for a Pauli attempt; nothing for an arbitrary-basis target.
    std::optional<Instruction> instruction() const;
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
    std::optional<LossAttempt> next;     //!< what to attempt next, unless finished
    std::vector<LossAttempt> measured;   //!< the successful measurements, in order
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

/*! A decoding run on a register (LossDecoder::run): the decoding, the
outcome of every attempt and the result of every successful measurement. Pass
it back to run to carry on from where it stopped. */
struct LossRun {
    LossDecoding decoding;
    std::vector<bool> outcomes;  //!< one per attempt: whether its qubit was there
    /*! One per entry of decoding.measured: the measurement result as a bit (0
    for +1), or -1 for the target of an arbitrary-basis measurement, which run
    leaves unmeasured. */
    std::vector<int> results;
    Circuit circuit;  //!< the measurements run performed, in order (lost qubits are not measured)
    //! Pauli bases, on success: the value of the logical measurement as a bit (0 for +1).
    std::optional<int> logical_outcome;
};

class LossDecoder {
  public:
    /*! The most code qubits a decoder can hold (64-bit masks over the input and
    the code qubits). Not a practical size: the cost is exponential in n. */
    static constexpr size_t kMaxCodeQubits = 63;

    /*! A decoder for the logical measurement `basis`: "X", "Y" or "Z" for a logical Pauli
    of logical qubit `logical`, or "arbitrary" for a measurement in an arbitrary basis,
    which needs a code with one logical qubit. Throws std::invalid_argument for another
    basis, a logical qubit out of range, more than kMaxCodeQubits code qubits, or an
    arbitrary-basis measurement of a code with more than one logical qubit.

    With `transmission`, one probability per code qubit (in the order of
    code.qubits()), the decoder may rank its choices by it: among the logical
    operators (or strategies) left, prefer the one whose remaining qubits are
    most likely all there (the product of their transmissions), and, for a
    Pauli, optionally try the least reliable qubit of an operator first. These
    are greedy and not always better, so the decoder walks the tree of each
    policy at this transmission and keeps the one that succeeds most often,
    the paper's when they tie (as they do for a uniform transmission). Without
    a transmission the choices are the paper's. */
    LossDecoder(const GraphCode &code, const std::string &basis, size_t logical = 0,
                const std::vector<double> &transmission = {});

    const std::string &basis() const { return basis_; }
    size_t logical() const { return logical_; }
    const GraphCode &code() const { return code_; }
    bool is_pauli() const { return basis_ != "arbitrary"; }
    //! The per-qubit transmission the decoder was built for, or empty.
    const std::vector<double> &transmission() const { return transmission_; }
    //! The policy in use: "paper", "ranked" or "ranked, least reliable first".
    std::string policy() const;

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
    //! The same with one transmission per code qubit.
    LossDecoding sample(const std::vector<double> &transmission, uint64_t seed) const;

    /*! Measure the code qubits of `reg` (a register whose vertices include the
    code's) as the decoder asks, until decoding finishes or `max_attempts`
    more attempts have been made. lost[v] says whether vertex v was lost (as
    ShotResult::lost reports it); a lost qubit is not measured. Pass the run
    returned earlier as `resume` to carry on from it, on the same register.
    An arbitrary-basis target is not measured: it succeeds when it is not
    lost, and is left for the caller to measure in the arbitrary basis. */
    LossRun run(GraphRegister &reg, const std::vector<uint8_t> &lost, const LossRun *resume = nullptr,
                size_t max_attempts = SIZE_MAX) const;

    /*! Walk the whole decision tree: the number of successful leaves with each
    number of successful measurements and of losses, {(successes, losses): leaves}. */
    const std::map<std::pair<size_t, size_t>, uint64_t> &outcome_counts() const;

    /*! The successful leaves of the decision tree, as (succeeded, lost): the
    code qubits measured and the ones found lost, as vertices in increasing order. */
    std::vector<std::pair<std::vector<VertexIndex>, std::vector<VertexIndex>>> success_leaves() const;

    /*! The probability of success as a multilinear polynomial in the
    transmissions eta_v of the code qubits: {monomial: coefficient}, where a
    monomial is the vertices v (increasing) whose eta_v it multiplies. Every
    attempt is on a different qubit, so a leaf contributes
    prod(eta, succeeded) * prod(1 - eta, lost). */
    std::map<std::vector<VertexIndex>, int64_t> success_polynomial() const;

    //! Exact probability of a successful logical measurement when each qubit is transmitted with probability eta.
    double success_probability(double transmission) const;
    //! The same with one transmission per code qubit (in the order of code.qubits()).
    double success_probability(const std::vector<double> &transmission) const;

    /*! The break-even loss: the physical loss rate below which the logical
    loss rate is lower than the physical one, or nothing if the code never
    does better than a bare qubit. */
    std::optional<double> break_even_loss() const;

  private:
    // ----- Pauli bases -----
    struct Op {
        uint64_t x, z;
        unsigned phase;  //!< power of i; 0 or 2 for a Hermitian operator
        uint64_t support() const { return x | z; }
    };
    struct PauliState {
        uint64_t lost = 0, measured = 0, mx = 0, mz = 0;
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
        uint64_t x, z, support;
        int weight;
        uint64_t c1x, c1z, c2x, c2z;  //!< the two checks
    };
    struct ArbState {
        uint64_t lost = 0, arb = 0, px = 0, pz = 0;
        bool operator<(const ArbState &o) const {
            return std::tie(lost, arb, px, pz) < std::tie(o.lost, o.arb, o.px, o.pz);
        }
    };
    void find_strategies();
    LossStrategy export_strategy(const Strat &s) const;
    std::vector<size_t> filter(const std::vector<size_t> &indices, uint64_t lost, uint64_t arb, uint64_t px,
                               uint64_t pz) const;
    bool any_left(const std::vector<size_t> &indices, uint64_t lost, uint64_t arb, uint64_t px, uint64_t pz) const;
    const std::vector<size_t> &remaining(const ArbState &s) const;
    size_t pick(const ArbState &s, int current) const;
    LossDecoding decode_arbitrary(const std::vector<bool> &outcomes) const;

    // ----- Shared -----
    enum class Policy { Paper, Rank, RankLeastReliableFirst };
    void choose_policy();
    size_t position(VertexIndex v) const;  //!< index of a code qubit in code.qubits()
    void walk_tree() const;
    // The product of the transmissions over a mask of code-qubit positions.
    double completion(uint64_t mask) const;

    GraphCode code_;
    std::string basis_;
    size_t logical_;
    std::vector<double> transmission_;  //!< empty: choices that ignore the transmission
    Policy policy_ = Policy::Paper;
    std::vector<Op> ops_;                  //!< Pauli bases
    std::vector<Strat> strategies_;        //!< arbitrary basis
    mutable std::map<ArbState, std::vector<size_t>> remaining_cache_;
    mutable std::map<std::pair<ArbState, int>, size_t> pick_cache_;
    mutable std::optional<std::map<std::pair<size_t, size_t>, uint64_t>> counts_;
    mutable std::vector<std::pair<uint64_t, uint64_t>> leaves_;  //!< successful leaves: (succeeded, lost) masks
};

} // namespace graphsim

#endif // GRAPHSIM_LOSS_DECODER_H
