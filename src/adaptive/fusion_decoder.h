// fusion_decoder.h
//
// Loss-tolerant logical fusion of two graph codes: a logical Bell measurement
// (both parities X_a X_b and Z_a Z_b of the two logical qubits) made from
// physical fusions between code qubits of the two blocks and single-qubit
// measurements, after Bell, Pettersson and Paesani, "Optimizing graph codes
// for measurement-based loss tolerance", PRX Quantum 4, 020328 (2023), Sec. V.
// Their code is logical_fusions.py in https://github.com/tomjbell/LTdecode.
//
// A physical fusion of qubit a (block A) with qubit b (block B) is a
// two-qubit measurement in a rotated Bell basis: a local Clifford on each side
// turns the usual XX/ZZ fusion into a measurement of P_a P_b and Q_a Q_b,
// where (P_a, Q_a) and (P_b, Q_b) are ordered pairs of different Paulis, so
// there are 6 x 6 = 36 bases (FusionBasis). An attempt can
//
//  - succeed: both parities are read;
//  - fail: the failure basis, chosen before the attempt (P or Q), is read on
//    each qubit separately, P_a and P_b (or Q_a and Q_b), and the other
//    parity is lost;
//  - be erased (probability p_erase) or lose a photon (either side): nothing
//    is learned and both qubits are gone;
//  - flip (probability p_flip): both parities are read, but the parity the
//    failure basis would not have given is wrong. Failure basis P gives P_a
//    and P_b, so only Q_a Q_b can flip (failure in Z leaves only XX exposed).
//
// A boosted fusion fails less often but takes ancilla photons: 2^(k+1) - 2 of
// them at level k, for p_fail = 2^-(k+1). The four rates are for an attempt
// whose photons all arrive, ancillas included. An ancilla lost erases the
// fusion. Given several levels, the policies choose one for each fusion.
//
// Deciding whether a logical parity has been measured is the same GF(2)
// question as in LossDecoder (pauli_coset.h). The parity L is known when
// L * s, for some s in the stabilizer group of the two blocks, is a product
// of the operators measured so far. On a qubit measured in P that is a
// constraint I or P; on a lost or untouched qubit, I; on a fused pair, the
// restriction of L * s to (a, b) must lie in span{P_a P_b, Q_a Q_b}, which is
// two linear equations on the coefficients of s. The fusion succeeds
// (logically) when both parities are known; every measured operator commutes
// with every other, so both are then read at once.
//
// A flip is a Pauli error, not a loss: it does not change which parities are
// known, only whether their values are right. A logical fusion always relies
// on at least one parity that can flip, so flips cannot be avoided altogether,
// but they can be caught: a stabilizer of the two codes that is a product of
// measured operators is a check, and must read +1. The readout corrects the
// two parities by the most likely flips given the checks. With flip_weight = 0
// the policies plan for losses alone, and few checks come up. With
// flip_weight = w > 0 they plan for P(correct) - w P(wrong): they spend spare
// qubits on checks, prefer parities that cannot flip, and reject a readout
// whose confidence is below w / (1 + w). A policy does not react to the
// checks' values while it runs, only at the end.
//
// Policies (method):
//
//  - "bell_fixed_pair": Bell et al.'s adaptive fusion. Qubit i of block A is
//    only fused with qubit i of block B (or the given pairs), in XX/ZZ, and a
//    failure leaves X, Y or Z on both. The decoder looks for the cheapest way
//    to finish (one more fusion plus single-qubit measurements), fuses first
//    and measures the rest, switching plans as qubits are lost or fail. A
//    plan's cost is its number of qubits still to measure, a new fusion
//    counting one.
//  - "greedy": the same search over every pair (a, b) and every allowed
//    basis, ranked by the probability that the plan completes.
//  - "transversal": Bell et al.'s non-adaptive fusion: fuse every pair, with
//    the failure basis of each pair chosen, before any attempt, to maximize
//    the success probability at the given transmission (exhaustive search).
//  - "optimal": the best adaptive policy, by dynamic programming over the
//    states of the decoding. Exponential: at most kMaxOptimalPositions code
//    qubits in the two blocks together.
//
// Qubit sets are 64-bit masks over the code qubits of both blocks (block A
// first), hence at most 64 code qubits in total.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_FUSION_DECODER_H
#define GRAPHSIM_FUSION_DECODER_H

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "adaptive/graphcode.h"

namespace graphsim {

/*! A fusion basis: the fusion measures P_a P_b and Q_a Q_b. Named "PaPb/QaQb",
so "XX/ZZ" is the usual type-II fusion and "XZ/ZX" measures X_a Z_b and Z_a X_b. */
struct FusionBasis {
    char pa = 'X', qa = 'Z', pb = 'X', qb = 'Z';

    FusionBasis() = default;
    //! Throws std::invalid_argument unless each letter is X, Y or Z and pa != qa, pb != qb.
    FusionBasis(char pa, char qa, char pb, char qb);
    //! From a name such as "XX/ZZ" or "XZ/ZX". Throws std::invalid_argument for another string.
    static FusionBasis parse(const std::string &name);
    std::string name() const;
    //! The 36 bases, in a fixed order starting with XX/ZZ.
    static std::vector<FusionBasis> all();
    /*! The Pauli on b that this basis pairs with Pauli p on a: P_a with P_b, Q_a
    with Q_b and the third with the third. Two bases with the same pairing read
    the same parities (span{P_a P_b, Q_a Q_b} is the same group up to signs). */
    char partner(char p) const;
    bool operator==(const FusionBasis &o) const { return pa == o.pa && qa == o.qa && pb == o.pb && qb == o.qb; }
};

//! What became of an attempt. A measurement either succeeds or its qubit is lost.
enum class FusionOutcome { Success, Fail, Erased, Lost };

//! What a fusion does at one boost level, when all its photons arrive.
struct FusionLevel {
    int boost = 0;        //!< 2^(boost + 1) - 2 ancilla photons
    double p_fail = 0.5;  //!< 2^-(boost + 1) for ideal boosting
    double p_flip = 0;
};

//! One step of a fusion decoding: a fusion of two code qubits, or a single-qubit measurement.
struct FusionAction {
    bool is_fusion = true;
    // Fusion: vertex a of code A with vertex b of code B.
    VertexIndex a = 0, b = 0;
    FusionBasis basis;
    char failure = 'P';  //!< 'P': a failure reads P_a and P_b; 'Q': Q_a and Q_b
    int boost = 0;       //!< the boost level, one of the decoder's
    // Measurement: vertex `qubit` of block `block` (0 for A, 1 for B) in `pauli`.
    int block = 0;
    VertexIndex qubit = 0;
    char pauli = 'Z';

    static FusionAction fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure, int boost = 0);
    static FusionAction measure(int block, VertexIndex qubit, char pauli);
    //! Fusion: the Paulis a failure reads on a and on b, e.g. "ZZ".
    std::string failure_paulis() const;
    //! Fusion: the parity that a flip can make wrong (the one a failure does not read), e.g. "XX".
    std::string flippable_parity() const;
    std::string str() const;
    bool operator==(const FusionAction &o) const;
};

//! An action and what became of it.
struct FusionEvent {
    FusionAction action;
    FusionOutcome outcome = FusionOutcome::Success;  //!< a measurement: Success, or Lost
    bool flipped = false;                            //!< a successful fusion whose flippable parity is wrong
};

struct FusionModel;  // the decoder's codes, linear algebra and policy (fusion_decoder.cpp)

/*! Where a fusion decoding has got to: which qubits are lost, measured or
fused. A value type: the step functions return a new state. */
class FusionState {
  public:
    FusionState() = default;

    //! Both logical parities X_a X_b and Z_a Z_b are known: the logical fusion has succeeded.
    bool success() const;
    bool xx_recovered() const;
    bool zz_recovered() const;
    /*! Some way to finish could still succeed, if every untouched qubit were
    fused or measured as needed. False means no policy can succeed from here. */
    bool possible() const;
    /*! success(), or not possible(): nothing is left to decide. With a flip_weight
    (and p_flip > 0), a success is terminal only once every qubit is used, as more
    fusions and measurements can add checks. */
    bool terminal() const;
    /*! The state as numbers: the lost code qubits and the X and Z parts of the
    single-qubit measurements, as masks over the code qubits of A then B, and each
    fused pair, sorted, as (position of a, position of b, pairing of the basis,
    Pauli a failure would have read on a, whether it flipped, boost level; the
    level is 0 if fusions never flip, as it then makes no difference). Equal keys mean equal
    states, whatever the order of the actions: the same parities are known, the same
    ones can flip, and the same ones are wrong. */
    struct Key {
        uint64_t lost, x, z;
        std::vector<std::array<int, 6>> pairs;
    };
    Key key() const;

    FusionState fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure, FusionOutcome outcome,
                     bool flipped = false, std::optional<int> boost = std::nullopt) const;
    FusionState measure(int block, VertexIndex qubit, char pauli, bool arrived) const;
    FusionState apply(const FusionAction &action, FusionOutcome outcome, bool flipped = false) const;

    /*! Every action allowed here: each untouched qubit in X, Y and Z, and
    each pair of untouched qubits (a in A, b in B) in each of the decoder's
    bases, failure bases and boost levels. Nothing once terminal(). */
    std::vector<FusionAction> actions() const;
    const std::vector<FusionEvent> &history() const { return history_; }
    //! Code qubits found lost (or erased), as (block, vertex).
    std::vector<std::pair<int, VertexIndex>> lost() const;
    size_t num_fusions() const { return pairs_.size(); }

    /*! The decoding's measurements as a circuit: MPP for each successful
    fusion (P_a P_b, then Q_a Q_b), MX/MY/M for each failed fusion and each
    measurement, nothing for a lost qubit. Vertex v of code A is qubit v and
    vertex v of code B is qubit offset_b + v (default: the number of vertices of
    code A's register). Noiseless: flips are not in it. Valid Stim. */
    Circuit circuit(std::optional<uint64_t> offset_b = std::nullopt) const;
    /*! After success: the logical parities (X_a X_b, Z_a Z_b) as bits (0 for
    +1), from the result bits of circuit()'s measurements, in record order, with
    the most likely flips given the checks corrected. */
    std::pair<int, int> logical_outcomes(const std::vector<int> &results) const;
    /*! After success: the operators read for X_a X_b and Z_a Z_b, each the
    logical parity times a stabilizer, as signed Pauli strings over the code
    qubits of A then of B. Flip corrections come on top of these. */
    std::pair<std::string, std::string> logical_operators() const;
    /*! After success: the checks, signed Pauli strings that must read +1. Each is a
    stabilizer of the two codes that was measured and that a flip could change;
    independent, and at most 12 (more are ignored). */
    std::vector<std::string> checks() const;
    /*! After success: the probability that the corrected parities are right, given
    the checks, at the decoder's error rates. The checks' values come from the
    flips marked in this state, or from measurement results. */
    double confidence() const;
    double confidence(const std::vector<int> &results) const;
    /*! success(), and the readout is not rejected: confidence() is at least
    w / (1 + w) for flip_weight w. */
    bool accepted() const;
    //! After success: whether the corrected parities are still wrong, given the flips marked in this state.
    bool logical_error() const;

    std::string str() const;

    // Internal.
    struct Pair {
        uint8_t a, b;  //!< positions (b counts from 0 over all code qubits, block B after A)
        FusionBasis basis;
        char failure;
        bool flipped;
        uint8_t boost;
    };
    uint64_t lost_ = 0, single_ = 0, sx_ = 0, sz_ = 0, fused_ = 0;
    std::vector<Pair> pairs_;  //!< successful fusions, in order
    std::vector<FusionEvent> history_;
    std::shared_ptr<const FusionModel> m_;
    uint64_t acted() const { return lost_ | single_ | fused_; }
};

class FusionDecoder {
  public:
    //! The most code qubits in the two blocks together (64-bit masks).
    static constexpr size_t kMaxPositions = 64;
    //! The highest boost level.
    static constexpr int kMaxBoost = 10;
    //! The most code qubits in the two blocks together for method "optimal".
    static constexpr size_t kMaxOptimalPositions = 8;

    /*! A decoder for the logical fusion of the single logical qubit of
    code_a with that of code_b. `levels` are the boost levels a fusion can be
    made at, one or more; with several, the policy chooses for each fusion. An
    attempt whose photons all arrive fails or flips at its level's p_fail and
    p_flip, and is erased with probability p_erase. `transmission` (one per code qubit, A then B; empty for 1) is
    what the decoder plans for: greedy ranks by it, transversal and optimal
    are optimized at it. `bases` restricts the fusion bases (names; empty: all
    36 for greedy and optimal, {XX/ZZ, YY/XX} for bell_fixed_pair and
    transversal, which leaves X, Y or Z on failure). `pairs` (vertex of A,
    vertex of B) are the pairs bell_fixed_pair and transversal fuse (default:
    the i-th code qubit of A with the i-th of B). `flip_weight` is how many
    correct logical fusions one wrong one costs (see the top of this file); 0
    plans for losses alone. A fusion at boost level k takes 2^(k+1) - 2
    ancilla photons and is erased if one is lost. `ancilla_transmission` is
    per ancilla photon (nothing: the geometric mean of the two fused
    photons', at whatever transmission is asked about). Throws std::invalid_argument for a bad parameter, a code with k != 1, or too many qubits. */
    FusionDecoder(const GraphCode &code_a, const GraphCode &code_b, std::vector<FusionLevel> levels, double p_erase = 0,
                  const std::vector<double> &transmission = {},
                  const std::string &method = "greedy", const std::vector<std::string> &bases = {},
                  const std::vector<std::pair<VertexIndex, VertexIndex>> &pairs = {}, double flip_weight = 0,
                  std::optional<double> ancilla_transmission = std::nullopt);

    const GraphCode &code_a() const;
    const GraphCode &code_b() const;
    //! By increasing boost.
    const std::vector<FusionLevel> &levels() const;
    double p_erase() const;
    double flip_weight() const;
    std::optional<double> ancilla_transmission() const;
    const std::string &method() const;
    const std::vector<double> &transmission() const;
    //! The allowed bases, by name.
    std::vector<std::string> bases() const;
    //! The pairs of bell_fixed_pair and transversal, as (vertex of A, vertex of B).
    std::vector<std::pair<VertexIndex, VertexIndex>> pairs() const;
    //! Transversal: the fusion of each pair, with the failure basis chosen.
    std::vector<FusionAction> transversal_fusions() const;

    FusionState initial_state() const;
    //! What the policy does next, or nothing when the decoding has ended (succeeded, or given up).
    std::optional<FusionAction> next_action(const FusionState &state) const;

    /*! What can come of `action` from `state`, with probabilities, at a
    transmission per code qubit (A then B) and the decoder's error rates: a
    fusion succeeds, flips, fails, is erased or loses a photon; a measurement
    finds its qubit or not. A branch of probability 0 is left out. */
    std::vector<std::pair<double, FusionState>> branches(const FusionState &state, const FusionAction &action,
                                                         const std::vector<double> &transmission) const;

    /*! Decode once: each attempt draws its outcome from the transmission
    (one per code qubit, A then B) and the error rates. Reproducible from the
    seed. */
    FusionState sample(const std::vector<double> &transmission, uint64_t seed) const;
    /*! Monte Carlo: per shot 0 (failed), 1 (succeeded), 2 (succeeded, but the
    corrected parities are wrong) or 3 (rejected, see FusionState::accepted). Shot i uses shot_seed(seed, first_shot + i). */
    std::vector<uint8_t> sample_shots(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                      uint64_t first_shot = 0) const;
    static uint64_t shot_seed(uint64_t seed, uint64_t shot);

    struct Probabilities {
        double success = 0;  //!< both parities known
        double correct = 0;  //!< accepted, and the corrected parities are right
        double wrong = 0;    //!< accepted, but a parity is wrong; success - correct - wrong is rejected
        double xx = 0;       //!< X_a X_b known at the end
        double zz = 0;       //!< Z_a Z_b known at the end
    };
    //! Exact probabilities by walking the policy's decision tree, at a transmission per code qubit.
    Probabilities probabilities(const std::vector<double> &transmission) const;

  private:
    std::shared_ptr<FusionModel> m_;
};

} // namespace graphsim

#endif // GRAPHSIM_FUSION_DECODER_H
