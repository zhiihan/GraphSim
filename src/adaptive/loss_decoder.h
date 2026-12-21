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
// Three methods choose the measurements:
//
//  - "enumerate" lists every logical operator or strategy and
//    ranks them as the paper does. Building it takes time and memory 2^n: a
//    few milliseconds at 7 code qubits, doubling with every qubit (the
//    arbitrary basis grows faster still).
//
//  - "greedy" (the default) lists nothing. Whether decoding has succeeded, and for a
//    Pauli whether it still can, are linear systems over GF(2) in the
//    stabilizer generators (of the code, or for the arbitrary basis of the
//    register with its input), solved by elimination in O(n^2) word
//    operations. Which operator to try next is a heuristic: the elimination,
//    run with the unmeasured qubits in a few seeded orders, finds operators
//    whose unmeasured support cannot be shrunk; the one the fewest single
//    losses would ruin, then with the fewest qubits left, is kept until a
//    loss hits it. A shot costs polynomial time, so codes of tens of
//    qubits decode quickly; walking the whole decision tree is still 2^n.
//
//  - "optimal" is the best possible adaptive policy at the given
//    transmission, by dynamic programming over the state of the decoding:
//    the qubits measured so far (M, with their bases) and those found lost
//    (L). The success probability depends only on (M, L), so P(M, L) is the
//    best, over the next qubit q and basis b, of
//    eta_q P(M + q:b, L) + (1 - eta_q) P(M, L + q). There are up to 5^n states
//    (6^n for the arbitrary basis), so it is limited to kMaxOptimalQubits. It
//    is the reference the other two are measured against.
//
// Qubit sets are 64-bit masks over the input and the code qubits, hence at
// most 63 code qubits.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_LOSS_DECODER_H
#define GRAPHSIM_LOSS_DECODER_H

#include <array>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "adaptive/gf2.h"
#include "adaptive/graphcode.h"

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

struct LossRun;

class LossDecoder {
  public:
    /*! The most code qubits a decoder can hold (64-bit masks over the input and
    the code qubits). Not a practical size: the cost is exponential in n. */
    static constexpr size_t kMaxCodeQubits = 63;
    //! The most code qubits for method "optimal" (its cost grows as 5^n, or 6^n for the arbitrary basis).
    static constexpr size_t kMaxOptimalQubits = 8;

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
    a transmission the choices are the paper's.

    `method` is "greedy" (the default: no enumeration; the
    transmission, if given, ranks its choices and the least reliable qubit of
    an operator is tried first), "enumerate" (the paper's policy, above) or
    "optimal" (the best adaptive policy at `transmission`, which it needs; at
    most kMaxOptimalQubits code qubits). */
    LossDecoder(const GraphCode &code, const std::string &basis, size_t logical = 0,
                const std::vector<double> &transmission = {}, const std::string &method = "greedy");

    const std::string &basis() const { return basis_; }
    size_t logical() const { return logical_; }
    const GraphCode &code() const { return code_; }
    bool is_pauli() const { return basis_ != "arbitrary"; }
    //! The per-qubit transmission the decoder was built for, or empty.
    const std::vector<double> &transmission() const { return transmission_; }
    //! "enumerate", "greedy" or "optimal".
    std::string method() const;
    //! The policy in use: "paper", "ranked" or "ranked, least reliable first" (enumerate), else the method.
    std::string policy() const;

    //! Pauli bases: the logical operators that measure the Pauli, A times each stabilizer.
    std::vector<std::string> logical_operators() const;
    //! Arbitrary basis: every strategy, by target and then by weight.
    std::vector<LossStrategy> strategies() const;

    /*! A decoding one attempt at a time, with the caller choosing the attempts
    (LossDecoder::State, below). */
    class State;
    //! The state before any attempt: nothing measured, nothing lost, round 0.
    State initial_state() const;
    //! What this decoder's own policy attempts next from `state`, or nothing once it has finished.
    std::optional<LossAttempt> next_action(const State &state) const;

    /*! Replay a decoding from the outcomes of its attempts so far: outcomes[i]
    says whether the i-th measurement the decoder asked for succeeded (true) or
    its qubit was lost (false). */
    LossDecoding decode(const std::vector<bool> &outcomes = {}) const;

    //! Decode once with each attempt succeeding with the given probability. Reproducible from the seed.
    LossDecoding sample(double transmission, uint64_t seed) const;
    //! The same with one transmission per code qubit.
    LossDecoding sample(const std::vector<double> &transmission, uint64_t seed) const;

    /*! Monte Carlo: decode `shots` independent shots and say which succeeded.
    Shot i is sample(transmission, shot_seed(seed, first_shot + i)), so a
    batch split in two (with first_shot) gives the same shots, on every
    machine. Each shot costs one decoding, polynomial for method "greedy",
    so this estimates the success probability of codes whose decision tree is
    too large to walk. */
    std::vector<uint8_t> sample_shots(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                      uint64_t first_shot = 0) const;
    //! The seed of shot `shot` of sample_shots.
    static uint64_t shot_seed(uint64_t seed, uint64_t shot);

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

    /*! The loss distance of this decoder: the fewest lost qubits that can make
    it fail, whichever qubits they are. Any loss_distance() - 1 losses are
    always tolerated. It belongs to the decoder (its basis and its policy), not
    to the code: GraphCode::distance is the least weight of a logical
    operator, and the two differ in general. With `max_losses`, nothing is
    returned as soon as the decoder is known to survive every pattern of that
    many losses. The search follows the decision tree with at most t losses,
    for t = 0, 1, ..., so it costs about n^t decodings. */
    std::optional<size_t> loss_distance(std::optional<size_t> max_losses = std::nullopt) const;

    /*! The break-even loss: the physical loss rate below which the logical
    loss rate is lower than the physical one, or nothing if the code never
    does better than a bare qubit. */
    std::optional<double> break_even_loss() const;

  private:
    enum class Method { Enumerate, Greedy, Optimal };
    /* Asked for the outcome of each attempt in turn: 1 if its qubit is there, 0
    if it is lost, -1 if not known yet (the decoding stops and says what is next). */
    using Oracle = std::function<int(const LossAttempt &)>;
    LossDecoding decode_with(const Oracle &oracle) const;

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

    // ----- Without enumeration: methods "greedy" and "optimal" (loss_linear.cpp) -----
    struct Bits {
        uint64_t x = 0, z = 0;
    };
    /* The Paulis base * prod(gens[i] for i in c) over `width` positions, for
    a coefficient mask c. colx[q] and colz[q] say which generators have an X
    (or Z) bit at position q, so a constraint on one position is one row. */
    struct LinearSpace {
        size_t width = 0;
        Bits base;
        std::vector<Bits> gens;
        std::vector<PauliRow> rows;  //!< base then gens, to get the sign of a product
        std::vector<uint64_t> colx, colz;
        Bits at(uint64_t c) const;
    };
    //! Linear equations over GF(2) on the coefficients (gf2.h).
    using Affine = gf2::Affine;
    /* Constrain position q: 'I' identity, 'X'/'Y'/'Z' exactly that letter,
    'x'/'y'/'z' the identity or that letter. False if no solution is left. */
    static bool constrain(Affine &a, const LinearSpace &sp, size_t q, char what);
    struct Key {
        uint64_t a, b, c, d;
        bool operator==(const Key &o) const { return a == o.a && b == o.b && c == o.c && d == o.d; }
    };
    struct PlanKey {
        Key key;
        uint64_t extra;
        bool operator==(const PlanKey &o) const { return key == o.key && extra == o.extra; }
    };
    struct KeyHash {
        size_t operator()(const Key &k) const;
        size_t operator()(const PlanKey &k) const;
    };
    struct OptNode {
        double p = 0, e = 0;  //!< success probability and expected attempts from here
        int qubit = -1;       //!< code position to attempt next, or -1 when finished
        char basis = 0;       //!< 'X', 'Y', 'Z' or 'A' (arbitrary)
    };
    void build_spaces();
    // Pauli: the logical operator that has succeeded, or that can still succeed.
    std::optional<Op> pauli_solution(const PauliState &s, bool unmeasured_identity) const;
    Op pauli_op(uint64_t c) const;
    Op plan_pauli(const PauliState &s) const;
    const OptNode &optimal_pauli(const PauliState &s) const;
    // Arbitrary basis.
    struct ArbPlan {
        bool found = false;
        size_t target = 0;   //!< code position
        Bits pattern;        //!< code positions, never the target
        Bits c1, c2;         //!< the two checks, code positions
        uint64_t pending = 0;  //!< qubits still to measure, target included
        std::vector<double> score;
    };
    bool arb_check(Affine &a, const ArbState &s, size_t t, bool unmeasured_identity, int combo,
                   const ArbState *virt) const;
    std::optional<ArbPlan> arb_success(const ArbState &s) const;
    std::optional<ArbPlan> arb_success_uncached(const ArbState &s) const;
    bool arb_maybe_feasible(const ArbState &s) const;
    ArbPlan plan_arbitrary(const ArbState &s, size_t t, size_t num_orders) const;
    ArbPlan plan_arbitrary_uncached(const ArbState &s, size_t t, size_t num_orders) const;
    const OptNode &optimal_arbitrary(const ArbState &s) const;
    LossStrategy export_plan(const ArbPlan &p) const;
    // Shared by both.
    std::vector<std::vector<size_t>> orders(uint64_t free, const Key &seed, size_t count) const;
    uint64_t minimize(Affine &a, const LinearSpace &sp, const std::vector<size_t> &order, size_t shift) const;

    // ----- Shared -----
    enum class Policy { Paper, Rank, RankLeastReliableFirst };
    void choose_policy();
    size_t position(VertexIndex v) const;  //!< index of a code qubit in code.qubits()
    void walk_tree() const;
    // The product of the transmissions over a mask of code-qubit positions.
    double completion(uint64_t mask) const;

    // ----- One step of a policy (loss_state.cpp) -----
    /* What has been learned so far, over code positions: lost qubits, and the
    qubits measured in the arbitrary basis (arb) or in a Pauli (px, pz: X has
    px, Z has pz, Y both). A Pauli decoding has no arb. */
    struct Masks {
        uint64_t lost = 0, arb = 0, px = 0, pz = 0;
        uint64_t touched() const { return lost | arb | px | pz; }
        PauliState pauli() const { return PauliState{lost, px | pz, px, pz}; }
        ArbState arbitrary() const { return ArbState{lost, arb, px, pz}; }
    };
    /* What a policy remembers between its steps: the operator or strategy it
    is working on, so that measured qubits are not wasted when another one
    ranks the same. A fresh Memory starts from the state alone. */
    struct Memory {
        enum class Resume : uint8_t { Start, AfterTarget, AfterPattern };
        Method method = Method::Enumerate;
        Resume resume = Resume::Start;  //!< enumerate, arbitrary basis: where Algorithm 2 goes on from
        int current = -1;               //!< arbitrary basis: the target, a code position
        size_t strat = 0;               //!< enumerate, arbitrary basis: the strategy, an index of strategies_
        bool target_measured = false;   //!< enumerate, arbitrary basis
        std::optional<Op> op;           //!< greedy, Pauli: the operator being measured
        ArbPlan plan;                   //!< greedy, arbitrary basis: the strategy being measured
    };
    //! A policy's answer: the next attempt, or that decoding has finished.
    struct Next {
        bool finished = false, success = false;
        int qubit = -1;  //!< code position
        char basis = 0;  //!< 'X', 'Y', 'Z' or 'A' (arbitrary)
        std::optional<Op> op;                  //!< Pauli, on success: the logical operator read out
        std::optional<LossStrategy> strategy;  //!< arbitrary basis, on success
    };
    Next policy_next(Method m, const Masks &s, Memory &mem) const;
    Next next_enumerate_pauli(const Masks &s) const;
    Next next_linear_pauli(Method m, const Masks &s, Memory &mem) const;
    Next next_enumerate_arbitrary(const Masks &s, Memory &mem) const;
    Next next_linear_arbitrary(Method m, const Masks &s, Memory &mem) const;
    //! Throws std::invalid_argument unless method m can run on this decoder.
    void check_method(Method m) const;
    Method parse_method(const std::string &name) const;
    static void record(Masks &s, size_t q, char basis, bool arrived);
    bool masks_success(const Masks &s) const;
    bool masks_possible(const Masks &s) const;
    //! Decode with policy m, asking the oracle for the outcome of each attempt.
    LossDecoding drive(Method m, const Oracle &oracle) const;

    GraphCode code_;
    std::string basis_;
    size_t logical_;
    std::vector<double> transmission_;  //!< empty: choices that ignore the transmission
    Policy policy_ = Policy::Paper;
    Method method_ = Method::Enumerate;
    LinearSpace space_;  //!< register and optimal: the code (Pauli) or the register with its input (arbitrary)
    mutable std::unordered_map<Key, OptNode, KeyHash> optimal_;
    // Greedy method, arbitrary basis: answers already found, by state.
    mutable std::unordered_map<Key, std::optional<ArbPlan>, KeyHash> success_cache_;
    mutable std::unordered_map<PlanKey, ArbPlan, KeyHash> plan_cache_;
    std::vector<Op> ops_;                  //!< Pauli bases
    std::vector<Strat> strategies_;        //!< arbitrary basis
    mutable std::map<ArbState, std::vector<size_t>> remaining_cache_;
    mutable std::map<std::pair<ArbState, int>, size_t> pick_cache_;
    mutable std::optional<std::map<std::pair<size_t, size_t>, uint64_t>> counts_;
    mutable std::vector<std::pair<uint64_t, uint64_t>> leaves_;  //!< successful leaves: (succeeded, lost) masks
};

/*! Where a decoding has got to, as a value: which code qubits are lost and
which are measured, in which basis. The caller chooses each attempt and says
whether its qubit arrived, so a decoding can be stepped, copied and branched
from any point, with any policy: the decoder's own (policy_action), another
built-in one, or an outside agent. The step functions return a new state.

A round is a batch of attempts decided together from the outcomes before it:
measure and apply make one attempt, a round of its own; step_round makes several.
Loss does not depend on the round yet; it is counted for a later loss model.

The decoder must outlive its states. */
class LossDecoder::State {
  public:
    //! An attempt, whether its qubit arrived, and the round it was made in.
    struct Event {
        LossAttempt attempt;
        bool arrived = true;
        size_t round = 0;
    };

    State() = default;

    const LossDecoder &decoder() const;
    /*! The measurements so far determine the logical measurement: for a Pauli,
    some logical operator is fully measured; for the arbitrary basis, the
    logical qubit is teleported onto a target measured in the arbitrary basis. */
    bool success() const;
    /*! Some way to finish could still succeed. Exact for a Pauli. For the
    arbitrary basis it is a linear relaxation: False means no strategy is left;
    True means one may be (two checks exist, but may disagree on qubits not yet
    measured). */
    bool possible() const;
    //! success(), or not possible(), or no code qubit left to measure.
    bool terminal() const;
    //! Rounds so far.
    size_t round() const { return round_; }

    /*! Attempt to measure code qubit `qubit` (a vertex) in `basis` ("X", "Y",
    "Z", or "arbitrary" for an arbitrary-basis decoder), as a round of its
    own; `arrived` says whether it was there. Throws std::invalid_argument for
    a vertex that is not a code qubit, one already attempted, or a basis the
    decoder does not measure. */
    State measure(VertexIndex qubit, const std::string &basis, bool arrived) const;
    State apply(const LossAttempt &attempt, bool arrived) const;
    //! Several attempts on different qubits, decided together: one round.
    State step_round(const std::vector<std::pair<LossAttempt, bool>> &batch) const;

    /*! Every attempt that keeps the decoding possible() if its qubit arrives,
    by qubit and then basis (X, Y, Z, arbitrary). Nothing once terminal(). A
    lost qubit is the same whatever basis was tried, so that does not count. */
    std::vector<LossAttempt> actions() const;
    /*! The same as a mask: entry 4 q + b is 1 if basis b (X, Y, Z, arbitrary) of
    code qubit q (in the order of code.qubits()) is in actions(). */
    std::vector<uint8_t> action_mask() const;
    /*! Per code qubit (in the order of code.qubits()): 0 not attempted, 1 lost,
    2 X, 3 Y, 4 Z, 5 arbitrary. */
    std::vector<uint8_t> status() const;

    /*! What a built-in policy attempts next from here: "" for the decoder's own
    method, else "enumerate" (only for a decoder built with it), "greedy", or
    "optimal" (needs the decoder's transmission and at most kMaxOptimalQubits
    code qubits). Nothing once that policy has finished. A policy remembers
    the operator or strategy it is working on: it carries on with it when the
    next step is the attempt this function returned, and otherwise starts
    again from the state. So following it from initial_state() is exactly the
    decoding that decode() replays. */
    std::optional<LossAttempt> policy_action(const std::string &method = "") const;

    const std::vector<Event> &history() const { return history_; }
    //! The code qubits found lost, in order.
    std::vector<VertexIndex> lost() const;
    /*! The state as four bit masks over code positions (bit j is code.qubits()[j]):
    lost, arbitrary, and the X and Z parts of the Pauli measurements (Y sets
    both). Equal keys mean equal states, whatever the order of the attempts. */
    std::array<uint64_t, 4> key() const;
    //! Pauli, on success: a logical operator that is read out, a signed Pauli string over the code qubits.
    std::optional<std::string> logical_operator() const;
    //! Arbitrary basis, on success: a strategy that is complete.
    std::optional<LossStrategy> strategy() const;
    /*! The measurements so far as a circuit: MX, MY or M for each Pauli
    attempt whose qubit arrived, in order, on the code qubits' vertices.
    Lost qubits and arbitrary-basis attempts are not in it. Valid Stim. */
    Circuit circuit() const;
    /*! Pauli, on success: the value of the logical measurement as a bit (0
    for eigenvalue +1), from the result bits of circuit()'s measurements, in
    order. */
    int logical_outcome(const std::vector<int> &results) const;
    std::string str() const;

    //! Keeps the decoder alive, for the Python bindings.
    std::shared_ptr<const void> owner;

  private:
    friend class LossDecoder;
    State apply_one(size_t pos, char basis, bool arrived, bool keep_memory) const;

    const LossDecoder *dec_ = nullptr;
    Masks m_;
    size_t round_ = 0;
    std::vector<Event> history_;
    Memory mem_;
    // The answer of the last policy_action: the attempt, as (code position, basis), and the memory after it.
    struct Proposal {
        int qubit;
        char basis;
        Memory mem;
    };
    mutable std::optional<Proposal> proposal_;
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
    //! Where the decoding has got to, to step on from (with the decoder's policy or any other).
    LossDecoder::State state;
};

} // namespace graphsim

#endif // GRAPHSIM_LOSS_DECODER_H
