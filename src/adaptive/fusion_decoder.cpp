// fusion_decoder.cpp
//
// Loss-tolerant logical fusion of two graph codes. See fusion_decoder.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/fusion_decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <unordered_map>

#include "adaptive/gf2.h"
#include "adaptive/pauli_coset.h"
#include "adaptive/loss_decoder.h"

namespace graphsim {

namespace {

using gf2::letter_at;
using gf2::lowest_bit;
using gf2::popcount64;
using gf2::Affine;
using gf2::Bits;
using gf2::PauliCoset;
using gf2::lower;
using gf2::parse_row;
using gf2::uniform;

bool is_pauli(char p) { return p == 'X' || p == 'Y' || p == 'Z'; }
int pauli_index(char p) { return p == 'X' ? 0 : p == 'Y' ? 1 : 2; }
bool pauli_x(char p) { return p == 'X' || p == 'Y'; }
bool pauli_z(char p) { return p == 'Z' || p == 'Y'; }
// The product of the two Paulis other than I, up to phase: the third letter.
char third(char p, char q) {
    for (char c : {'X', 'Y', 'Z'}) {
        if (c != p && c != q) return c;
    }
    return 'I';
}
// A two-qubit Pauli (a, b) as 4 bits: x_a, z_a, x_b, z_b.
unsigned pair_vector(char a, char b) {
    return unsigned(pauli_x(a)) | unsigned(pauli_z(a)) << 1 | unsigned(pauli_x(b)) << 2 | unsigned(pauli_z(b)) << 3;
}
bool parity4(unsigned v) { return popcount64(v) & 1; }

// The probabilities that differ by less than this are a tie.
constexpr double kTie = 1e-12;
// The flip-aware lookahead changes its choice only for at least this gain.
constexpr double kGain = 1e-9;
// How many elimination orders the planner tries.
constexpr size_t kOrders = 4;
// The most states a cache keeps before it is cleared.
constexpr size_t kCacheLimit = size_t(1) << 18;
// The most (assignment, outcome) pairs the transversal search walks.
constexpr double kMaxTransversalWork = 4e9;
// The most checks used to decode flips (the probability table has 4 * 2^checks entries).
constexpr size_t kMaxChecks = 12;
// Flip decoding takes the flip rate to be at least this, so that it can rank flips even at p_flip = 0.
constexpr double kMinFlipRate = 1e-6;
// The most fusions whose outcomes the flip-aware lookahead branches on; it assumes the rest are measurements.
constexpr int kMaxLookaheadFusions = 5;

const char *outcome_name(FusionOutcome o) {
    switch (o) {
    case FusionOutcome::Success: return "success";
    case FusionOutcome::Fail: return "fail";
    case FusionOutcome::Erased: return "erased";
    case FusionOutcome::Lost: return "lost";
    }
    return "?";
}

} // namespace

// ----- FusionBasis -----

FusionBasis::FusionBasis(char pa_, char qa_, char pb_, char qb_) : pa(pa_), qa(qa_), pb(pb_), qb(qb_) {
    if (!is_pauli(pa) || !is_pauli(qa) || !is_pauli(pb) || !is_pauli(qb) || pa == qa || pb == qb) {
        throw std::invalid_argument("A fusion basis needs two different Paulis (X, Y or Z) on each qubit, got " +
                                    std::string{pa, pb, '/', qa, qb} + ".");
    }
}

FusionBasis FusionBasis::parse(const std::string &name) {
    if (name.size() != 5 || name[2] != '/') {
        throw std::invalid_argument("A fusion basis is named 'PaPb/QaQb', such as 'XX/ZZ' or 'XZ/ZX'; got '" + name +
                                    "'.");
    }
    return FusionBasis(name[0], name[3], name[1], name[4]);
}

std::string FusionBasis::name() const { return std::string{pa, pb, '/', qa, qb}; }

std::vector<FusionBasis> FusionBasis::all() {
    std::vector<FusionBasis> out = {FusionBasis('X', 'Z', 'X', 'Z')};
    const char L[3] = {'X', 'Y', 'Z'};
    for (char pa : L) {
        for (char qa : L) {
            for (char pb : L) {
                for (char qb : L) {
                    if (pa == qa || pb == qb) continue;
                    FusionBasis b(pa, qa, pb, qb);
                    if (!(b == out[0])) out.push_back(b);
                }
            }
        }
    }
    return out;
}

char FusionBasis::partner(char p) const {
    if (p == pa) return pb;
    if (p == qa) return qb;
    return third(pb, qb);
}

// ----- FusionAction -----

FusionAction FusionAction::fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure, int boost) {
    if (failure != 'P' && failure != 'Q') throw std::invalid_argument("The failure basis is 'P' or 'Q'.");
    FusionAction act;
    act.is_fusion = true;
    act.a = a;
    act.b = b;
    act.basis = basis;
    act.failure = failure;
    act.boost = boost;
    return act;
}

FusionAction FusionAction::measure(int block, VertexIndex qubit, char pauli) {
    if (block != 0 && block != 1) throw std::invalid_argument("The block is 0 (code A) or 1 (code B).");
    if (!is_pauli(pauli)) throw std::invalid_argument("A measurement basis is X, Y or Z.");
    FusionAction act;
    act.is_fusion = false;
    act.block = block;
    act.qubit = qubit;
    act.pauli = pauli;
    return act;
}

std::string FusionAction::failure_paulis() const {
    return failure == 'P' ? std::string{basis.pa, basis.pb} : std::string{basis.qa, basis.qb};
}

std::string FusionAction::flippable_parity() const {
    return failure == 'P' ? std::string{basis.qa, basis.qb} : std::string{basis.pa, basis.pb};
}

std::string FusionAction::str() const {
    if (is_fusion) {
        return "fuse(" + std::to_string(a) + ", " + std::to_string(b) + ", " + basis.name() + ", failure " +
               failure_paulis() + (boost ? ", boost " + std::to_string(boost) : "") + ")";
    }
    return std::string("measure(") + (block ? "B" : "A") + " " + std::to_string(qubit) + ", " + pauli + ")";
}

bool FusionAction::operator==(const FusionAction &o) const {
    if (is_fusion != o.is_fusion) return false;
    if (is_fusion) return a == o.a && b == o.b && basis == o.basis && failure == o.failure && boost == o.boost;
    return block == o.block && qubit == o.qubit && pauli == o.pauli;
}

// ----- The model: codes, linear algebra and policies -----

struct FusionModel {
    enum class Method { BellFixedPair, Greedy, Transversal, Optimal };
    struct Option {
        FusionBasis basis;
        char failure;
        int sigma;   // the pairing of Paulis, see FusionBasis::partner
        char fa, fb; // what a failure reads
        FusionLevel level;
    };
    struct Extra {
        size_t a, b;
        FusionBasis basis;
        int sigma;
    };
    struct Plan {
        bool found = false;
        bool extra = false;
        Extra e{0, 0, FusionBasis(), 0};
        uint64_t px = 0, pz = 0, pending = 0;
        std::vector<double> score;
    };
    struct Key {
        uint64_t lost, single, sx, sz, fused;
        std::string pairs;
        bool operator==(const Key &o) const {
            return lost == o.lost && single == o.single && sx == o.sx && sz == o.sz && fused == o.fused &&
                   pairs == o.pairs;
        }
    };
    struct KeyHash {
        size_t operator()(const Key &k) const {
            gf2::WordHash h;
            for (uint64_t v : {k.lost, k.single, k.sx, k.sz, k.fused}) h.add(v);
            for (char c : k.pairs) h.add(uint64_t(uint8_t(c)));
            return size_t(h.value());
        }
    };
    // Given logical success, before the syndrome is known: the readout is accepted and right, or
    // accepted and wrong. The rest is rejected.
    struct FlipOdds {
        double correct = 1, wrong = 0;
    };
    // What decoding flips needs to know of a state whose parities are both known.
    struct FlipModel {
        std::vector<uint64_t> checks;  // stabilizers that were measured, as generator masks
        // Per fused pair, what its flip changes: bit 0 XX, bit 1 ZZ, bit 2 + i check i.
        std::vector<uint32_t> effect;
        std::vector<double> prob;      // probability of each combination of those bits
    };
    struct Readout {
        unsigned correction = 0;  // bit 0: XX was read wrong, bit 1: ZZ
        double confidence = 1;    // the probability that the corrected parities are right
    };
    struct OptNode {
        double value = 0;  // the success probability, or correct - flip_weight * wrong when flip-aware
        bool has_action = false;
        FusionAction action;
    };

    GraphCode code_a, code_b;
    size_t na = 0, nb = 0, N = 0;
    double p_erase = 0, flip_weight = 0;
    std::vector<FusionLevel> levels;    // by increasing boost
    std::optional<double> ancilla_eta;  // per ancilla photon; nothing: that of the fused photons
    std::vector<double> eta;  // planning transmission, N entries
    std::vector<double> eta_given;
    std::string method_name;
    Method method = Method::Greedy;
    std::vector<FusionBasis> bases;
    std::vector<Option> options;
    std::vector<int> sigmas;  // distinct pairings among the options, with a basis for each
    std::vector<FusionBasis> sigma_basis;
    std::vector<std::pair<size_t, size_t>> pairs;
    std::vector<int> transversal_choice;

    // X_a X_b and Z_a Z_b, each times the stabilizers of both codes, over N positions.
    PauliCoset ops[2];
    PauliCoset stabilizers;  // the same generators, times the identity
    size_t num_stabilizers = 0;

    mutable std::unordered_map<Key, Plan, KeyHash> plan_cache;
    mutable std::unordered_map<Key, OptNode, KeyHash> opt_cache;
    mutable std::unordered_map<Key, FlipOdds, KeyHash> flip_cache;
    mutable std::unordered_map<Key, double, KeyHash> estimate_cache;

    FusionModel(const GraphCode &a, const GraphCode &b) : code_a(a), code_b(b) {}

    uint64_t all() const { return N == 64 ? ~uint64_t(0) : (uint64_t(1) << N) - 1; }
    uint64_t block_mask(int block) const {
        const uint64_t a = (uint64_t(1) << na) - 1;
        return block ? all() & ~a : a;
    }

    // ----- Boosting -----
    //
    // A fusion at boost level k takes 2^(k+1) - 2 ancilla photons, and one of them lost erases it.

    // The probability that every ancilla photon of a fusion arrives, when its two fused photons
    // both do with probability t. By default an ancilla photon is as lossy as the geometric
    // mean of those two, so they arrive with probability t^(2^k - 1).
    double ancillas_arrive(double t, int boost) const {
        if (boost == 0) return 1;
        const double pairs = std::ldexp(1.0, boost) - 1;
        return ancilla_eta ? std::pow(*ancilla_eta, 2 * pairs) : std::pow(t, pairs);
    }
    // The probability that every photon of a fusion arrives, ancillas included.
    double all_arrive(double t, int boost) const { return t * ancillas_arrive(t, boost); }

    const FusionLevel &level(int boost) const {
        for (const FusionLevel &l : levels) {
            if (l.boost == boost) return l;
        }
        throw std::invalid_argument("This decoder has no fusions at boost level " + std::to_string(boost) + ".");
    }
    // The probability of success when every photon arrives. A flip counts as one.
    double p_success(const FusionLevel &l) const { return 1 - l.p_fail - p_erase; }
    bool can_flip() const {
        return std::any_of(levels.begin(), levels.end(), [](const FusionLevel &l) { return l.p_flip > 0; });
    }

    size_t position(int block, VertexIndex v) const {
        const std::vector<VertexIndex> &qs = block ? code_b.qubits() : code_a.qubits();
        auto it = std::lower_bound(qs.begin(), qs.end(), v);
        if (it == qs.end() || *it != v) {
            throw std::invalid_argument("Vertex " + std::to_string(v) + " is not a code qubit of code " +
                                        (block ? "B" : "A") + ".");
        }
        return size_t(it - qs.begin()) + (block ? na : 0);
    }
    int block_of(size_t p) const { return p < na ? 0 : 1; }
    VertexIndex vertex(size_t p) const { return p < na ? code_a.qubits()[p] : code_b.qubits()[p - na]; }

    static int sigma_of(const FusionBasis &b) {
        return pauli_index(b.partner('X')) * 9 + pauli_index(b.partner('Y')) * 3 + pauli_index(b.partner('Z'));
    }

    // Which parities are known does not depend on the failure bases of the fusions that succeeded;
    // which of them can be wrong, and how likely, depends on those and on the boost levels (with_failure).
    Key key_of(const FusionState &s, bool with_failure = false) const {
        Key k{s.lost_, s.single_, s.sx_, s.sz_, s.fused_, {}};
        std::vector<std::array<uint8_t, 5>> ps;
        for (const FusionState::Pair &p : s.pairs_) {
            const uint8_t failure = with_failure ? uint8_t(p.failure == 'P' ? p.basis.pa : p.basis.qa) : uint8_t(0);
            ps.push_back({p.a, p.b, uint8_t(sigma_of(p.basis)), failure, uint8_t(with_failure ? p.boost : 0)});
        }
        std::sort(ps.begin(), ps.end());
        // The planner's elimination orders are seeded by the key without failure bases, so leave the level out there.
        const size_t used = with_failure ? 5 : 4;
        for (const auto &p : ps) k.pairs.append(reinterpret_cast<const char *>(p.data()), used);
        return k;
    }
    // Whether the policy plans for flips.
    bool flip_aware() const { return flip_weight > 0 && can_flip(); }

    // ----- Linear algebra -----

    // The restriction of operator w to (pa, pb) lies in span{P_a P_b, Q_a Q_b}: two equations.
    bool add_pair(Affine &a, int w, size_t pa, size_t pb, const FusionBasis &basis) const {
        const unsigned u1 = pair_vector(basis.pa, basis.pb), u2 = pair_vector(basis.qa, basis.qb);
        int found = 0;
        for (unsigned v = 1; v < 16 && found < 2; v++) {
            if (parity4(v & u1) || parity4(v & u2)) continue;
            if (!ops[w].constrain_parity(a, pa, pb, v)) return false;
            found++;
        }
        return true;
    }

    /* Every condition the state puts on operator w. Untouched qubits are the
    identity, or free; vmask marks untouched qubits that must be the identity
    or the letter in (vx, vz); `extra` is a fusion to assume successful. */
    bool constrain(Affine &a, int w, const FusionState &s, bool untouched_identity, uint64_t vx = 0, uint64_t vz = 0,
                   uint64_t vmask = 0, const Extra *extra = nullptr) const {
        for (size_t p = 0; p < N; p++) {
            const uint64_t bit = uint64_t(1) << p;
            if (s.fused_ & bit) continue;
            if (extra && (p == extra->a || p == extra->b)) continue;
            char what;
            if (s.lost_ & bit) {
                what = 'I';
            } else if (s.single_ & bit) {
                what = lower(letter_at(s.sx_, s.sz_, p));
            } else if (vmask & bit) {
                what = lower(letter_at(vx, vz, p));
            } else if (untouched_identity) {
                what = 'I';
            } else {
                continue;
            }
            if (!ops[w].constrain(a, p, what)) return false;
        }
        for (const FusionState::Pair &pr : s.pairs_) {
            if (!add_pair(a, w, pr.a, pr.b, pr.basis)) return false;
        }
        if (extra && !add_pair(a, w, extra->a, extra->b, extra->basis)) return false;
        return true;
    }

    bool recovered(const FusionState &s, int w) const {
        Affine a;
        return constrain(a, w, s, true);
    }

    std::optional<uint64_t> solution(const FusionState &s, int w) const {
        Affine a;
        if (!constrain(a, w, s, true)) return std::nullopt;
        return a.solution();
    }

    bool possible(const FusionState &s) const {
        const uint64_t untouched = all() & ~s.acted();
        // Single-qubit measurements alone never read both parities: a fusion is needed.
        if (s.pairs_.empty() && (!(untouched & block_mask(0)) || !(untouched & block_mask(1)))) return false;
        Affine a, b;
        return constrain(a, 0, s, false) && constrain(b, 1, s, false);
    }

    // Whether operator o uses the parity of pair `pr` that a flip makes wrong.
    static bool uses_flippable(const Bits &o, const FusionState::Pair &pr) {
        const unsigned r = unsigned((o.x >> pr.a) & 1) | unsigned((o.z >> pr.a) & 1) << 1 |
                           unsigned((o.x >> pr.b) & 1) << 2 | unsigned((o.z >> pr.b) & 1) << 3;
        const unsigned uP = pair_vector(pr.basis.pa, pr.basis.pb), uQ = pair_vector(pr.basis.qa, pr.basis.qb);
        for (unsigned alpha = 0; alpha < 2; alpha++) {
            for (unsigned beta = 0; beta < 2; beta++) {
                if (((alpha ? uP : 0) ^ (beta ? uQ : 0)) == r) return pr.failure == 'P' ? beta : alpha;
            }
        }
        throw std::logic_error("A fused pair's restriction is outside its span.");
    }

    // ----- Flips -----
    //
    // A stabilizer of the two codes that is a product of measured operators is a check: it must
    // read +1, so a flip in it shows. Each fused pair flips independently, with a
    // probability set by its boost level, and changes a known set of checks and logical parities. Given the checks'
    // values, the readout corrects the parities by the most likely of the four combinations.

    double flip_rate(const FusionLevel &l) const {
        const double ps = p_success(l);
        const double q = ps > 0 ? l.p_flip / ps : 0;
        return std::min(std::max(q, kMinFlipRate), 1 - kMinFlipRate);
    }

    // For a state whose parities are both known.
    FlipModel flip_model(const FusionState &s) const {
        FlipModel f;
        const size_t n = s.pairs_.size();
        f.effect.assign(n, 0);
        auto exposed = [&](const Bits &o) {  // the pairs whose flip changes this operator
            uint64_t v = 0;
            for (size_t i = 0; i < n; i++) v |= uint64_t(uses_flippable(o, s.pairs_[i])) << i;
            return v;
        };
        auto record = [&](uint64_t v, size_t bit) {
            for (; v; v &= v - 1) f.effect[size_t(lowest_bit(v))] |= uint32_t(1) << bit;
        };
        Affine known;
        for (int w = 0; w < 2; w++) {
            Affine a;
            if (!constrain(a, w, s, true)) throw std::logic_error("A logical parity is not known.");
            record(exposed(ops[w].at(a.solution())), size_t(w));
            if (w == 0) known = std::move(a);
        }
        // The measured stabilizers solve the same equations with every right-hand side 0: one per free coefficient.
        uint64_t pivots = 0;
        for (const Affine::Row &r : known.rows) pivots |= r.pivot;
        std::vector<uint64_t> independent;
        for (size_t g = 0; g < num_stabilizers && f.checks.size() < kMaxChecks; g++) {
            if ((pivots >> g) & 1) continue;
            uint64_t c = uint64_t(1) << g;
            for (const Affine::Row &r : known.rows) {
                if ((r.c >> g) & 1) c |= r.pivot;
            }
            const uint64_t v = exposed(stabilizers.at(c));
            uint64_t rest = v;
            for (uint64_t e : independent) rest = std::min(rest, rest ^ e);
            if (!rest) continue;  // no flip changes it, or the checks so far already tell
            independent.push_back(rest);
            record(v, 2 + f.checks.size());
            f.checks.push_back(c);
        }
        f.prob.assign(size_t(4) << f.checks.size(), 0.0);
        f.prob[0] = 1;
        for (size_t k = 0; k < n; k++) {
            const uint32_t e = f.effect[k];
            if (!e) continue;
            const double q = flip_rate(level(s.pairs_[k].boost));
            for (size_t i = 0; i < f.prob.size(); i++) {
                const size_t j = i ^ e;
                if (i > j) continue;
                const double u = f.prob[i], v = f.prob[j];
                f.prob[i] = u * (1 - q) + v * q;
                f.prob[j] = v * (1 - q) + u * q;
            }
        }
        return f;
    }

    // The most likely combination of wrong parities, given the checks that came out -1.
    static Readout readout(const FlipModel &f, size_t syndrome) {
        const double *p = &f.prob[syndrome << 2];
        const double total = p[0] + p[1] + p[2] + p[3];
        Readout r;
        for (unsigned c = 1; c < 4; c++) {
            if (p[c] > p[r.correction] + kTie * total) r.correction = c;
        }
        // A syndrome that no flips give cannot come from this error model.
        r.confidence = total > 0 ? p[r.correction] / total : 0;
        return r;
    }

    // Accepting gains `confidence` and costs flip_weight * (1 - confidence); rejecting is worth 0.
    bool accept(double confidence) const { return confidence - flip_weight * (1 - confidence) >= -kTie; }

    FlipOdds flip_odds(const FusionState &s) const {
        if (!can_flip()) return FlipOdds();
        const Key key = key_of(s, true);
        auto it = flip_cache.find(key);
        if (it != flip_cache.end()) return it->second;
        if (flip_cache.size() >= kCacheLimit) flip_cache.clear();
        const FlipModel f = flip_model(s);
        FlipOdds odds;
        odds.correct = 0;
        for (size_t syndrome = 0; syndrome << 2 < f.prob.size(); syndrome++) {
            const Readout r = readout(f, syndrome);
            if (!accept(r.confidence)) continue;
            const double *p = &f.prob[syndrome << 2];
            for (unsigned c = 0; c < 4; c++) (c == r.correction ? odds.correct : odds.wrong) += p[c];
        }
        flip_cache.emplace(key, odds);
        return odds;
    }

    // What the flip-aware policies maximize, for a state whose parities are both known.
    double flip_value(const FusionState &s) const {
        const FlipOdds o = flip_odds(s);
        return o.correct - flip_weight * o.wrong;
    }

    static size_t true_syndrome(const FusionState &s, const FlipModel &f, unsigned *logical = nullptr) {
        uint32_t e = 0;
        for (size_t i = 0; i < s.pairs_.size(); i++) {
            if (s.pairs_[i].flipped) e ^= f.effect[i];
        }
        if (logical) *logical = e & 3;
        return size_t(e >> 2);
    }

    // The value (0 for +1) of a product O of measured operators, from the results of FusionState::circuit().
    int read_operator(const FusionState &s, const PauliRow &O, const std::vector<int> &results) const {
        PauliRow M(N);
        int bit = 0;
        size_t r = 0;
        auto factor = [&](size_t pa, char la, size_t pb, char lb, size_t rec) {
            if (rec >= results.size()) throw std::invalid_argument("Too few measurement results.");
            PauliRow f(N);
            if (la != 'I') f.set(pa, la);
            if (lb != 'I') f.set(pb, lb);
            M.multiply_by(f);
            bit ^= results[rec] & 1;
        };
        size_t pair_index = 0;
        for (const FusionEvent &ev : s.history_) {
            const FusionAction &a = ev.action;
            if (a.is_fusion) {
                const size_t pa = position(0, a.a), pb = position(1, a.b);
                if (ev.outcome == FusionOutcome::Success) {
                    const FusionState::Pair &pr = s.pairs_[pair_index++];
                    const unsigned rv = pair_vector(O.letter(pa), O.letter(pb));
                    const unsigned uP = pair_vector(pr.basis.pa, pr.basis.pb), uQ = pair_vector(pr.basis.qa, pr.basis.qb);
                    bool done = false;
                    for (unsigned alpha = 0; alpha < 2 && !done; alpha++) {
                        for (unsigned beta = 0; beta < 2 && !done; beta++) {
                            if (((alpha ? uP : 0) ^ (beta ? uQ : 0)) != rv) continue;
                            if (alpha) factor(pa, pr.basis.pa, pb, pr.basis.pb, r);
                            if (beta) factor(pa, pr.basis.qa, pb, pr.basis.qb, r + 1);
                            done = true;
                        }
                    }
                    if (!done) throw std::logic_error("A fused pair's restriction is outside its span.");
                    r += 2;
                } else if (ev.outcome == FusionOutcome::Fail) {
                    const std::string f = a.failure_paulis();
                    if (O.letter(pa) != 'I') factor(pa, f[0], pb, 'I', r);
                    if (O.letter(pb) != 'I') factor(pa, 'I', pb, f[1], r + 1);
                    r += 2;
                }
            } else if (ev.outcome == FusionOutcome::Success) {
                const size_t p = position(a.block, a.qubit);
                if (O.letter(p) != 'I') factor(p, a.pauli, p, 'I', r);
                r += 1;
            }
        }
        for (size_t p = 0; p < N; p++) {
            if (O.letter(p) != M.letter(p)) throw std::logic_error("The measured operators do not make up the parity.");
        }
        const unsigned dphase = (O.phase - M.phase) & 3;
        if (dphase & 1) throw std::logic_error("The parity came out anti-Hermitian.");
        return bit ^ int(dphase >> 1);
    }

    size_t measured_syndrome(const FusionState &s, const FlipModel &f, const std::vector<int> &results) const {
        size_t syndrome = 0;
        for (size_t i = 0; i < f.checks.size(); i++) {
            syndrome |= size_t(read_operator(s, stabilizers.row(f.checks[i]), results)) << i;
        }
        return syndrome;
    }

    // ----- Planning (bell_fixed_pair and greedy) -----

    // The boost level at which a fusion of (a, b) is most likely to succeed.
    const FusionLevel &likeliest_level(size_t a, size_t b) const {
        const double t = eta[a] * eta[b];
        const FusionLevel *best = &levels[0];
        for (const FusionLevel &l : levels) {
            if (all_arrive(t, l.boost) * p_success(l) > all_arrive(t, best->boost) * p_success(*best) + kTie) best = &l;
        }
        return *best;
    }

    // The probability that every step of the plan works.
    double plan_probability(const Plan &p) const {
        double prob = 1;
        for (uint64_t m = p.pending; m; m &= m - 1) prob *= eta[size_t(lowest_bit(m))];
        if (p.extra) {
            const FusionLevel &l = likeliest_level(p.e.a, p.e.b);
            prob *= all_arrive(eta[p.e.a] * eta[p.e.b], l.boost) * p_success(l);
        }
        return prob;
    }

    std::vector<double> plan_score(const Plan &p) const {
        const double pending = double(popcount64(p.pending)) + (p.extra ? 1.0 : 0.0);
        const double support = double(popcount64(p.px | p.pz));
        const double e = p.extra ? double(p.e.a * 64 + p.e.b) : -1.0;
        const double sig = p.extra ? double(p.e.sigma) : -1.0;
        // Bell et al. keep to a plan through the qubits already fused while there is one.
        if (method == Method::BellFixedPair) return {p.extra ? 1.0 : 0.0, pending, support, e, sig};
        return {-plan_probability(p), pending, support, p.extra ? 1.0 : 0.0, e, sig};
    }

    void plan_with(const FusionState &s, const Extra *extra, uint64_t seed, Plan &best) const {
        for_each_plan(s, extra, seed, [&](Plan &p) {
            p.score = plan_score(p);
            if (!best.found || p.score < best.score) best = p;
        });
    }

    // Calls visit(Plan &) with a plan for each elimination order tried (some may be equal).
    template <class Visit>
    void for_each_plan(const FusionState &s, const Extra *extra, uint64_t seed, Visit visit) const {
        uint64_t untouched = all() & ~s.acted();
        if (extra) untouched &= ~((uint64_t(1) << extra->a) | (uint64_t(1) << extra->b));
        {
            Affine a, b;
            if (!constrain(a, 0, s, false, 0, 0, 0, extra) || !constrain(b, 1, s, false, 0, 0, 0, extra)) return;
        }
        for (const std::vector<size_t> &order : gf2::elimination_orders(untouched, eta, seed, kOrders)) {
            for (int first = 0; first < 2; first++) {
                const int w1 = first, w2 = 1 - first;
                Affine a1;
                if (!constrain(a1, w1, s, false, 0, 0, 0, extra)) continue;
                ops[w1].minimize(a1, order);
                const Bits o1 = ops[w1].at(a1.solution());
                const uint64_t x1 = o1.x & untouched, z1 = o1.z & untouched;
                Affine a2;
                if (!constrain(a2, w2, s, false, x1, z1, x1 | z1, extra)) continue;
                ops[w2].minimize(a2, order);
                const Bits o2 = ops[w2].at(a2.solution());
                const uint64_t x2 = o2.x & untouched, z2 = o2.z & untouched;
                Plan p;
                p.found = true;
                p.extra = extra != nullptr;
                if (extra) p.e = *extra;
                p.px = x1 | x2;
                p.pz = z1 | z2;
                p.pending = p.px | p.pz;
                visit(p);
            }
        }
    }

    const Plan &best_plan(const FusionState &s) const {
        const Key key = key_of(s);
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) return it->second;
        if (plan_cache.size() >= kCacheLimit) plan_cache.clear();
        const uint64_t seed = KeyHash()(key);
        Plan best;
        if (!s.pairs_.empty()) plan_with(s, nullptr, seed, best);
        const uint64_t untouched = all() & ~s.acted();
        auto consider = [&](size_t a, size_t b) {
            for (size_t i = 0; i < sigmas.size(); i++) {
                const Extra e{a, b, sigma_basis[i], sigmas[i]};
                plan_with(s, &e, seed, best);
            }
        };
        if (method == Method::BellFixedPair) {
            for (const auto &pr : pairs) {
                if (((untouched >> pr.first) & 1) && ((untouched >> pr.second) & 1)) consider(pr.first, pr.second);
            }
        } else {
            for (uint64_t ma = untouched & block_mask(0); ma; ma &= ma - 1) {
                for (uint64_t mb = untouched & block_mask(1); mb; mb &= mb - 1) {
                    consider(size_t(lowest_bit(ma)), size_t(lowest_bit(mb)));
                }
            }
        }
        return plan_cache.emplace(key, std::move(best)).first->second;
    }

    // ----- State transitions on positions -----

    static void set_single(FusionState &s, size_t p, char pauli) {
        const uint64_t bit = uint64_t(1) << p;
        s.single_ |= bit;
        if (pauli_x(pauli)) s.sx_ |= bit;
        if (pauli_z(pauli)) s.sz_ |= bit;
    }

    void require_untouched(const FusionState &s, size_t p) const {
        if ((s.acted() >> p) & 1) {
            throw std::invalid_argument(std::string("Code qubit ") + std::to_string(vertex(p)) + " of code " +
                                        (block_of(p) ? "B" : "A") + " has already been fused, measured or lost.");
        }
    }

    FusionState do_fuse(const FusionState &s, size_t pa, size_t pb, const FusionBasis &basis, char failure, int boost,
                        FusionOutcome outcome, bool flipped) const {
        level(boost);  // refuses a level the decoder does not have
        if (pa >= na || pb < na) throw std::logic_error("A fusion joins a qubit of A with one of B.");
        require_untouched(s, pa);
        require_untouched(s, pb);
        if (flipped && outcome != FusionOutcome::Success) {
            throw std::invalid_argument("Only a successful fusion can be flipped.");
        }
        FusionState t = s;
        const uint64_t bits = (uint64_t(1) << pa) | (uint64_t(1) << pb);
        switch (outcome) {
        case FusionOutcome::Success:
            t.fused_ |= bits;
            t.pairs_.push_back({uint8_t(pa), uint8_t(pb), basis, failure, flipped, uint8_t(boost)});
            break;
        case FusionOutcome::Fail:
            set_single(t, pa, failure == 'P' ? basis.pa : basis.qa);
            set_single(t, pb, failure == 'P' ? basis.pb : basis.qb);
            break;
        case FusionOutcome::Erased:
        case FusionOutcome::Lost: t.lost_ |= bits; break;
        }
        FusionEvent ev;
        ev.action = FusionAction::fuse(vertex(pa), vertex(pb), basis, failure, boost);
        ev.outcome = outcome;
        ev.flipped = flipped;
        t.history_.push_back(ev);
        return t;
    }

    FusionState do_measure(const FusionState &s, size_t p, char pauli, bool arrived) const {
        require_untouched(s, p);
        FusionState t = s;
        if (arrived) {
            set_single(t, p, pauli);
        } else {
            t.lost_ |= uint64_t(1) << p;
        }
        FusionEvent ev;
        ev.action = FusionAction::measure(block_of(p), vertex(p), pauli);
        ev.outcome = arrived ? FusionOutcome::Success : FusionOutcome::Lost;
        t.history_.push_back(ev);
        return t;
    }

    FusionState apply(const FusionState &s, const FusionAction &act, FusionOutcome outcome, bool flipped) const {
        if (act.is_fusion) {
            return do_fuse(s, position(0, act.a), position(1, act.b), act.basis, act.failure, act.boost, outcome,
                           flipped);
        }
        if (outcome != FusionOutcome::Success && outcome != FusionOutcome::Lost) {
            throw std::invalid_argument("A measurement either succeeds or its qubit is lost.");
        }
        return do_measure(s, position(act.block, act.qubit), act.pauli, outcome == FusionOutcome::Success);
    }

    // ----- Policies -----

    FusionAction fuse_action(size_t pa, size_t pb, const Option &o) const {
        return FusionAction::fuse(vertex(pa), vertex(pb), o.basis, o.failure, o.level.boost);
    }

    // The failure basis for a fusion of (a, b) with pairing sigma: the one after which the best plan is best.
    const Option &choose_failure(const FusionState &s, size_t pa, size_t pb, int sigma) const {
        const Option *best = nullptr;
        std::vector<double> best_score;
        for (const Option &o : options) {
            if (o.sigma != sigma || o.level.boost != levels[0].boost) continue;
            const FusionState t = do_fuse(s, pa, pb, o.basis, o.failure, o.level.boost, FusionOutcome::Fail, false);
            std::vector<double> score;
            if (recovered(t, 0) && recovered(t, 1)) {
                score = {0};
            } else {
                const Plan &p = best_plan(t);
                score = {p.found ? 1.0 : 2.0};
                if (p.found) score.insert(score.end(), p.score.begin(), p.score.end());
            }
            if (!best || score < best_score) {
                best = &o;
                best_score = score;
            }
        }
        if (!best) throw std::logic_error("No failure basis for this pairing.");
        return *best;
    }

    // `o` at the boost level after which the best plan is most likely to work, averaged over the outcomes.
    Option choose_level(const FusionState &s, size_t pa, size_t pb, Option o) const {
        if (levels.size() == 1) return o;
        auto after = [&](FusionOutcome outcome) {
            const FusionState t = do_fuse(s, pa, pb, o.basis, o.failure, o.level.boost, outcome, false);
            if (recovered(t, 0) && recovered(t, 1)) return 1.0;
            const Plan &p = best_plan(t);
            return p.found ? plan_probability(p) : 0.0;
        };
        // What an outcome leaves does not depend on the level.
        const double won = after(FusionOutcome::Success), failed = after(FusionOutcome::Fail),
                     gone = after(FusionOutcome::Lost);
        double best = -1;
        for (const FusionLevel &l : levels) {
            const double t = all_arrive(eta[pa] * eta[pb], l.boost);
            const double v = t * (p_success(l) * won + l.p_fail * failed) + (1 - t + t * p_erase) * gone;
            if (v > best + kTie) {
                best = v;
                o.level = l;
            }
        }
        return o;
    }

    // ----- Flip-aware lookahead (bell_fixed_pair and greedy) -----
    //
    // A plan measures code qubits in given Paulis. Fusing two of them instead, one from each
    // block, with those Paulis as the failure basis costs nothing without loss: a failure reads
    // what the plan wanted, and a success may add a check. The lookahead scores each such
    // fusion, and each measurement, by the value expected after its outcomes, where a state is
    // worth what its best plan reaches when finished with fusions like these.

    // The qubit of block B to fuse with a, among those in `candidates`, or N for none.
    size_t mate(size_t a, uint64_t candidates) const {
        if (method == Method::BellFixedPair) {
            for (const auto &pr : pairs) {
                if (pr.first == a) return (candidates >> pr.second) & 1 ? pr.second : N;
            }
            return N;
        }
        if (a + na < N && ((candidates >> (a + na)) & 1)) return a + na;
        candidates &= block_mask(1);
        return candidates ? size_t(lowest_bit(candidates)) : N;
    }

    // The measurement-only plans from s, without repeats.
    std::vector<std::pair<uint64_t, uint64_t>> measurement_plans(const FusionState &s) const {
        std::vector<std::pair<uint64_t, uint64_t>> out;
        for_each_plan(s, nullptr, KeyHash()(key_of(s)), [&](const Plan &p) {
            const std::pair<uint64_t, uint64_t> v{p.px, p.pz};
            if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
        });
        return out;
    }

    // At the lowest boost level: a failure is harmless there, while a lost ancilla is not.
    const Option *option_failing_in(char fa, char fb) const {
        for (const Option &o : options) {
            if (o.fa == fa && o.fb == fb) return &o;
        }
        return nullptr;
    }

    // The value of finishing plan (px, pz) if every code qubit arrives, fusing up to `fusions` pairs of its qubits.
    double finish_value(FusionState s, uint64_t px, uint64_t pz, int fusions) const {
        while (true) {
            const uint64_t pending = (px | pz) & ~s.acted();
            if (!pending) return recovered(s, 0) && recovered(s, 1) ? flip_value(s) : 0;
            const size_t i = size_t(lowest_bit(pending));
            const size_t j = i < na && fusions > 0 ? mate(i, pending) : N;
            const Option *o = j < N ? option_failing_in(letter_at(px, pz, i), letter_at(px, pz, j)) : nullptr;
            if (o) {
                FusionState won = do_fuse(s, i, j, o->basis, o->failure, o->level.boost, FusionOutcome::Success, false);
                FusionState failed = do_fuse(s, i, j, o->basis, o->failure, o->level.boost, FusionOutcome::Fail, false);
                won.history_.clear();
                failed.history_.clear();
                return ancillas_arrive(eta[i] * eta[j], o->level.boost) *
                       (p_success(o->level) * finish_value(std::move(won), px, pz, fusions - 1) +
                        o->level.p_fail * finish_value(std::move(failed), px, pz, fusions - 1));
            }
            set_single(s, i, letter_at(px, pz, i));
        }
    }

    double estimate(const FusionState &state) const {
        if (recovered(state, 0) && recovered(state, 1)) return flip_value(state);
        if (state.pairs_.empty()) return 0;
        const Key key = key_of(state, true);
        auto it = estimate_cache.find(key);
        if (it != estimate_cache.end()) return it->second;
        if (estimate_cache.size() >= kCacheLimit) estimate_cache.clear();
        FusionState s = state;
        s.history_.clear();
        double best = 0;
        for (const auto &[px, pz] : measurement_plans(s)) {
            double arrive = 1;
            for (uint64_t m = px | pz; m; m &= m - 1) arrive *= eta[size_t(lowest_bit(m))];
            if (arrive <= best) continue;
            best = std::max(best, arrive * finish_value(s, px, pz, kMaxLookaheadFusions));
            best = std::max(best, arrive * finish_value(s, px, pz, 0));
        }
        estimate_cache.emplace(key, best);
        return best;
    }

    double lookahead(const FusionState &s, const FusionAction &act) const {
        auto after = [&](FusionOutcome o) { return estimate(apply(s, act, o, false)); };
        if (!act.is_fusion) {
            const double t = eta[position(act.block, act.qubit)];
            return t * after(FusionOutcome::Success) + (t < 1 ? (1 - t) * after(FusionOutcome::Lost) : 0);
        }
        const FusionLevel &l = level(act.boost);
        const double t = all_arrive(eta[position(0, act.a)] * eta[position(1, act.b)], l.boost);
        const double gone = 1 - t + t * p_erase;
        return t * p_success(l) * after(FusionOutcome::Success) + t * l.p_fail * after(FusionOutcome::Fail) +
               (gone > 0 ? gone * after(FusionOutcome::Lost) : 0);
    }

    /* The flip-aware choice, given what the loss-driven policy would do (`usual`; nothing once
    both parities are known, where the choice is between stopping and adding checks). */
    std::optional<FusionAction> next_with_checks(FusionState s, const std::optional<FusionAction> &usual) const {
        s.history_.clear();
        const uint64_t untouched = all() & ~s.acted();
        std::optional<FusionAction> best = usual;
        double best_value = usual ? lookahead(s, *usual) : flip_value(s);
        bool best_fuses = !usual || usual->is_fusion;
        auto consider = [&](const FusionAction &act) {
            const double v = lookahead(s, act);
            // On a tie, fuse: the lookahead does not see every check a fusion can lead to.
            if (v > best_value + kGain || (act.is_fusion && !best_fuses && v > best_value - kGain)) {
                best = act;
                best_value = std::max(best_value, v);
                best_fuses = act.is_fusion;
            }
        };
        if (usual) {
            for (const auto &[px, pz] : measurement_plans(s)) {
                for (uint64_t m = px | pz; m; m &= m - 1) {
                    const size_t p = size_t(lowest_bit(m));
                    consider(FusionAction::measure(block_of(p), vertex(p), letter_at(px, pz, p)));
                }
            }
        }
        for (uint64_t ma = untouched & block_mask(0); ma; ma &= ma - 1) {
            const size_t a = size_t(lowest_bit(ma)), b = mate(a, untouched);
            if (b == N) continue;
            for (const Option &o : options) consider(fuse_action(a, b, o));
        }
        return best;
    }

    std::optional<FusionAction> next_action(const FusionState &s) const {
        const bool known = recovered(s, 0) && recovered(s, 1);
        if (known && !flip_aware()) return std::nullopt;
        if (method == Method::Transversal) {
            const uint64_t untouched = all() & ~s.acted();
            for (size_t i = 0; i < pairs.size(); i++) {
                const auto &pr = pairs[i];
                if (((untouched >> pr.first) & 1) && ((untouched >> pr.second) & 1)) {
                    return fuse_action(pr.first, pr.second, options[size_t(transversal_choice[i])]);
                }
            }
            return std::nullopt;
        }
        if (!known && !possible(s)) return std::nullopt;
        if (method == Method::Optimal) {
            const OptNode &node = optimal(s);
            if (!node.has_action || node.value <= 0) return std::nullopt;
            return node.action;
        }
        const std::optional<FusionAction> usual = known ? std::nullopt : next_by_plan(s);
        if (!flip_aware() || s.pairs_.empty() || (!known && !usual)) return usual;
        return next_with_checks(s, usual);
    }

    // The loss-driven choice of bell_fixed_pair and greedy.
    std::optional<FusionAction> next_by_plan(const FusionState &s) const {
        const Plan &plan = best_plan(s);
        if (!plan.found) return std::nullopt;
        if (plan.extra) {
            const Option &o = choose_failure(s, plan.e.a, plan.e.b, plan.e.sigma);
            return fuse_action(plan.e.a, plan.e.b, choose_level(s, plan.e.a, plan.e.b, o));
        }
        if (!plan.pending) return std::nullopt;  // cannot happen: a plan with nothing left is a success
        size_t q = size_t(lowest_bit(plan.pending));
        if (method == Method::Greedy) {
            for (uint64_t m = plan.pending; m; m &= m - 1) {
                const size_t p = size_t(lowest_bit(m));
                if (eta[p] < eta[q]) q = p;
            }
        }
        return FusionAction::measure(block_of(q), vertex(q), letter_at(plan.px, plan.pz, q));
    }

    // ----- Optimal policy -----

    const OptNode &optimal(const FusionState &s) const {
        const Key key = key_of(s, flip_aware());
        auto it = opt_cache.find(key);
        if (it != opt_cache.end()) return it->second;
        OptNode node;
        const bool known = recovered(s, 0) && recovered(s, 1);
        if (known) node.value = flip_aware() ? flip_value(s) : 1;
        if (known ? flip_aware() : possible(s)) {
            const uint64_t untouched = all() & ~s.acted();
            for (uint64_t m = untouched; m; m &= m - 1) {
                const size_t p = size_t(lowest_bit(m));
                for (char pauli : {'X', 'Y', 'Z'}) {
                    const double v = eta[p] * optimal(do_measure(s, p, pauli, true)).value +
                                     (1 - eta[p]) * optimal(do_measure(s, p, pauli, false)).value;
                    if (v > node.value + kTie) {
                        node.value = v;
                        node.has_action = true;
                        node.action = FusionAction::measure(block_of(p), vertex(p), pauli);
                    }
                }
            }
            for (uint64_t ma = untouched & block_mask(0); ma; ma &= ma - 1) {
                for (uint64_t mb = untouched & block_mask(1); mb; mb &= mb - 1) {
                    const size_t a = size_t(lowest_bit(ma)), b = size_t(lowest_bit(mb));
                    const double gone = optimal(do_fuse(s, a, b, options[0].basis, options[0].failure,
                                                        options[0].level.boost, FusionOutcome::Lost, false))
                                            .value;
                    for (const Option &o : options) {
                        auto after = [&](FusionOutcome outcome) {
                            return optimal(do_fuse(s, a, b, o.basis, o.failure, o.level.boost, outcome, false)).value;
                        };
                        const double t = all_arrive(eta[a] * eta[b], o.level.boost);
                        const double v = (1 - t + t * p_erase) * gone +
                                         t * o.level.p_fail * after(FusionOutcome::Fail) +
                                         t * p_success(o.level) * after(FusionOutcome::Success);
                        if (v > node.value + kTie) {
                            node.value = v;
                            node.has_action = true;
                            node.action = fuse_action(a, b, o);
                        }
                    }
                }
            }
        }
        return opt_cache.emplace(key, node).first->second;
    }

    // ----- Transversal: failure bases by exhaustive search -----

    void choose_transversal() {
        const size_t m = pairs.size(), k = options.size();
        if (m == 0) throw std::invalid_argument("Transversal fusion needs at least one pair.");
        double work = 1;
        for (size_t i = 0; i < m; i++) work *= double(k) * 3;
        if (work > kMaxTransversalWork) {
            throw std::invalid_argument("The transversal search over " + std::to_string(k) + "^" + std::to_string(m) +
                                        " failure-basis choices is too large; pass fewer bases or pairs.");
        }
        // Per pair, a status: 0 gone, 1 + j success with pairing j (or, when flip-aware, with option j),
        // 1 + J + o failure with option o.
        const size_t J = flip_aware() ? k : sigmas.size();
        const size_t S = 1 + J + k;
        std::vector<size_t> success_status(k), fail_status(k);
        for (size_t o = 0; o < k; o++) {
            const size_t j = size_t(std::find(sigmas.begin(), sigmas.end(), options[o].sigma) - sigmas.begin());
            success_status[o] = 1 + (flip_aware() ? o : j);
            fail_status[o] = 1 + J + o;
        }
        size_t table_size = 1;
        for (size_t i = 0; i < m; i++) table_size *= S;
        std::vector<double> table(table_size);
        std::vector<size_t> digit(m, 0);
        for (size_t idx = 0; idx < table_size; idx++) {
            FusionState s;
            for (size_t i = 0; i < m; i++) {
                const size_t pa = pairs[i].first, pb = pairs[i].second, d = digit[i];
                const uint64_t bits = (uint64_t(1) << pa) | (uint64_t(1) << pb);
                if (d == 0) {
                    s.lost_ |= bits;
                } else if (d <= J) {
                    s.fused_ |= bits;
                    if (flip_aware()) {
                        s.pairs_.push_back(
                            {uint8_t(pa), uint8_t(pb), options[d - 1].basis, options[d - 1].failure, false,
                             uint8_t(options[d - 1].level.boost)});
                    } else {
                        s.pairs_.push_back({uint8_t(pa), uint8_t(pb), sigma_basis[d - 1], 'P', false,
                                            uint8_t(levels[0].boost)});
                    }
                } else {
                    const Option &o = options[d - 1 - J];
                    set_single(s, pa, o.fa);
                    set_single(s, pb, o.fb);
                }
            }
            const bool known = recovered(s, 0) && recovered(s, 1);
            table[idx] = !known ? 0 : flip_aware() ? flip_value(s) : 1;
            for (size_t i = m; i-- > 0;) {  // the first pair is the most significant digit
                if (++digit[i] < S) break;
                digit[i] = 0;
            }
        }
        std::vector<double> arrive(m * k);  // per pair and option, that every photon arrives
        for (size_t i = 0; i < m; i++) {
            for (size_t o = 0; o < k; o++) {
                arrive[i * k + o] = all_arrive(eta[pairs[i].first] * eta[pairs[i].second], options[o].level.boost);
            }
        }
        std::vector<size_t> choice(m, 0), best_choice(m, 0);
        double best = -1;
        std::function<double(size_t, size_t, double)> walk = [&](size_t i, size_t idx, double prob) -> double {
            if (prob == 0) return 0;
            if (i == m) return prob * table[idx];
            const size_t o = choice[i];
            const FusionLevel &l = options[o].level;
            const double t = arrive[i * k + o];
            return walk(i + 1, idx * S, prob * (1 - t + t * p_erase)) +
                   walk(i + 1, idx * S + fail_status[o], prob * (t * l.p_fail)) +
                   walk(i + 1, idx * S + success_status[o], prob * (t * p_success(l)));
        };
        while (true) {
            const double p = walk(0, 0, 1.0);
            if (p > best + kTie) {
                best = p;
                best_choice = choice;
            }
            size_t i = m;
            while (i-- > 0) {
                if (++choice[i] < k) break;
                choice[i] = 0;
            }
            if (i == size_t(-1)) break;
        }
        transversal_choice.assign(best_choice.begin(), best_choice.end());
    }

    // ----- Exact probabilities -----

    FusionDecoder::Probabilities evaluate(const FusionState &s, const std::vector<double> &tr,
                                          std::unordered_map<Key, FusionDecoder::Probabilities, KeyHash> &memo) const {
        const Key key = key_of(s, can_flip());
        auto it = memo.find(key);
        if (it != memo.end()) return it->second;
        FusionDecoder::Probabilities r;
        const std::optional<FusionAction> act = next_action(s);
        if (!act) {
            r.xx = recovered(s, 0);
            r.zz = recovered(s, 1);
            if (r.xx && r.zz) {
                r.success = 1;
                const FlipOdds o = flip_odds(s);
                r.correct = o.correct;
                r.wrong = o.wrong;
            }
        } else {
            auto add = [&](double w, const FusionDecoder::Probabilities &c) {
                if (w == 0) return;
                r.success += w * c.success;
                r.correct += w * c.correct;
                r.wrong += w * c.wrong;
                r.xx += w * c.xx;
                r.zz += w * c.zz;
            };
            if (act->is_fusion) {
                const size_t a = position(0, act->a), b = position(1, act->b);
                const FusionLevel &l = level(act->boost);
                const double t = all_arrive(tr[a] * tr[b], l.boost);
                add(1 - t + t * p_erase,
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, l.boost, FusionOutcome::Lost, false), tr, memo));
                add(t * l.p_fail,
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, l.boost, FusionOutcome::Fail, false), tr, memo));
                add(t * p_success(l),
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, l.boost, FusionOutcome::Success, false), tr, memo));
            } else {
                const size_t p = position(act->block, act->qubit);
                add(tr[p], evaluate(do_measure(s, p, act->pauli, true), tr, memo));
                add(1 - tr[p], evaluate(do_measure(s, p, act->pauli, false), tr, memo));
            }
        }
        return memo.emplace(key, r).first->second;
    }
};

// ----- FusionState -----

namespace {
const FusionModel &model(const std::shared_ptr<const FusionModel> &m) {
    if (!m) throw std::logic_error("This FusionState does not belong to a decoder; use FusionDecoder.initial_state().");
    return *m;
}
} // namespace

bool FusionState::success() const { return xx_recovered() && zz_recovered(); }
bool FusionState::xx_recovered() const { return model(m_).recovered(*this, 0); }
bool FusionState::zz_recovered() const { return model(m_).recovered(*this, 1); }
bool FusionState::possible() const { return model(m_).possible(*this); }
bool FusionState::terminal() const {
    const FusionModel &m = model(m_);
    // More fusions and measurements after success can still add checks.
    if (success()) return !m.flip_aware() || !(m.all() & ~acted());
    return !possible();
}

FusionState::Key FusionState::key() const {
    Key k{lost_, sx_, sz_, {}};
    const bool flips = m_ && m_->can_flip();
    for (const Pair &p : pairs_) {
        const char failure = p.failure == 'P' ? p.basis.pa : p.basis.qa;
        k.pairs.push_back(
            {int(p.a), int(p.b), FusionModel::sigma_of(p.basis), pauli_index(failure), int(p.flipped),
             flips ? int(p.boost) : 0});
    }
    std::sort(k.pairs.begin(), k.pairs.end());
    return k;
}

FusionState FusionState::fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure,
                              FusionOutcome outcome, bool flipped, std::optional<int> boost) const {
    const FusionModel &m = model(m_);
    if (failure != 'P' && failure != 'Q') throw std::invalid_argument("The failure basis is 'P' or 'Q'.");
    return m.do_fuse(*this, m.position(0, a), m.position(1, b), basis, failure,
                     boost ? *boost : m.levels[0].boost, outcome, flipped);
}

FusionState FusionState::measure(int block, VertexIndex qubit, char pauli, bool arrived) const {
    const FusionModel &m = model(m_);
    if (block != 0 && block != 1) throw std::invalid_argument("The block is 0 (code A) or 1 (code B).");
    if (!is_pauli(pauli)) throw std::invalid_argument("A measurement basis is X, Y or Z.");
    return m.do_measure(*this, m.position(block, qubit), pauli, arrived);
}

FusionState FusionState::apply(const FusionAction &action, FusionOutcome outcome, bool flipped) const {
    return model(m_).apply(*this, action, outcome, flipped);
}

std::vector<FusionAction> FusionState::actions() const {
    const FusionModel &m = model(m_);
    std::vector<FusionAction> out;
    if (terminal()) return out;
    const uint64_t untouched = m.all() & ~acted();
    for (uint64_t q = untouched; q; q &= q - 1) {
        const size_t p = size_t(lowest_bit(q));
        for (char pauli : {'X', 'Y', 'Z'}) out.push_back(FusionAction::measure(m.block_of(p), m.vertex(p), pauli));
    }
    for (uint64_t ma = untouched & m.block_mask(0); ma; ma &= ma - 1) {
        for (uint64_t mb = untouched & m.block_mask(1); mb; mb &= mb - 1) {
            for (const FusionModel::Option &o : m.options) {
                out.push_back(m.fuse_action(size_t(lowest_bit(ma)), size_t(lowest_bit(mb)), o));
            }
        }
    }
    return out;
}

std::vector<std::pair<int, VertexIndex>> FusionState::lost() const {
    const FusionModel &m = model(m_);
    std::vector<std::pair<int, VertexIndex>> out;
    for (uint64_t q = lost_; q; q &= q - 1) {
        const size_t p = size_t(lowest_bit(q));
        out.push_back({m.block_of(p), m.vertex(p)});
    }
    return out;
}

namespace {
void require_success(const FusionState &s) {
    if (!s.success()) throw std::invalid_argument("The logical fusion has not succeeded.");
}

std::string signed_letters(const PauliRow &row, size_t n) {
    std::string s = (row.phase & 3) == 2 ? "-" : "+";
    for (size_t p = 0; p < n; p++) s += row.letter(p);
    return s;
}

const char *measure_gate(char p) { return p == 'X' ? "MX" : p == 'Y' ? "MY" : "M"; }
} // namespace

Circuit FusionState::circuit(std::optional<uint64_t> offset_b) const {
    const FusionModel &m = model(m_);
    const uint64_t off = offset_b ? *offset_b : uint64_t(m.code_a.graph_register().vertices.size());
    Circuit c;
    for (const FusionEvent &ev : history_) {
        const FusionAction &a = ev.action;
        if (a.is_fusion) {
            const uint64_t qa = a.a, qb = off + a.b;
            if (ev.outcome == FusionOutcome::Success) {
                c.append("MPP",
                         {GateTarget::pauli_target(a.basis.pa, qa), GateTarget::combiner(),
                          GateTarget::pauli_target(a.basis.pb, qb), GateTarget::pauli_target(a.basis.qa, qa),
                          GateTarget::combiner(), GateTarget::pauli_target(a.basis.qb, qb)},
                         {});
            } else if (ev.outcome == FusionOutcome::Fail) {
                const std::string f = a.failure_paulis();
                c.append(measure_gate(f[0]), {GateTarget::qubit(qa)}, {});
                c.append(measure_gate(f[1]), {GateTarget::qubit(qb)}, {});
            }
        } else if (ev.outcome == FusionOutcome::Success) {
            const uint64_t q = a.block ? off + a.qubit : uint64_t(a.qubit);
            c.append(measure_gate(a.pauli), {GateTarget::qubit(q)}, {});
        }
    }
    return c;
}

std::pair<int, int> FusionState::logical_outcomes(const std::vector<int> &results) const {
    const FusionModel &m = model(m_);
    require_success(*this);
    const FusionModel::FlipModel f = m.flip_model(*this);
    const unsigned correction = FusionModel::readout(f, m.measured_syndrome(*this, f, results)).correction;
    int bits[2];
    for (int w = 0; w < 2; w++) {
        bits[w] = m.read_operator(*this, m.ops[w].row(*m.solution(*this, w)), results) ^ int((correction >> w) & 1);
    }
    return {bits[0], bits[1]};
}

double FusionState::confidence() const {
    const FusionModel &m = model(m_);
    require_success(*this);
    const FusionModel::FlipModel f = m.flip_model(*this);
    return FusionModel::readout(f, FusionModel::true_syndrome(*this, f)).confidence;
}

double FusionState::confidence(const std::vector<int> &results) const {
    const FusionModel &m = model(m_);
    require_success(*this);
    const FusionModel::FlipModel f = m.flip_model(*this);
    return FusionModel::readout(f, m.measured_syndrome(*this, f, results)).confidence;
}

bool FusionState::accepted() const {
    return success() && (!model(m_).flip_aware() || model(m_).accept(confidence()));
}

std::vector<std::string> FusionState::checks() const {
    const FusionModel &m = model(m_);
    require_success(*this);
    std::vector<std::string> out;
    for (uint64_t c : m.flip_model(*this).checks) out.push_back(signed_letters(m.stabilizers.row(c), m.N));
    return out;
}

std::pair<std::string, std::string> FusionState::logical_operators() const {
    const FusionModel &m = model(m_);
    require_success(*this);
    std::string out[2];
    for (int w = 0; w < 2; w++) out[w] = signed_letters(m.ops[w].row(*m.solution(*this, w)), m.N);
    return {out[0], out[1]};
}

bool FusionState::logical_error() const {
    const FusionModel &m = model(m_);
    require_success(*this);
    if (std::none_of(pairs_.begin(), pairs_.end(), [](const Pair &p) { return p.flipped; })) return false;
    const FusionModel::FlipModel f = m.flip_model(*this);
    unsigned logical = 0;
    const size_t syndrome = FusionModel::true_syndrome(*this, f, &logical);
    return FusionModel::readout(f, syndrome).correction != logical;
}

std::string FusionState::str() const {
    std::string s = "FusionState(";
    for (size_t i = 0; i < history_.size(); i++) {
        const FusionEvent &ev = history_[i];
        if (i) s += ", ";
        s += ev.action.str() + ": " + outcome_name(ev.outcome) + (ev.flipped ? " (flipped)" : "");
    }
    if (m_) s += std::string(history_.empty() ? "" : "; ") + "success=" + (success() ? "True" : "False");
    return s + ")";
}

// ----- FusionDecoder -----

FusionDecoder::FusionDecoder(const GraphCode &code_a, const GraphCode &code_b, std::vector<FusionLevel> levels,
                             double p_erase, const std::vector<double> &transmission, const std::string &method,
                             const std::vector<std::string> &bases,
                             const std::vector<std::pair<VertexIndex, VertexIndex>> &pairs, double flip_weight,
                             std::optional<double> ancilla_transmission) {
    if (!(flip_weight >= 0) || flip_weight > 1e12) {
        throw std::invalid_argument("flip_weight must be a number from 0 to 1e12.");
    }
    if (code_a.k() != 1 || code_b.k() != 1) {
        throw std::invalid_argument("Fusion decoding needs codes with one logical qubit each.");
    }
    auto m = std::make_shared<FusionModel>(code_a, code_b);
    m->na = code_a.n();
    m->nb = code_b.n();
    m->N = m->na + m->nb;
    if (m->N > kMaxPositions) {
        throw std::invalid_argument("The two codes have " + std::to_string(m->N) + " code qubits; at most " +
                                    std::to_string(kMaxPositions) + " are supported.");
    }
    if (levels.empty()) throw std::invalid_argument("boost needs at least one level.");
    std::sort(levels.begin(), levels.end(),
              [](const FusionLevel &a, const FusionLevel &b) { return a.boost < b.boost; });
    for (size_t i = 0; i < levels.size(); i++) {
        const FusionLevel &l = levels[i];
        if (l.boost < 0 || l.boost > kMaxBoost) {
            throw std::invalid_argument("boost must be from 0 to " + std::to_string(kMaxBoost) + ".");
        }
        if (i && l.boost == levels[i - 1].boost) throw std::invalid_argument("A boost level appears twice.");
        for (double p : {l.p_fail, p_erase, l.p_flip}) {
            if (!(p >= 0 && p <= 1)) throw std::invalid_argument("p_fail, p_erase and p_flip must be in [0, 1].");
        }
        if (l.p_fail + p_erase + l.p_flip > 1 + 1e-12) {
            throw std::invalid_argument("p_fail + p_erase + p_flip must be at most 1.");
        }
    }
    if (ancilla_transmission && !(*ancilla_transmission >= 0 && *ancilla_transmission <= 1)) {
        throw std::invalid_argument("ancilla_transmission must be in [0, 1].");
    }
    m->levels = std::move(levels);
    m->ancilla_eta = ancilla_transmission;
    m->p_erase = p_erase;
    m->flip_weight = flip_weight;
    if (!transmission.empty() && transmission.size() != m->N) {
        throw std::invalid_argument("Expected one transmission per code qubit of both codes (" + std::to_string(m->N) +
                                    "), got " + std::to_string(transmission.size()) + ".");
    }
    for (double t : transmission) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
    m->eta_given = transmission;
    m->eta = transmission.empty() ? std::vector<double>(m->N, 1.0) : transmission;
    m->method_name = method;
    if (method == "bell_fixed_pair") {
        m->method = FusionModel::Method::BellFixedPair;
    } else if (method == "greedy") {
        m->method = FusionModel::Method::Greedy;
    } else if (method == "transversal") {
        m->method = FusionModel::Method::Transversal;
    } else if (method == "optimal") {
        m->method = FusionModel::Method::Optimal;
        if (m->N > kMaxOptimalPositions) {
            throw std::invalid_argument("method 'optimal' takes at most " + std::to_string(kMaxOptimalPositions) +
                                        " code qubits in the two codes together, got " + std::to_string(m->N) + ".");
        }
    } else {
        throw std::invalid_argument("Unknown method '" + method +
                                    "'; expected 'bell_fixed_pair', 'greedy', 'transversal' or 'optimal'.");
    }
    const bool fixed_pairs =
        m->method == FusionModel::Method::BellFixedPair || m->method == FusionModel::Method::Transversal;

    // Bases and failure options, one option per distinct (pairing, failure Paulis) and boost level.
    if (bases.empty()) {
        m->bases = fixed_pairs ? std::vector<FusionBasis>{FusionBasis::parse("XX/ZZ"), FusionBasis::parse("YY/XX")}
                               : FusionBasis::all();
    } else {
        for (const std::string &b : bases) m->bases.push_back(FusionBasis::parse(b));
    }
    for (const FusionBasis &b : m->bases) {
        for (char failure : {'P', 'Q'}) {
            FusionModel::Option o{b, failure, FusionModel::sigma_of(b), failure == 'P' ? b.pa : b.qa,
                                  failure == 'P' ? b.pb : b.qb, m->levels[0]};
            const bool seen = std::any_of(m->options.begin(), m->options.end(), [&](const FusionModel::Option &x) {
                return x.sigma == o.sigma && x.fa == o.fa;
            });
            for (const FusionLevel &l : m->levels) {
                if (seen) break;
                o.level = l;
                m->options.push_back(o);
            }
            if (std::find(m->sigmas.begin(), m->sigmas.end(), o.sigma) == m->sigmas.end()) {
                m->sigmas.push_back(o.sigma);
                m->sigma_basis.push_back(b);
            }
        }
    }

    // Pairs.
    if (pairs.empty()) {
        if (fixed_pairs) {
            if (m->na != m->nb) {
                throw std::invalid_argument("Method '" + method +
                                            "' pairs the i-th code qubits of the two codes, which needs codes of the "
                                            "same size; pass pairs.");
            }
            for (size_t i = 0; i < m->na; i++) m->pairs.push_back({i, m->na + i});
        }
    } else {
        uint64_t used = 0;
        for (const auto &pr : pairs) {
            const size_t a = m->position(0, pr.first), b = m->position(1, pr.second);
            const uint64_t bits = (uint64_t(1) << a) | (uint64_t(1) << b);
            if (used & bits) throw std::invalid_argument("A code qubit appears in two pairs.");
            used |= bits;
            m->pairs.push_back({a, b});
        }
    }

    // Linear algebra over both blocks.
    const size_t N = m->N;
    auto embed = [&](const std::string &s, size_t n, size_t offset) {
        const PauliRow r = parse_row(s, n);
        PauliRow out(N);
        for (size_t q = 0; q < n; q++) {
            if (r.letter(q) != 'I') out.set(offset + q, r.letter(q));
        }
        out.phase = r.phase;
        return out;
    };
    PauliRow xx = embed(code_a.logical_x()[0], m->na, 0), zz = embed(code_a.logical_z()[0], m->na, 0);
    xx.multiply_by(embed(code_b.logical_x()[0], m->nb, m->na));
    zz.multiply_by(embed(code_b.logical_z()[0], m->nb, m->na));
    std::vector<PauliRow> gens;
    for (const std::string &s : code_a.stabilizers()) gens.push_back(embed(s, m->na, 0));
    for (const std::string &s : code_b.stabilizers()) gens.push_back(embed(s, m->nb, m->na));
    m->ops[0] = PauliCoset(xx, gens, N);
    m->ops[1] = PauliCoset(zz, gens, N);
    m->stabilizers = PauliCoset(PauliRow(N), gens, N);
    m->num_stabilizers = gens.size();
    if (m->method == FusionModel::Method::Transversal) m->choose_transversal();
    m_ = m;
}

const GraphCode &FusionDecoder::code_a() const { return m_->code_a; }
const GraphCode &FusionDecoder::code_b() const { return m_->code_b; }
const std::vector<FusionLevel> &FusionDecoder::levels() const { return m_->levels; }
double FusionDecoder::p_erase() const { return m_->p_erase; }
std::optional<double> FusionDecoder::ancilla_transmission() const { return m_->ancilla_eta; }
double FusionDecoder::flip_weight() const { return m_->flip_weight; }
const std::string &FusionDecoder::method() const { return m_->method_name; }
const std::vector<double> &FusionDecoder::transmission() const { return m_->eta_given; }

std::vector<std::string> FusionDecoder::bases() const {
    std::vector<std::string> out;
    for (const FusionBasis &b : m_->bases) out.push_back(b.name());
    return out;
}

std::vector<std::pair<VertexIndex, VertexIndex>> FusionDecoder::pairs() const {
    std::vector<std::pair<VertexIndex, VertexIndex>> out;
    for (const auto &pr : m_->pairs) out.push_back({m_->vertex(pr.first), m_->vertex(pr.second)});
    return out;
}

std::vector<FusionAction> FusionDecoder::transversal_fusions() const {
    std::vector<FusionAction> out;
    for (size_t i = 0; i < m_->transversal_choice.size(); i++) {
        out.push_back(m_->fuse_action(m_->pairs[i].first, m_->pairs[i].second,
                                      m_->options[size_t(m_->transversal_choice[i])]));
    }
    return out;
}

FusionState FusionDecoder::initial_state() const {
    FusionState s;
    s.m_ = m_;
    return s;
}

std::optional<FusionAction> FusionDecoder::next_action(const FusionState &state) const {
    if (state.m_ != m_) throw std::invalid_argument("This state belongs to another decoder.");
    return m_->next_action(state);
}

namespace {
void check_transmission(const std::vector<double> &tr, size_t N) {
    if (tr.size() != N) {
        throw std::invalid_argument("Expected one transmission per code qubit of both codes (" + std::to_string(N) +
                                    "), got " + std::to_string(tr.size()) + ".");
    }
    for (double t : tr) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
}
} // namespace

std::vector<std::pair<double, FusionState>> FusionDecoder::branches(const FusionState &state,
                                                                    const FusionAction &action,
                                                                    const std::vector<double> &transmission) const {
    if (state.m_ != m_) throw std::invalid_argument("This state belongs to another decoder.");
    check_transmission(transmission, m_->N);
    std::vector<std::pair<double, FusionState>> out;
    auto add = [&](double p, FusionOutcome outcome, bool flipped) {
        if (p > 0) out.emplace_back(p, state.apply(action, outcome, flipped));
    };
    if (!action.is_fusion) {
        const double t = transmission[m_->position(action.block, action.qubit)];
        add(t, FusionOutcome::Success, false);
        add(1 - t, FusionOutcome::Lost, false);
        return out;
    }
    const double t = transmission[m_->position(0, action.a)] * transmission[m_->position(1, action.b)];
    const FusionLevel &l = m_->level(action.boost);
    const double all = m_->all_arrive(t, l.boost);
    const double bad = l.p_fail + m_->p_erase + l.p_flip;
    // The constructor lets the sum of the rates be 1 up to rounding.
    if (bad < 1 - 1e-12) add(all * (1 - bad), FusionOutcome::Success, false);
    add(all * l.p_flip, FusionOutcome::Success, true);
    add(all * l.p_fail, FusionOutcome::Fail, false);
    add(t - all + all * m_->p_erase, FusionOutcome::Erased, false);
    add(1 - t, FusionOutcome::Lost, false);
    return out;
}

FusionState FusionDecoder::sample(const std::vector<double> &transmission, uint64_t seed) const {
    check_transmission(transmission, m_->N);
    const FusionModel &m = *m_;
    uint64_t rng = seed;
    FusionState s = initial_state();
    while (true) {
        const std::optional<FusionAction> act = m.next_action(s);
        if (!act) break;
        if (act->is_fusion) {
            const size_t a = m.position(0, act->a), b = m.position(1, act->b);
            const double t = transmission[a] * transmission[b];
            const FusionLevel &l = m.level(act->boost);
            const double c1 = l.p_fail, c2 = c1 + m.p_erase, c3 = c2 + l.p_flip;
            FusionOutcome o = FusionOutcome::Success;
            bool flipped = false;
            if (!(uniform(rng) < t)) {
                o = FusionOutcome::Lost;
            } else if (l.boost > 0 && !(uniform(rng) < m.ancillas_arrive(t, l.boost))) {
                o = FusionOutcome::Erased;
            } else {
                const double u = uniform(rng);
                if (u < c1) {
                    o = FusionOutcome::Fail;
                } else if (u < c2) {
                    o = FusionOutcome::Erased;
                } else if (u < c3) {
                    flipped = true;
                }
            }
            s = m.do_fuse(s, a, b, act->basis, act->failure, l.boost, o, flipped);
        } else {
            const size_t p = m.position(act->block, act->qubit);
            s = m.do_measure(s, p, act->pauli, uniform(rng) < transmission[p]);
        }
    }
    return s;
}

uint64_t FusionDecoder::shot_seed(uint64_t seed, uint64_t shot) { return LossDecoder::shot_seed(seed, shot); }

std::vector<uint8_t> FusionDecoder::sample_shots(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                                 uint64_t first_shot) const {
    check_transmission(transmission, m_->N);
    std::vector<uint8_t> out(shots);
    for (size_t i = 0; i < shots; i++) {
        const FusionState s = sample(transmission, shot_seed(seed, first_shot + i));
        out[i] = !s.success() ? 0 : !s.accepted() ? 3 : s.logical_error() ? 2 : 1;
    }
    return out;
}

FusionDecoder::Probabilities FusionDecoder::probabilities(const std::vector<double> &transmission) const {
    check_transmission(transmission, m_->N);
    std::unordered_map<FusionModel::Key, Probabilities, FusionModel::KeyHash> memo;
    return m_->evaluate(initial_state(), transmission, memo);
}

} // namespace graphsim
