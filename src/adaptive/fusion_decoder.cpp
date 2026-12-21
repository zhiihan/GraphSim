// fusion_decoder.cpp
//
// Loss-tolerant logical fusion of two graph codes. See fusion_decoder.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/fusion_decoder.h"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <unordered_map>

#include "adaptive/gf2.h"
#include "adaptive/loss_decoder.h"

namespace graphsim {

namespace {

using gf2::letter_at;
using gf2::lowest_bit;
using gf2::popcount64;
using gf2::splitmix64;
using gf2::Affine;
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
// How many elimination orders the planner tries.
constexpr size_t kOrders = 4;
// The most states a cache keeps before it is cleared.
constexpr size_t kCacheLimit = size_t(1) << 18;
// The most (assignment, outcome) pairs the transversal search walks.
constexpr double kMaxTransversalWork = 4e9;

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

FusionAction FusionAction::fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure) {
    if (failure != 'P' && failure != 'Q') throw std::invalid_argument("The failure basis is 'P' or 'Q'.");
    FusionAction act;
    act.is_fusion = true;
    act.a = a;
    act.b = b;
    act.basis = basis;
    act.failure = failure;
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
               failure_paulis() + ")";
    }
    return std::string("measure(") + (block ? "B" : "A") + " " + std::to_string(qubit) + ", " + pauli + ")";
}

bool FusionAction::operator==(const FusionAction &o) const {
    if (is_fusion != o.is_fusion) return false;
    if (is_fusion) return a == o.a && b == o.b && basis == o.basis && failure == o.failure;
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
            uint64_t state = k.lost;
            uint64_t h = splitmix64(state);
            for (uint64_t v : {k.single, k.sx, k.sz, k.fused}) {
                state ^= v;
                h ^= splitmix64(state);
            }
            for (char c : k.pairs) {
                state ^= uint64_t(uint8_t(c));
                h ^= splitmix64(state);
            }
            return size_t(h);
        }
    };
    struct OptNode {
        double p = 0;
        bool has_action = false;
        FusionAction action;
    };

    GraphCode code_a, code_b;
    size_t na = 0, nb = 0, N = 0;
    double p_fail = 0, p_erase = 0, p_flip = 0;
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

    // rows[0] = X_a X_b, rows[1] = Z_a Z_b, rows[2 + i] = stabilizer generator i, over N positions.
    std::vector<PauliRow> rows;
    uint64_t base_x[2] = {0, 0}, base_z[2] = {0, 0};
    std::vector<uint64_t> gen_x, gen_z;  // per generator: mask over positions
    std::vector<uint64_t> colx, colz;    // per position: mask over generators

    mutable std::unordered_map<Key, Plan, KeyHash> plan_cache;
    mutable std::unordered_map<Key, OptNode, KeyHash> opt_cache;

    FusionModel(const GraphCode &a, const GraphCode &b) : code_a(a), code_b(b) {}

    uint64_t all() const { return N == 64 ? ~uint64_t(0) : (uint64_t(1) << N) - 1; }
    uint64_t block_mask(int block) const {
        const uint64_t a = (uint64_t(1) << na) - 1;
        return block ? all() & ~a : a;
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

    Key key_of(const FusionState &s) const {
        Key k{s.lost_, s.single_, s.sx_, s.sz_, s.fused_, {}};
        std::vector<std::array<uint8_t, 3>> ps;
        for (const FusionState::Pair &p : s.pairs_) ps.push_back({p.a, p.b, uint8_t(sigma_of(p.basis))});
        std::sort(ps.begin(), ps.end());
        for (const auto &p : ps) k.pairs.append(reinterpret_cast<const char *>(p.data()), 3);
        return k;
    }

    // ----- Linear algebra -----

    // Constrain position p of operator w (0: XX, 1: ZZ): 'I', a letter, or lowercase for the identity or that letter.
    bool add_pos(Affine &a, int w, size_t p, char what) const {
        const bool bx = (base_x[w] >> p) & 1, bz = (base_z[w] >> p) & 1;
        const uint64_t cx = colx[p], cz = colz[p];
        switch (what) {
        case 'I': return a.add(cx, bx) && a.add(cz, bz);
        case 'X': return a.add(cx, !bx) && a.add(cz, bz);
        case 'Y': return a.add(cx, !bx) && a.add(cz, !bz);
        case 'Z': return a.add(cx, bx) && a.add(cz, !bz);
        case 'x': return a.add(cz, bz);
        case 'z': return a.add(cx, bx);
        case 'y': return a.add(cx ^ cz, bx != bz);
        }
        throw std::logic_error("Unknown constraint.");
    }

    // The restriction of operator w to (pa, pb) lies in span{P_a P_b, Q_a Q_b}: two equations.
    bool add_pair(Affine &a, int w, size_t pa, size_t pb, const FusionBasis &basis) const {
        const unsigned u1 = pair_vector(basis.pa, basis.pb), u2 = pair_vector(basis.qa, basis.qb);
        int found = 0;
        for (unsigned v = 1; v < 16 && found < 2; v++) {
            if (parity4(v & u1) || parity4(v & u2)) continue;
            uint64_t c = 0;
            bool rhs = false;
            if (v & 1) c ^= colx[pa], rhs ^= (base_x[w] >> pa) & 1;
            if (v & 2) c ^= colz[pa], rhs ^= (base_z[w] >> pa) & 1;
            if (v & 4) c ^= colx[pb], rhs ^= (base_x[w] >> pb) & 1;
            if (v & 8) c ^= colz[pb], rhs ^= (base_z[w] >> pb) & 1;
            if (!a.add(c, rhs)) return false;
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
            if (!add_pos(a, w, p, what)) return false;
        }
        for (const FusionState::Pair &pr : s.pairs_) {
            if (!add_pair(a, w, pr.a, pr.b, pr.basis)) return false;
        }
        if (extra && !add_pair(a, w, extra->a, extra->b, extra->basis)) return false;
        return true;
    }

    void op_bits(int w, uint64_t c, uint64_t &x, uint64_t &z) const {
        x = base_x[w];
        z = base_z[w];
        for (; c; c &= c - 1) {
            const int i = lowest_bit(c);
            x ^= gen_x[size_t(i)];
            z ^= gen_z[size_t(i)];
        }
    }

    PauliRow op_row(int w, uint64_t c) const {
        PauliRow r = rows[size_t(w)];
        for (; c; c &= c - 1) r.multiply_by(rows[size_t(lowest_bit(c)) + 2]);
        return r;
    }

    // Force positions in `order` to the identity where the equations allow it.
    void minimize(Affine &a, int w, const std::vector<size_t> &order) const {
        for (size_t q : order) {
            Affine b = a;
            if (add_pos(b, w, q, 'I')) a = std::move(b);
        }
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

    // Whether the solution of operator w uses the parity of pair `pr` that a flip makes wrong.
    bool uses_flippable(int w, uint64_t c, const FusionState::Pair &pr) const {
        uint64_t x, z;
        op_bits(w, c, x, z);
        const unsigned r = unsigned((x >> pr.a) & 1) | unsigned((z >> pr.a) & 1) << 1 |
                           unsigned((x >> pr.b) & 1) << 2 | unsigned((z >> pr.b) & 1) << 3;
        const unsigned uP = pair_vector(pr.basis.pa, pr.basis.pb), uQ = pair_vector(pr.basis.qa, pr.basis.qb);
        for (unsigned alpha = 0; alpha < 2; alpha++) {
            for (unsigned beta = 0; beta < 2; beta++) {
                if (((alpha ? uP : 0) ^ (beta ? uQ : 0)) == r) return pr.failure == 'P' ? beta : alpha;
            }
        }
        throw std::logic_error("A fused pair's restriction is outside its span.");
    }

    // ----- Planning (bell_fixed_pair and greedy) -----

    std::vector<std::vector<size_t>> orders(uint64_t free, uint64_t seed) const {
        std::vector<size_t> base;
        for (uint64_t m = free; m; m &= m - 1) base.push_back(size_t(lowest_bit(m)));
        std::stable_sort(base.begin(), base.end(), [&](size_t a, size_t b) {
            if (eta[a] != eta[b]) return eta[a] < eta[b];
            return a > b;
        });
        std::vector<std::vector<size_t>> out = {base};
        if (base.size() < 2) return out;
        uint64_t state = seed;
        for (size_t i = 1; i < kOrders; i++) {
            std::vector<size_t> o = base;
            for (size_t j = o.size() - 1; j > 0; j--) std::swap(o[j], o[size_t(splitmix64(state) % (j + 1))]);
            out.push_back(o);
        }
        return out;
    }

    std::vector<double> plan_score(const Plan &p) const {
        const double pending = double(popcount64(p.pending)) + (p.extra ? 1.0 : 0.0);
        const double support = double(popcount64(p.px | p.pz));
        const double e = p.extra ? double(p.e.a * 64 + p.e.b) : -1.0;
        const double sig = p.extra ? double(p.e.sigma) : -1.0;
        // Bell et al. keep to a plan through the qubits already fused while there is one.
        if (method == Method::BellFixedPair) return {p.extra ? 1.0 : 0.0, pending, support, e, sig};
        double prob = 1;
        for (uint64_t m = p.pending; m; m &= m - 1) prob *= eta[size_t(lowest_bit(m))];
        if (p.extra) prob *= eta[p.e.a] * eta[p.e.b] * (1 - p_fail - p_erase);
        return {-prob, pending, support, p.extra ? 1.0 : 0.0, e, sig};
    }

    void plan_with(const FusionState &s, const Extra *extra, uint64_t seed, Plan &best) const {
        uint64_t untouched = all() & ~s.acted();
        if (extra) untouched &= ~((uint64_t(1) << extra->a) | (uint64_t(1) << extra->b));
        {
            Affine a, b;
            if (!constrain(a, 0, s, false, 0, 0, 0, extra) || !constrain(b, 1, s, false, 0, 0, 0, extra)) return;
        }
        for (const std::vector<size_t> &order : orders(untouched, seed)) {
            for (int first = 0; first < 2; first++) {
                const int w1 = first, w2 = 1 - first;
                Affine a1;
                if (!constrain(a1, w1, s, false, 0, 0, 0, extra)) continue;
                minimize(a1, w1, order);
                uint64_t x1, z1;
                op_bits(w1, a1.solution(), x1, z1);
                x1 &= untouched;
                z1 &= untouched;
                Affine a2;
                if (!constrain(a2, w2, s, false, x1, z1, x1 | z1, extra)) continue;
                minimize(a2, w2, order);
                uint64_t x2, z2;
                op_bits(w2, a2.solution(), x2, z2);
                x2 &= untouched;
                z2 &= untouched;
                Plan p;
                p.found = true;
                p.extra = extra != nullptr;
                if (extra) p.e = *extra;
                p.px = x1 | x2;
                p.pz = z1 | z2;
                p.pending = p.px | p.pz;
                p.score = plan_score(p);
                if (!best.found || p.score < best.score) best = p;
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

    FusionState do_fuse(const FusionState &s, size_t pa, size_t pb, const FusionBasis &basis, char failure,
                        FusionOutcome outcome, bool flipped) const {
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
            t.pairs_.push_back({uint8_t(pa), uint8_t(pb), basis, failure, flipped});
            break;
        case FusionOutcome::Fail:
            set_single(t, pa, failure == 'P' ? basis.pa : basis.qa);
            set_single(t, pb, failure == 'P' ? basis.pb : basis.qb);
            break;
        case FusionOutcome::Erased:
        case FusionOutcome::Lost: t.lost_ |= bits; break;
        }
        FusionEvent ev;
        ev.action = FusionAction::fuse(vertex(pa), vertex(pb), basis, failure);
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
            return do_fuse(s, position(0, act.a), position(1, act.b), act.basis, act.failure, outcome, flipped);
        }
        if (outcome != FusionOutcome::Success && outcome != FusionOutcome::Lost) {
            throw std::invalid_argument("A measurement either succeeds or its qubit is lost.");
        }
        return do_measure(s, position(act.block, act.qubit), act.pauli, outcome == FusionOutcome::Success);
    }

    // ----- Policies -----

    FusionAction fuse_action(size_t pa, size_t pb, const Option &o) const {
        return FusionAction::fuse(vertex(pa), vertex(pb), o.basis, o.failure);
    }

    // The failure basis for a fusion of (a, b) with pairing sigma: the one after which the best plan is best.
    const Option &choose_failure(const FusionState &s, size_t pa, size_t pb, int sigma) const {
        const Option *best = nullptr;
        std::vector<double> best_score;
        for (const Option &o : options) {
            if (o.sigma != sigma) continue;
            const FusionState t = do_fuse(s, pa, pb, o.basis, o.failure, FusionOutcome::Fail, false);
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

    std::optional<FusionAction> next_action(const FusionState &s) const {
        if (recovered(s, 0) && recovered(s, 1)) return std::nullopt;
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
        if (!possible(s)) return std::nullopt;
        if (method == Method::Optimal) {
            const OptNode &node = optimal(s);
            if (!node.has_action || node.p <= 0) return std::nullopt;
            return node.action;
        }
        const Plan &plan = best_plan(s);
        if (!plan.found) return std::nullopt;
        if (plan.extra) {
            const Option &o = choose_failure(s, plan.e.a, plan.e.b, plan.e.sigma);
            return fuse_action(plan.e.a, plan.e.b, o);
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
        const Key key = key_of(s);
        auto it = opt_cache.find(key);
        if (it != opt_cache.end()) return it->second;
        OptNode node;
        if (recovered(s, 0) && recovered(s, 1)) {
            node.p = 1;
        } else if (possible(s)) {
            const uint64_t untouched = all() & ~s.acted();
            for (uint64_t m = untouched; m; m &= m - 1) {
                const size_t p = size_t(lowest_bit(m));
                for (char pauli : {'X', 'Y', 'Z'}) {
                    const double v = eta[p] * optimal(do_measure(s, p, pauli, true)).p +
                                     (1 - eta[p]) * optimal(do_measure(s, p, pauli, false)).p;
                    if (v > node.p + kTie) {
                        node.p = v;
                        node.has_action = true;
                        node.action = FusionAction::measure(block_of(p), vertex(p), pauli);
                    }
                }
            }
            const double ps = 1 - p_fail - p_erase;
            for (uint64_t ma = untouched & block_mask(0); ma; ma &= ma - 1) {
                for (uint64_t mb = untouched & block_mask(1); mb; mb &= mb - 1) {
                    const size_t a = size_t(lowest_bit(ma)), b = size_t(lowest_bit(mb));
                    const double t = eta[a] * eta[b];
                    const double gone = optimal(do_fuse(s, a, b, options[0].basis, options[0].failure,
                                                        FusionOutcome::Lost, false))
                                            .p;
                    for (const Option &o : options) {
                        const double v = (1 - t + t * p_erase) * gone +
                                         t * p_fail * optimal(do_fuse(s, a, b, o.basis, o.failure, FusionOutcome::Fail, false)).p +
                                         t * ps * optimal(do_fuse(s, a, b, o.basis, o.failure, FusionOutcome::Success, false)).p;
                        if (v > node.p + kTie) {
                            node.p = v;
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
        // Per pair, a status: 0 gone, 1 + j success with pairing j, 1 + #sigmas + o failure with option o.
        const size_t S = 1 + sigmas.size() + k;
        std::vector<size_t> success_status(k), fail_status(k);
        for (size_t o = 0; o < k; o++) {
            const size_t j = size_t(std::find(sigmas.begin(), sigmas.end(), options[o].sigma) - sigmas.begin());
            success_status[o] = 1 + j;
            fail_status[o] = 1 + sigmas.size() + o;
        }
        size_t table_size = 1;
        for (size_t i = 0; i < m; i++) table_size *= S;
        std::vector<uint8_t> table(table_size);
        std::vector<size_t> digit(m, 0);
        for (size_t idx = 0; idx < table_size; idx++) {
            FusionState s;
            for (size_t i = 0; i < m; i++) {
                const size_t pa = pairs[i].first, pb = pairs[i].second, d = digit[i];
                const uint64_t bits = (uint64_t(1) << pa) | (uint64_t(1) << pb);
                if (d == 0) {
                    s.lost_ |= bits;
                } else if (d <= sigmas.size()) {
                    s.fused_ |= bits;
                    s.pairs_.push_back({uint8_t(pa), uint8_t(pb), sigma_basis[d - 1], 'P', false});
                } else {
                    const Option &o = options[d - 1 - sigmas.size()];
                    set_single(s, pa, o.fa);
                    set_single(s, pb, o.fb);
                }
            }
            table[idx] = recovered(s, 0) && recovered(s, 1);
            for (size_t i = m; i-- > 0;) {  // the first pair is the most significant digit
                if (++digit[i] < S) break;
                digit[i] = 0;
            }
        }
        const double ps = 1 - p_fail - p_erase;
        std::vector<double> t(m);
        for (size_t i = 0; i < m; i++) t[i] = eta[pairs[i].first] * eta[pairs[i].second];
        std::vector<size_t> choice(m, 0), best_choice(m, 0);
        double best = -1;
        std::function<double(size_t, size_t, double)> walk = [&](size_t i, size_t idx, double prob) -> double {
            if (prob == 0) return 0;
            if (i == m) return table[idx] ? prob : 0;
            const size_t o = choice[i];
            return walk(i + 1, idx * S, prob * (1 - t[i] + t[i] * p_erase)) +
                   walk(i + 1, idx * S + fail_status[o], prob * (t[i] * p_fail)) +
                   walk(i + 1, idx * S + success_status[o], prob * (t[i] * ps));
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

    // The probability that no flip makes either parity wrong, given success.
    double correct_given_success(const FusionState &s) const {
        const double ps = 1 - p_fail - p_erase;
        const double q = ps > 0 ? p_flip / ps : 0;
        if (q == 0) return 1;
        const uint64_t cx = *solution(s, 0), cz = *solution(s, 1);
        double dp[4] = {1, 0, 0, 0};
        for (const FusionState::Pair &pr : s.pairs_) {
            const unsigned flip = unsigned(uses_flippable(0, cx, pr)) | unsigned(uses_flippable(1, cz, pr)) << 1;
            double nd[4] = {0, 0, 0, 0};
            for (unsigned st = 0; st < 4; st++) {
                nd[st] += dp[st] * (1 - q);
                nd[st ^ flip] += dp[st] * q;
            }
            std::copy(nd, nd + 4, dp);
        }
        return dp[0];
    }

    FusionDecoder::Probabilities evaluate(const FusionState &s, const std::vector<double> &tr,
                                          std::unordered_map<Key, FusionDecoder::Probabilities, KeyHash> &memo) const {
        const Key key = key_of(s);
        auto it = memo.find(key);
        if (it != memo.end()) return it->second;
        FusionDecoder::Probabilities r;
        const std::optional<FusionAction> act = next_action(s);
        if (!act) {
            r.xx = recovered(s, 0);
            r.zz = recovered(s, 1);
            if (r.xx && r.zz) {
                r.success = 1;
                r.correct = correct_given_success(s);
            }
        } else {
            auto add = [&](double w, const FusionDecoder::Probabilities &c) {
                if (w == 0) return;
                r.success += w * c.success;
                r.correct += w * c.correct;
                r.xx += w * c.xx;
                r.zz += w * c.zz;
            };
            if (act->is_fusion) {
                const size_t a = position(0, act->a), b = position(1, act->b);
                const double t = tr[a] * tr[b];
                add(1 - t + t * p_erase,
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, FusionOutcome::Lost, false), tr, memo));
                add(t * p_fail,
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, FusionOutcome::Fail, false), tr, memo));
                add(t * (1 - p_fail - p_erase),
                    evaluate(do_fuse(s, a, b, act->basis, act->failure, FusionOutcome::Success, false), tr, memo));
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
bool FusionState::terminal() const { return success() || !possible(); }

FusionState::Key FusionState::key() const {
    Key k{lost_, sx_, sz_, {}};
    for (const Pair &p : pairs_) {
        // The parity that a flip made wrong, as the two-qubit Pauli's bits.
        const FusionBasis &b = p.basis;
        const unsigned wrong = !p.flipped ? 0 : p.failure == 'P' ? pair_vector(b.qa, b.qb) : pair_vector(b.pa, b.pb);
        k.pairs.push_back({int(p.a), int(p.b), FusionModel::sigma_of(b), int(wrong)});
    }
    std::sort(k.pairs.begin(), k.pairs.end());
    return k;
}

FusionState FusionState::fuse(VertexIndex a, VertexIndex b, const FusionBasis &basis, char failure,
                              FusionOutcome outcome, bool flipped) const {
    const FusionModel &m = model(m_);
    if (failure != 'P' && failure != 'Q') throw std::invalid_argument("The failure basis is 'P' or 'Q'.");
    return m.do_fuse(*this, m.position(0, a), m.position(1, b), basis, failure, outcome, flipped);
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
    if (!success()) throw std::invalid_argument("The logical fusion has not succeeded.");
    int bits[2] = {0, 0};
    for (int w = 0; w < 2; w++) {
        const uint64_t c = *m.solution(*this, w);
        const PauliRow O = m.op_row(w, c);
        PauliRow M(m.N);
        int bit = 0;
        size_t r = 0;
        auto factor = [&](size_t pa, char la, size_t pb, char lb, size_t rec) {
            if (rec >= results.size()) throw std::invalid_argument("Too few measurement results.");
            PauliRow f(m.N);
            if (la != 'I') f.set(pa, la);
            if (lb != 'I') f.set(pb, lb);
            M.multiply_by(f);
            bit ^= results[rec] & 1;
        };
        size_t pair_index = 0;
        for (const FusionEvent &ev : history_) {
            const FusionAction &a = ev.action;
            if (a.is_fusion) {
                const size_t pa = m.position(0, a.a), pb = m.position(1, a.b);
                if (ev.outcome == FusionOutcome::Success) {
                    const Pair &pr = pairs_[pair_index++];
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
                const size_t p = m.position(a.block, a.qubit);
                if (O.letter(p) != 'I') factor(p, a.pauli, p, 'I', r);
                r += 1;
            }
        }
        for (size_t p = 0; p < m.N; p++) {
            if (O.letter(p) != M.letter(p)) throw std::logic_error("The measured operators do not make up the parity.");
        }
        const unsigned dphase = (O.phase - M.phase) & 3;
        if (dphase & 1) throw std::logic_error("The parity came out anti-Hermitian.");
        bits[w] = bit ^ int(dphase >> 1);
    }
    return {bits[0], bits[1]};
}

std::pair<std::string, std::string> FusionState::logical_operators() const {
    const FusionModel &m = model(m_);
    if (!success()) throw std::invalid_argument("The logical fusion has not succeeded.");
    std::string out[2];
    for (int w = 0; w < 2; w++) {
        const PauliRow O = m.op_row(w, *m.solution(*this, w));
        std::string s = (O.phase & 3) == 2 ? "-" : "+";
        for (size_t p = 0; p < m.N; p++) s += O.letter(p);
        out[w] = s;
    }
    return {out[0], out[1]};
}

bool FusionState::logical_error() const {
    const FusionModel &m = model(m_);
    if (!success()) throw std::invalid_argument("The logical fusion has not succeeded.");
    const uint64_t cx = *m.solution(*this, 0), cz = *m.solution(*this, 1);
    bool ex = false, ez = false;
    for (const Pair &pr : pairs_) {
        if (!pr.flipped) continue;
        ex ^= m.uses_flippable(0, cx, pr);
        ez ^= m.uses_flippable(1, cz, pr);
    }
    return ex || ez;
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

FusionDecoder::FusionDecoder(const GraphCode &code_a, const GraphCode &code_b, double p_fail, double p_erase,
                             double p_flip, const std::vector<double> &transmission, const std::string &method,
                             const std::vector<std::string> &bases,
                             const std::vector<std::pair<VertexIndex, VertexIndex>> &pairs) {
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
    for (double p : {p_fail, p_erase, p_flip}) {
        if (!(p >= 0 && p <= 1)) throw std::invalid_argument("p_fail, p_erase and p_flip must be in [0, 1].");
    }
    if (p_fail + p_erase + p_flip > 1 + 1e-12) {
        throw std::invalid_argument("p_fail + p_erase + p_flip must be at most 1.");
    }
    m->p_fail = p_fail;
    m->p_erase = p_erase;
    m->p_flip = p_flip;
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

    // Bases and failure options, one option per distinct (pairing, failure Paulis).
    if (bases.empty()) {
        m->bases = fixed_pairs ? std::vector<FusionBasis>{FusionBasis::parse("XX/ZZ"), FusionBasis::parse("YY/XX")}
                               : FusionBasis::all();
    } else {
        for (const std::string &b : bases) m->bases.push_back(FusionBasis::parse(b));
    }
    for (const FusionBasis &b : m->bases) {
        for (char failure : {'P', 'Q'}) {
            FusionModel::Option o{b, failure, FusionModel::sigma_of(b), failure == 'P' ? b.pa : b.qa,
                                  failure == 'P' ? b.pb : b.qb};
            const bool seen = std::any_of(m->options.begin(), m->options.end(), [&](const FusionModel::Option &x) {
                return x.sigma == o.sigma && x.fa == o.fa;
            });
            if (!seen) m->options.push_back(o);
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
    m->rows = {xx, zz};
    for (const std::string &s : code_a.stabilizers()) m->rows.push_back(embed(s, m->na, 0));
    for (const std::string &s : code_b.stabilizers()) m->rows.push_back(embed(s, m->nb, m->na));
    const size_t G = m->rows.size() - 2;
    if (G > 64) throw std::logic_error("More than 64 stabilizer generators.");
    for (int w = 0; w < 2; w++) {
        for (size_t q = 0; q < N; q++) {
            if (m->rows[size_t(w)].xbit(q)) m->base_x[w] |= uint64_t(1) << q;
            if (m->rows[size_t(w)].zbit(q)) m->base_z[w] |= uint64_t(1) << q;
        }
    }
    m->gen_x.assign(G, 0);
    m->gen_z.assign(G, 0);
    m->colx.assign(N, 0);
    m->colz.assign(N, 0);
    for (size_t i = 0; i < G; i++) {
        for (size_t q = 0; q < N; q++) {
            if (m->rows[i + 2].xbit(q)) {
                m->gen_x[i] |= uint64_t(1) << q;
                m->colx[q] |= uint64_t(1) << i;
            }
            if (m->rows[i + 2].zbit(q)) {
                m->gen_z[i] |= uint64_t(1) << q;
                m->colz[q] |= uint64_t(1) << i;
            }
        }
    }
    if (m->method == FusionModel::Method::Transversal) m->choose_transversal();
    m_ = m;
}

const GraphCode &FusionDecoder::code_a() const { return m_->code_a; }
const GraphCode &FusionDecoder::code_b() const { return m_->code_b; }
double FusionDecoder::p_fail() const { return m_->p_fail; }
double FusionDecoder::p_erase() const { return m_->p_erase; }
double FusionDecoder::p_flip() const { return m_->p_flip; }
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
    const double bad = m_->p_fail + m_->p_erase + m_->p_flip;
    // The constructor lets the sum of the rates be 1 up to rounding.
    if (bad < 1 - 1e-12) add(t * (1 - bad), FusionOutcome::Success, false);
    add(t * m_->p_flip, FusionOutcome::Success, true);
    add(t * m_->p_fail, FusionOutcome::Fail, false);
    add(t * m_->p_erase, FusionOutcome::Erased, false);
    add(1 - t, FusionOutcome::Lost, false);
    return out;
}

FusionState FusionDecoder::sample(const std::vector<double> &transmission, uint64_t seed) const {
    check_transmission(transmission, m_->N);
    const FusionModel &m = *m_;
    uint64_t rng = seed;
    const double c1 = m.p_fail, c2 = c1 + m.p_erase, c3 = c2 + m.p_flip;
    FusionState s = initial_state();
    while (true) {
        const std::optional<FusionAction> act = m.next_action(s);
        if (!act) break;
        if (act->is_fusion) {
            const size_t a = m.position(0, act->a), b = m.position(1, act->b);
            const double t = transmission[a] * transmission[b];
            FusionOutcome o = FusionOutcome::Success;
            bool flipped = false;
            if (!(uniform(rng) < t)) {
                o = FusionOutcome::Lost;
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
            s = m.do_fuse(s, a, b, act->basis, act->failure, o, flipped);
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
        out[i] = s.success() ? (s.logical_error() ? 2 : 1) : 0;
    }
    return out;
}

FusionDecoder::Probabilities FusionDecoder::probabilities(const std::vector<double> &transmission) const {
    check_transmission(transmission, m_->N);
    std::unordered_map<FusionModel::Key, Probabilities, FusionModel::KeyHash> memo;
    return m_->evaluate(initial_state(), transmission, memo);
}

} // namespace graphsim
