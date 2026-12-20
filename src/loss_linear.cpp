// loss_linear.cpp
//
// LossDecoder methods "register" and "optimal": decoding without listing the
// stabilizer group. See loss_decoder.h.
//
// Every question the decoder asks is whether some element of a stabilizer
// group meets single-qubit conditions: the identity on lost qubits, the
// identity or the measured Pauli on measured qubits, a given letter on the
// input. An element is base * prod(g_i^c_i) for a coefficient vector c, and
// each condition is one or two linear equations on c over GF(2), so the
// answer is a Gaussian elimination with at most 64 coefficients (one word).
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "loss_decoder.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace graphsim {

namespace {

int popcount64(uint64_t v) {
    int c = 0;
    for (; v; v &= v - 1) c++;
    return c;
}

int lowest_bit(uint64_t v) {
    int i = 0;
    while (!((v >> i) & 1)) i++;
    return i;
}

uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

char letter_at(uint64_t x, uint64_t z, size_t q) {
    const bool xb = (x >> q) & 1, zb = (z >> q) & 1;
    return xb ? (zb ? 'Y' : 'X') : (zb ? 'Z' : 'I');
}

char lower(char c) { return char(c - 'A' + 'a'); }

// The letters of the nine (input, target) combinations of a check, X < Y < Z.
constexpr char kLetters[3] = {'X', 'Y', 'Z'};

// How many seeded elimination orders the planner tries.
constexpr size_t kPauliOrders = 8;
constexpr size_t kArbitraryOrders = 4;
// Up to this many code qubits every target is searched with all the orders.
constexpr size_t kFullScanQubits = 16;

// The most states the register method remembers its answers for, per cache.
constexpr size_t kCacheLimit = size_t(1) << 18;

// Probabilities that differ by less than this are a tie.
constexpr double kTie = 1e-12;

struct NeedOutcome {};

} // namespace

// ----- Linear algebra -----

LossDecoder::Bits LossDecoder::LinearSpace::at(uint64_t c) const {
    Bits b = base;
    for (; c; c &= c - 1) {
        const Bits &g = gens[lowest_bit(c)];
        b.x ^= g.x;
        b.z ^= g.z;
    }
    return b;
}

bool LossDecoder::Affine::add(uint64_t c, bool rhs) {
    for (const Row &r : rows) {
        if (c & r.pivot) {
            c ^= r.c;
            rhs ^= r.rhs;
        }
    }
    if (!c) return !rhs;
    const uint64_t pivot = c & (~c + 1);
    for (Row &r : rows) {
        if (r.c & pivot) {
            r.c ^= c;
            r.rhs ^= rhs;
        }
    }
    rows.push_back({c, pivot, rhs});
    return true;
}

uint64_t LossDecoder::Affine::solution() const {
    uint64_t c = 0;
    for (const Row &r : rows) {
        if (r.rhs) c |= r.pivot;
    }
    return c;
}

bool LossDecoder::constrain(Affine &a, const LinearSpace &sp, size_t q, char what) {
    // Bit q of x is base.x_q + sum_i c_i gens[i].x_q, so x_q = v reads colx[q] . c = v + base.x_q.
    const bool bx = (sp.base.x >> q) & 1, bz = (sp.base.z >> q) & 1;
    const uint64_t cx = sp.colx[q], cz = sp.colz[q];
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

size_t LossDecoder::KeyHash::operator()(const PlanKey &k) const {
    uint64_t state = (*this)(k.key) ^ k.extra;
    return size_t(splitmix64(state));
}

size_t LossDecoder::KeyHash::operator()(const Key &k) const {
    uint64_t state = k.a;
    uint64_t h = splitmix64(state);
    state ^= k.b;
    h ^= splitmix64(state);
    state ^= k.c;
    h ^= splitmix64(state);
    state ^= k.d;
    h ^= splitmix64(state);
    return size_t(h);
}

void LossDecoder::build_spaces() {
    LinearSpace &sp = space_;
    const size_t n = code_.n();
    if (is_pauli()) {
        // The logical operator times the code's stabilizer generators.
        sp.width = n;
        for (const PauliRow &r : sp.rows) {
            Bits b;
            for (size_t q = 0; q < n; q++) {
                if (r.xbit(q)) b.x |= uint64_t(1) << q;
                if (r.zbit(q)) b.z |= uint64_t(1) << q;
            }
            sp.gens.push_back(b);
        }
        sp.base = sp.gens.front();
        sp.gens.erase(sp.gens.begin());
    } else {
        // The register's stabilizer generators. Position 0 is the input, position j + 1 is code qubit j.
        const size_t N = n + 1;
        sp.width = N;
        std::vector<VertexIndex> order = {code_.inputs()[0]};
        for (VertexIndex q : code_.qubits()) order.push_back(q);
        for (const std::string &s : code_.graph_register().stabilizer_list()) {
            size_t start = 0;
            while (start < s.size() && (s[start] == '+' || s[start] == '-' || s[start] == 'i')) start++;
            Bits b;
            for (size_t j = 0; j < N; j++) {
                const char c = s[start + order[j]];
                if (c == 'X' || c == 'Y') b.x |= uint64_t(1) << j;
                if (c == 'Z' || c == 'Y') b.z |= uint64_t(1) << j;
            }
            sp.gens.push_back(b);
        }
    }
    if (sp.gens.size() > 64) throw std::logic_error("More than 64 stabilizer generators.");
    sp.colx.assign(sp.width, 0);
    sp.colz.assign(sp.width, 0);
    for (size_t i = 0; i < sp.gens.size(); i++) {
        for (size_t q = 0; q < sp.width; q++) {
            if ((sp.gens[i].x >> q) & 1) sp.colx[q] |= uint64_t(1) << i;
            if ((sp.gens[i].z >> q) & 1) sp.colz[q] |= uint64_t(1) << i;
        }
    }
}

/* The free positions (code positions in `free`) in the order the planner
forces them to the identity: the first is avoided most. The first order puts
the least reliable qubits first (with a transmission), then the highest; the
others shuffle it with a generator seeded from the state, so a decoding is the
same on every machine. */
std::vector<std::vector<size_t>> LossDecoder::orders(uint64_t free, const Key &seed, size_t count) const {
    std::vector<size_t> base;
    for (uint64_t m = free; m; m &= m - 1) base.push_back(size_t(lowest_bit(m)));
    std::stable_sort(base.begin(), base.end(), [&](size_t a, size_t b) {
        if (!transmission_.empty() && transmission_[a] != transmission_[b]) return transmission_[a] < transmission_[b];
        return a > b;
    });
    std::vector<std::vector<size_t>> out = {base};
    if (base.size() < 2) return out;
    uint64_t state = KeyHash()(seed);
    for (size_t i = 1; i < count; i++) {
        std::vector<size_t> o = base;
        for (size_t j = o.size() - 1; j > 0; j--) std::swap(o[j], o[size_t(splitmix64(state) % (j + 1))]);
        out.push_back(std::move(o));
    }
    return out;
}

/* Force the positions to the identity in order, skipping each one that would
leave no solution. Afterwards every solution is non-identity exactly on the
skipped positions (later equations only shrink the set), so the unmeasured
support cannot be made smaller by dropping any one qubit. */
uint64_t LossDecoder::minimize(Affine &a, const LinearSpace &sp, const std::vector<size_t> &order,
                               size_t shift) const {
    uint64_t kept = 0;
    for (size_t q : order) {
        Affine b = a;
        if (constrain(b, sp, q + shift, 'I')) {
            a = std::move(b);
        } else {
            kept |= uint64_t(1) << q;
        }
    }
    return kept;
}

// ----- Pauli bases -----

LossDecoder::Op LossDecoder::pauli_op(uint64_t c) const {
    PauliRow r = space_.rows[0];
    for (uint64_t m = c; m; m &= m - 1) r.multiply_by(space_.rows[size_t(lowest_bit(m)) + 1]);
    Op op{0, 0, r.phase & 3};
    for (size_t q = 0; q < code_.n(); q++) {
        if (r.xbit(q)) op.x |= uint64_t(1) << q;
        if (r.zbit(q)) op.z |= uint64_t(1) << q;
    }
    return op;
}

std::optional<LossDecoder::Op> LossDecoder::pauli_solution(const PauliState &s, bool unmeasured_identity) const {
    Affine a;
    for (size_t q = 0; q < code_.n(); q++) {
        const uint64_t bit = uint64_t(1) << q;
        char what;
        if (s.lost & bit) {
            what = 'I';
        } else if (s.measured & bit) {
            what = lower(letter_at(s.mx, s.mz, q));
        } else if (unmeasured_identity) {
            what = 'I';
        } else {
            continue;
        }
        if (!constrain(a, space_, q, what)) return std::nullopt;
    }
    return pauli_op(a.solution());
}

LossDecoder::Op LossDecoder::plan_pauli(const PauliState &s) const {
    const uint64_t all = code_.n() == 64 ? ~uint64_t(0) : (uint64_t(1) << code_.n()) - 1;
    const uint64_t free = all & ~(s.lost | s.measured);
    Affine feasible;
    for (size_t q = 0; q < code_.n(); q++) {
        const uint64_t bit = uint64_t(1) << q;
        if (s.lost & bit) constrain(feasible, space_, q, 'I');
        else if (s.measured & bit) constrain(feasible, space_, q, lower(letter_at(s.mx, s.mz, q)));
    }
    Op best{};
    std::vector<double> best_score;
    for (const std::vector<size_t> &order : orders(free, Key{s.lost, s.measured, s.mx, s.mz}, kPauliOrders)) {
        Affine a = feasible;
        minimize(a, space_, order, 0);
        const Op op = pauli_op(a.solution());
        const uint64_t pending = op.support() & free;
        // How many of its qubits would leave nothing to decode with if lost after
        // the others were measured (the paper's Algorithm 2 ranks strategies so).
        int fragile = 0;
        for (uint64_t m = pending; m; m &= m - 1) {
            const uint64_t q = m & (~m + 1);
            PauliState after = s;
            after.measured |= pending & ~q;
            after.mx |= op.x & pending & ~q;
            after.mz |= op.z & pending & ~q;
            after.lost |= q;
            if (!pauli_solution(after, false)) fragile++;
        }
        // Ranked by that, then as the paper ranks operators: the fewest qubits left
        // to measure (with a transmission, the likeliest to be completed), then the lightest.
        const std::vector<double> score = {double(fragile),
                                           transmission_.empty() ? 0.0 : -completion(pending),
                                           double(popcount64(pending)), double(popcount64(op.support())),
                                           double(op.x), double(op.z)};
        if (best_score.empty() || score < best_score) {
            best = op;
            best_score = score;
        }
    }
    return best;
}

const LossDecoder::OptNode &LossDecoder::optimal_pauli(const PauliState &s) const {
    const Key key{s.lost, s.measured, s.mx, s.mz};
    auto it = optimal_.find(key);
    if (it != optimal_.end()) return it->second;
    OptNode node;
    if (pauli_solution(s, true)) {
        node.p = 1;
    } else if (pauli_solution(s, false)) {
        double best_p = -1, best_e = 0;
        for (size_t q = 0; q < code_.n(); q++) {
            const uint64_t bit = uint64_t(1) << q;
            if ((s.lost | s.measured) & bit) continue;
            const double eta = transmission_[q];
            double pl = 0, el = 0;
            if (eta < 1) {
                PauliState l = s;
                l.lost |= bit;
                const OptNode &nl = optimal_pauli(l);
                pl = nl.p;
                el = nl.e;
            }
            for (char b : kLetters) {
                double pm = 0, em = 0;
                if (eta > 0) {
                    PauliState m = s;
                    m.measured |= bit;
                    if (b != 'Z') m.mx |= bit;
                    if (b != 'X') m.mz |= bit;
                    const OptNode &nm = optimal_pauli(m);
                    pm = nm.p;
                    em = nm.e;
                }
                const double p = eta * pm + (1 - eta) * pl;
                const double e = 1 + eta * em + (1 - eta) * el;
                if (p > best_p + kTie || (p >= best_p - kTie && e < best_e - kTie)) {
                    best_p = p;
                    best_e = e;
                    node.qubit = int(q);
                    node.basis = b;
                }
            }
        }
        if (best_p > 0) {
            node.p = best_p;
            node.e = best_e;
        } else {
            node.qubit = -1;
        }
    }
    return optimal_.emplace(key, node).first->second;
}

LossDecoding LossDecoder::finish_pauli(LossDecoding d, const Op &op) const {
    d.finished = true;
    d.success = true;
    d.logical_operator = op_string(op);
    d.operator_sign = (op.phase >> 1) & 1;
    for (size_t q = 0; q < code_.n(); q++) {
        if (op.support() >> q & 1) d.operator_positions.push_back(q);
    }
    return d;
}

LossDecoding LossDecoder::decode_pauli_linear(const Oracle &oracle) const {
    PauliState s;
    LossDecoding d;
    std::optional<Op> current;
    while (true) {
        if (const std::optional<Op> done = pauli_solution(s, true)) {
            return finish_pauli(d, *done);
        }
        int q;
        char letter;
        if (method_ == Method::Optimal) {
            const OptNode &node = optimal_pauli(s);
            q = node.qubit;
            letter = node.basis;
        } else if (!pauli_solution(s, false)) {
            q = -1;
            letter = 0;
        } else {
            // Keep the operator while it can still be completed, so that measured qubits are not wasted.
            if (!current || !valid(*current, s)) current = plan_pauli(s);
            const uint64_t left = current->support() & ~s.measured;
            q = lowest_bit(left);
            if (!transmission_.empty()) {
                for (uint64_t m = left; m; m &= m - 1) {
                    const int p = lowest_bit(m);
                    if (transmission_[p] < transmission_[q]) q = p;
                }
            }
            letter = letter_at(current->x, current->z, size_t(q));
        }
        if (q < 0) {
            d.finished = true;
            d.success = false;
            return d;
        }
        const LossAttempt m{code_.qubits()[q], std::string(1, letter)};
        const int there = oracle(m);
        if (there < 0) {
            d.next = m;
            return d;
        }
        const uint64_t bit = uint64_t(1) << q;
        if (there) {
            s.measured |= bit;
            if (letter != 'Z') s.mx |= bit;
            if (letter != 'X') s.mz |= bit;
            d.measured.push_back(m);
            d.measured_positions.push_back(size_t(q));
        } else {
            s.lost |= bit;
            d.lost.push_back(m.qubit);
        }
    }
}

// ----- Arbitrary basis -----

std::optional<LossDecoder::ArbPlan> LossDecoder::arb_success(const ArbState &s) const {
    const Key key{s.lost, s.arb, s.px, s.pz};
    if (auto it = success_cache_.find(key); it != success_cache_.end()) return it->second;
    if (success_cache_.size() >= kCacheLimit) success_cache_.clear();
    return success_cache_.emplace(key, arb_success_uncached(s)).first->second;
}

std::optional<LossDecoder::ArbPlan> LossDecoder::arb_success_uncached(const ArbState &s) const {
    for (uint64_t m = s.arb; m; m &= m - 1) {
        const size_t t = size_t(lowest_bit(m));
        std::array<std::optional<Bits>, 9> checks;
        for (int combo = 0; combo < 9; combo++) {
            Affine a;
            if (arb_check(a, s, t, true, combo, nullptr)) checks[combo] = space_.at(a.solution());
        }
        for (int c1 = 0; c1 < 9; c1++) {
            if (!checks[c1]) continue;
            for (int c2 = c1 + 1; c2 < 9; c2++) {
                if (!checks[c2] || c1 / 3 == c2 / 3 || c1 % 3 == c2 % 3) continue;
                ArbPlan p;
                p.found = true;
                p.target = t;
                const uint64_t keep = ~(uint64_t(1) << t);
                p.c1 = {(checks[c1]->x >> 1) & keep, (checks[c1]->z >> 1) & keep};
                p.c2 = {(checks[c2]->x >> 1) & keep, (checks[c2]->z >> 1) & keep};
                p.pattern = {p.c1.x | p.c2.x, p.c1.z | p.c2.z};
                return p;
            }
        }
    }
    return std::nullopt;
}

/* The conditions on a check for target t: letter kLetters[combo / 3] on the
input and kLetters[combo % 3] on t; the identity on lost qubits and on other
qubits measured in the arbitrary basis; the identity or the measured Pauli on
qubits measured (or, with vx and vz, virtually measured) in a Pauli basis; on
the other qubits the identity if unmeasured_identity, else anything. Two checks
whose letters differ on the input and on t teleport the logical qubit onto t
once their supports are measured: after the measurements the input and t are
an isolated Bell pair. */
bool LossDecoder::arb_check(Affine &a, const ArbState &s, size_t t, bool unmeasured_identity, int combo,
                            const ArbState *virt) const {
    if (!constrain(a, space_, 0, kLetters[combo / 3]) || !constrain(a, space_, t + 1, kLetters[combo % 3])) {
        return false;
    }
    for (size_t j = 0; j < code_.n(); j++) {
        if (j == t) continue;
        const uint64_t bit = uint64_t(1) << j;
        char what;
        if ((s.lost | s.arb) & bit) {
            what = 'I';
        } else if ((s.px | s.pz) & bit) {
            what = lower(letter_at(s.px, s.pz, j));
        } else if (virt && ((virt->px | virt->pz) & bit)) {
            what = lower(letter_at(virt->px, virt->pz, j));
        } else if (unmeasured_identity) {
            what = 'I';
        } else {
            continue;
        }
        if (!constrain(a, space_, j + 1, what)) return false;
    }
    return true;
}

/* A necessary condition for an arbitrary-basis decoding to be possible: some
target t that is not lost, not measured in a Pauli basis and not one of the
other arbitrary-basis qubits has two checks with different letters on the input
and on t, letting each check do as it likes on the unmeasured qubits. (A
strategy needs the two checks to agree there too, which is not a linear
condition.) */
bool LossDecoder::arb_maybe_feasible(const ArbState &s) const {
    for (size_t t = 0; t < code_.n(); t++) {
        const uint64_t bit = uint64_t(1) << t;
        if ((s.lost | s.px | s.pz) & bit) continue;
        ArbState u = s;
        u.arb &= ~bit;
        std::array<bool, 9> ok{};
        for (int combo = 0; combo < 9; combo++) {
            Affine a;
            ok[combo] = arb_check(a, u, t, false, combo, nullptr);
        }
        for (int c1 = 0; c1 < 9; c1++) {
            for (int c2 = c1 + 1; c2 < 9; c2++) {
                if (ok[c1] && ok[c2] && c1 / 3 != c2 / 3 && c1 % 3 != c2 % 3) return true;
            }
        }
    }
    return false;
}

/* A strategy for target t: a first check from the conditions with its
unmeasured support made minimal, then, with the first check's qubits measured
virtually in its letters, a second check with different letters on the input
and on t, also minimal. The best over the letter combinations and the seeded
orders: fewest qubits still to measure (with a transmission, likeliest to be all
there), then the lightest pattern. */
LossDecoder::ArbPlan LossDecoder::plan_arbitrary(const ArbState &s, size_t t, size_t num_orders) const {
    // The plan is a function of the state, so shots that reach the same state share it.
    // The target and the number of orders go in the high bits of a fifth word.
    const PlanKey key{Key{s.lost, s.arb, s.px, s.pz}, (uint64_t(t) << 32) | num_orders};
    if (auto it = plan_cache_.find(key); it != plan_cache_.end()) return it->second;
    if (plan_cache_.size() >= kCacheLimit) plan_cache_.clear();
    return plan_cache_.emplace(key, plan_arbitrary_uncached(s, t, num_orders)).first->second;
}

LossDecoder::ArbPlan LossDecoder::plan_arbitrary_uncached(const ArbState &s, size_t t, size_t num_orders) const {
    const uint64_t all = (uint64_t(1) << code_.n()) - 1;
    const uint64_t tbit = uint64_t(1) << t;
    const uint64_t free = all & ~(s.lost | s.arb | s.px | s.pz | tbit);
    ArbPlan best;
    for (const std::vector<size_t> &order : orders(free, Key{s.lost, s.arb, s.px, s.pz ^ tbit}, num_orders)) {
        for (int c1 = 0; c1 < 9; c1++) {
            Affine a1;
            if (!arb_check(a1, s, t, false, c1, nullptr)) continue;
            minimize(a1, space_, order, 1);
            const Bits b1 = space_.at(a1.solution());
            const Bits k1 = {(b1.x >> 1) & ~tbit, (b1.z >> 1) & ~tbit};
            ArbState virt;
            virt.px = k1.x & free;
            virt.pz = k1.z & free;
            for (int c2 = 0; c2 < 9; c2++) {
                if (c1 / 3 == c2 / 3 || c1 % 3 == c2 % 3) continue;
                Affine a2;
                if (!arb_check(a2, s, t, false, c2, &virt)) continue;
                minimize(a2, space_, order, 1);
                const Bits b2 = space_.at(a2.solution());
                const Bits k2 = {(b2.x >> 1) & ~tbit, (b2.z >> 1) & ~tbit};
                const Bits pattern = {k1.x | k2.x, k1.z | k2.z};
                const uint64_t support = pattern.x | pattern.z;
                const uint64_t pending = (support & free) | ((s.arb & tbit) ? 0 : tbit);
                const std::vector<double> score = {transmission_.empty() ? 0.0 : -completion(pending),
                                                   double(popcount64(pending)), double(popcount64(support)),
                                                   double(popcount64(pattern.x)), double(t)};
                if (!best.found || score < best.score) {
                    best.found = true;
                    best.target = t;
                    best.pattern = pattern;
                    best.c1 = k1;
                    best.c2 = k2;
                    best.pending = pending;
                    best.score = score;
                }
            }
        }
    }
    return best;
}

const LossDecoder::OptNode &LossDecoder::optimal_arbitrary(const ArbState &s) const {
    const Key key{s.lost, s.arb, s.px, s.pz};
    auto it = optimal_.find(key);
    if (it != optimal_.end()) return it->second;
    OptNode node;
    if (arb_success(s)) {
        node.p = 1;
    } else if (arb_maybe_feasible(s)) {
        double best_p = -1, best_e = 0;
        for (size_t q = 0; q < code_.n(); q++) {
            const uint64_t bit = uint64_t(1) << q;
            if ((s.lost | s.arb | s.px | s.pz) & bit) continue;
            const double eta = transmission_[q];
            double pl = 0, el = 0;
            if (eta < 1) {
                ArbState l = s;
                l.lost |= bit;
                const OptNode &nl = optimal_arbitrary(l);
                pl = nl.p;
                el = nl.e;
            }
            for (char b : {'X', 'Y', 'Z', 'A'}) {
                double pm = 0, em = 0;
                if (eta > 0) {
                    ArbState m = s;
                    if (b == 'A') m.arb |= bit;
                    if (b == 'X' || b == 'Y') m.px |= bit;
                    if (b == 'Z' || b == 'Y') m.pz |= bit;
                    const OptNode &nm = optimal_arbitrary(m);
                    pm = nm.p;
                    em = nm.e;
                }
                const double p = eta * pm + (1 - eta) * pl;
                const double e = 1 + eta * em + (1 - eta) * el;
                if (p > best_p + kTie || (p >= best_p - kTie && e < best_e - kTie)) {
                    best_p = p;
                    best_e = e;
                    node.qubit = int(q);
                    node.basis = b;
                }
            }
        }
        if (best_p > 0) {
            node.p = best_p;
            node.e = best_e;
        } else {
            node.qubit = -1;
        }
    }
    return optimal_.emplace(key, node).first->second;
}

LossStrategy LossDecoder::export_plan(const ArbPlan &p) const {
    LossStrategy out;
    out.target = code_.qubits()[p.target];
    for (size_t q = 0; q < code_.n(); q++) {
        const char c = letter_at(p.pattern.x, p.pattern.z, q);
        if (c != 'I') out.pattern.push_back({code_.qubits()[q], c});
        out.checks.first += letter_at(p.c1.x, p.c1.z, q);
        out.checks.second += letter_at(p.c2.x, p.c2.z, q);
    }
    return out;
}

LossDecoding LossDecoder::decode_arbitrary_linear(const Oracle &oracle) const {
    LossDecoding d;
    ArbState s;
    int current = -1;
    ArbPlan plan;
    const uint64_t all = (uint64_t(1) << code_.n()) - 1;
    auto attempt = [&](size_t pos, const std::string &basis) {
        const LossAttempt m{code_.qubits()[pos], basis};
        const int answer = oracle(m);
        if (answer < 0) {
            d.next = m;
            throw NeedOutcome();
        }
        const bool there = answer;
        if (there) {
            d.measured.push_back(m);
        } else {
            d.lost.push_back(m.qubit);
        }
        return there;
    };
    try {
        while (true) {
            if (const std::optional<ArbPlan> done = arb_success(s)) {
                d.success = true;
                d.strategy = export_plan(*done);
                break;
            }
            size_t q;
            char basis;
            if (method_ == Method::Optimal) {
                const OptNode &node = optimal_arbitrary(s);
                if (node.qubit < 0) break;
                q = size_t(node.qubit);
                basis = node.basis;
            } else {
                const bool valid = current >= 0 && plan.found &&
                                   !(((plan.pattern.x | plan.pattern.z) | (uint64_t(1) << current)) & s.lost);
                if (!valid) {
                    plan = ArbPlan{};
                    if (current >= 0 && ((s.arb >> current) & 1)) plan = plan_arbitrary(s, size_t(current), kArbitraryOrders);
                    if (!plan.found) {
                        // A new target: one that is not lost, measured, or already tried. On a
                        // large code each is scanned with one order, and the best searched with all.
                        const uint64_t candidates = all & ~(s.lost | s.arb | s.px | s.pz);
                        const size_t scan = code_.n() <= kFullScanQubits ? kArbitraryOrders : 1;
                        for (uint64_t m = candidates; m; m &= m - 1) {
                            ArbPlan p = plan_arbitrary(s, size_t(lowest_bit(m)), scan);
                            if (p.found && (!plan.found || p.score < plan.score)) plan = std::move(p);
                        }
                        if (plan.found && scan != kArbitraryOrders) {
                            ArbPlan p = plan_arbitrary(s, plan.target, kArbitraryOrders);
                            if (p.found && p.score < plan.score) plan = std::move(p);
                        }
                    }
                    if (!plan.found) break;
                    current = int(plan.target);
                }
                const uint64_t tbit = uint64_t(1) << current;
                if (!(s.arb & tbit)) {
                    q = size_t(current);
                    basis = 'A';
                } else {
                    const uint64_t left = (plan.pattern.x | plan.pattern.z) & ~(s.px | s.pz);
                    int p = lowest_bit(left);
                    if (!transmission_.empty()) {
                        for (uint64_t m = left; m; m &= m - 1) {
                            const int r = lowest_bit(m);
                            if (transmission_[r] < transmission_[p]) p = r;
                        }
                    }
                    q = size_t(p);
                    basis = letter_at(plan.pattern.x, plan.pattern.z, q);
                }
            }
            const uint64_t bit = uint64_t(1) << q;
            if (attempt(q, basis == 'A' ? "arbitrary" : std::string(1, basis))) {
                if (basis == 'A') s.arb |= bit;
                if (basis == 'X' || basis == 'Y') s.px |= bit;
                if (basis == 'Z' || basis == 'Y') s.pz |= bit;
            } else {
                s.lost |= bit;
            }
        }
    } catch (const NeedOutcome &) {
        return d;
    }
    d.finished = true;
    return d;
}

} // namespace graphsim
