// loss_decoder.cpp
//
// See loss_decoder.h. GPL-2.0-or-later, like the rest of GraphSim.

#include "loss_decoder.h"

#include <algorithm>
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

// A Pauli string such as "+XZI" or "-iYI" over n qubits.
PauliRow parse_row(const std::string &s, size_t n) {
    PauliRow row(n);
    size_t i = 0;
    unsigned phase = 0;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) phase = s[i++] == '-' ? 2 : 0;
    if (i < s.size() && s[i] == 'i') {
        phase += 1;
        i++;
    }
    for (size_t q = 0; i < s.size(); i++, q++) row.set(q, s[i]);
    row.phase = phase & 3;
    return row;
}

// base^exponent by repeated multiplication, so the result is the same on every platform.
double power(double base, size_t exponent) {
    double r = 1.0;
    for (size_t i = 0; i < exponent; i++) r *= base;
    return r;
}

uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// 'I', 'X', 'Y' or 'Z' for the bits at position q.
char letter_at(uint64_t x, uint64_t z, size_t q) {
    const bool xb = (x >> q) & 1, zb = (z >> q) & 1;
    return xb ? (zb ? 'Y' : 'X') : (zb ? 'Z' : 'I');
}

struct NeedOutcome {};

} // namespace

int LossDecoding::logical_outcome(const std::vector<int> &results) const {
    if (!finished || !success || logical_operator.empty()) {
        throw std::logic_error("Only a successful Pauli decoding has a logical outcome; this one has not succeeded.");
    }
    if (results.size() != measured_positions.size()) {
        throw std::invalid_argument("Expected " + std::to_string(measured_positions.size()) +
                                    " results, one per successful measurement, got " + std::to_string(results.size()) +
                                    ".");
    }
    int bit = operator_sign;
    for (size_t i = 0; i < results.size(); i++) {
        if (std::find(operator_positions.begin(), operator_positions.end(), measured_positions[i]) !=
            operator_positions.end()) {
            bit ^= results[i] & 1;
        }
    }
    return bit;
}

std::optional<Instruction> LossAttempt::instruction() const {
    if (basis == "arbitrary") return std::nullopt;
    Circuit c;
    c.append(basis == "Z" ? "M" : "M" + basis, {GateTarget::qubit(qubit)}, {});
    return c.instructions[0];
}

LossDecoder::LossDecoder(const GraphCode &code, const std::string &basis, size_t logical,
                         const std::vector<double> &transmission, const std::string &method)
    : code_(code), basis_(basis), logical_(logical), transmission_(transmission) {
    if (method == "enumerate") {
        method_ = Method::Enumerate;
    } else if (method == "greedy" || method == "register") {  // "register": the old name
        method_ = Method::Greedy;
    } else if (method == "optimal") {
        method_ = Method::Optimal;
    } else {
        throw std::invalid_argument("The method must be 'enumerate', 'greedy' or 'optimal', not '" + method + "'.");
    }
    if (basis != "X" && basis != "Y" && basis != "Z" && basis != "arbitrary") {
        throw std::invalid_argument("The basis must be 'X', 'Y', 'Z' or 'arbitrary', not '" + basis + "'.");
    }
    if (logical >= code.k()) {
        throw std::invalid_argument("Logical qubit " + std::to_string(logical) + " is out of range for a code with " +
                                    std::to_string(code.k()) + " logical qubits.");
    }
    if (code.n() > kMaxCodeQubits) {
        throw std::invalid_argument("LossDecoder holds at most " + std::to_string(kMaxCodeQubits) +
                                    " code qubits, the code has " + std::to_string(code.n()) + ".");
    }
    if (method_ == Method::Optimal && code.n() > kMaxOptimalQubits) {
        throw std::invalid_argument("The optimal policy is limited to " + std::to_string(kMaxOptimalQubits) +
                                    " code qubits (its cost grows as 5^n), the code has " + std::to_string(code.n()) +
                                    ".");
    }
    if (method_ == Method::Optimal && transmission.empty()) {
        throw std::invalid_argument("The optimal policy depends on the transmission: pass one.");
    }
    const size_t n = code.n();
    if (!transmission.empty()) {
        if (transmission.size() != n) {
            throw std::invalid_argument("Expected one transmission per code qubit (" + std::to_string(n) + "), got " +
                                        std::to_string(transmission.size()) + ".");
        }
        for (double t : transmission) {
            if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
        }
    }
    if (!is_pauli()) {
        if (code.k() != 1) {
            throw std::invalid_argument(
                "An arbitrary-basis measurement needs a code with one logical qubit, this one has " +
                std::to_string(code.k()) + ".");
        }
        if (method_ != Method::Enumerate) {
            build_spaces();
            if (method_ == Method::Optimal) optimal_arbitrary(ArbState{});
            return;
        }
        find_strategies();
        choose_policy();
        return;
    }
    PauliRow base = parse_row(code.logical_x()[logical], n);
    PauliRow lz = parse_row(code.logical_z()[logical], n);
    if (basis == "Z") {
        base = lz;
    } else if (basis == "Y") {
        base.multiply_by(lz);  // X Z = -i Y
        base.phase = (base.phase + 1) & 3;
    }
    if (base.phase & 1) throw std::logic_error("The logical Y operator came out anti-Hermitian.");
    if (method_ != Method::Enumerate) {
        space_.rows = {base};
        for (const std::string &s : code.stabilizers()) space_.rows.push_back(parse_row(s, n));
        build_spaces();
        if (method_ == Method::Optimal) optimal_pauli(PauliState{});
        return;
    }

    std::vector<PauliRow> rows = {base};
    for (const std::string &s : code.stabilizers()) {
        const PauliRow g = parse_row(s, n);
        const size_t count = rows.size();
        for (size_t i = 0; i < count; i++) {
            PauliRow r = rows[i];
            r.multiply_by(g);
            rows.push_back(r);
        }
    }
    for (const PauliRow &r : rows) {
        Op op{0, 0, r.phase & 3};
        for (size_t q = 0; q < n; q++) {
            if (r.xbit(q)) op.x |= uint64_t(1) << q;
            if (r.zbit(q)) op.z |= uint64_t(1) << q;
        }
        ops_.push_back(op);
    }
    choose_policy();
}

void LossDecoder::choose_policy() {
    if (transmission_.empty()) return;
    // The ranked choices are a greedy heuristic and can do worse than the
    // paper's, so keep whichever policy succeeds most often at this
    // transmission (the first of equals, so a uniform transmission keeps the
    // paper's).
    std::vector<Policy> candidates = {Policy::Paper, Policy::Rank};
    if (is_pauli()) candidates.push_back(Policy::RankLeastReliableFirst);
    Policy best = Policy::Paper;
    double best_p = -1;
    for (Policy p : candidates) {
        policy_ = p;
        counts_.reset();
        leaves_.clear();
        pick_cache_.clear();
        const double sp = success_probability(transmission_);
        if (sp > best_p + 1e-12) {  // ignore rounding: a tie keeps the earlier policy
            best_p = sp;
            best = p;
        }
    }
    policy_ = best;
    counts_.reset();
    leaves_.clear();
    pick_cache_.clear();
}

std::string LossDecoder::method() const {
    switch (method_) {
    case Method::Enumerate: return "enumerate";
    case Method::Greedy: return "greedy";
    case Method::Optimal: return "optimal";
    }
    return "";
}

std::string LossDecoder::policy() const {
    if (method_ != Method::Enumerate) return method();
    switch (policy_) {
    case Policy::Paper: return "paper";
    case Policy::Rank: return "ranked";
    case Policy::RankLeastReliableFirst: return "ranked, least reliable first";
    }
    return "";
}

std::vector<std::string> LossDecoder::logical_operators() const {
    if (!is_pauli()) throw std::logic_error("Only a Pauli decoder has logical operators; use strategies().");
    if (method_ != Method::Enumerate) {
        throw std::logic_error("Only method 'enumerate' lists the logical operators; this decoder uses '" + method() +
                               "'.");
    }
    std::vector<std::string> out;
    for (const Op &op : ops_) out.push_back(op_string(op));
    return out;
}

std::vector<LossStrategy> LossDecoder::strategies() const {
    if (is_pauli()) throw std::logic_error("Only an arbitrary-basis decoder has strategies; use logical_operators().");
    if (method_ != Method::Enumerate) {
        throw std::logic_error("Only method 'enumerate' lists the strategies; this decoder uses '" + method() + "'.");
    }
    std::vector<LossStrategy> out;
    for (const Strat &s : strategies_) out.push_back(export_strategy(s));
    return out;
}

// ----- Pauli bases (Algorithm 1) -----

std::string LossDecoder::op_string(const Op &op) const {
    std::string s = (op.phase & 2) ? "-" : "+";
    for (size_t q = 0; q < code_.n(); q++) s += letter_at(op.x, op.z, q);
    return s;
}

bool LossDecoder::valid(const Op &op, const PauliState &s) const {
    const uint64_t support = op.support();
    if (support & s.lost) return false;
    return !(((op.x ^ s.mx) | (op.z ^ s.mz)) & s.measured & support);
}

LossDecoder::Choice LossDecoder::choose(const PauliState &s) const {
    Choice choice;
    choice.none = true;
    bool have_complete = false;
    // A fully measured operator is ranked by (weight, x, z); one still to be
    // finished by (qubits left to measure, weight, x, z), smallest first.
    auto less_complete = [](const Op &a, const Op &b) {
        const int wa = popcount64(a.support()), wb = popcount64(b.support());
        if (wa != wb) return wa < wb;
        if (a.x != b.x) return a.x < b.x;
        return a.z < b.z;
    };
    // With a transmission, an operator more likely to be completed comes
    // first. For a uniform transmission that is the one with fewer qubits
    // left, so the order is the same as without.
    auto less_pending = [&](const Op &a, const Op &b) {
        if (policy_ != Policy::Paper) {
            const double pa = completion(a.support() & ~s.measured), pb = completion(b.support() & ~s.measured);
            if (pa != pb) return pa > pb;
        }
        const int ra = popcount64(a.support() & ~s.measured), rb = popcount64(b.support() & ~s.measured);
        if (ra != rb) return ra < rb;
        return less_complete(a, b);
    };
    for (const Op &op : ops_) {
        if (!valid(op, s)) continue;
        if (!(op.support() & ~s.measured)) {
            if (!have_complete || less_complete(op, choice.op)) choice.op = op;
            have_complete = true;
            choice.none = false;
            choice.complete = true;
        } else if (!have_complete) {
            if (choice.none || less_pending(op, choice.op)) choice.op = op;
            choice.none = false;
        }
    }
    return choice;
}

LossDecoding LossDecoder::decode_pauli(const Oracle &oracle) const {
    PauliState s;
    LossDecoding d;
    while (true) {
        const Choice c = choose(s);
        if (c.none || c.complete) {
            d.finished = true;
            d.success = c.complete;
            if (c.complete) {
                d.logical_operator = op_string(c.op);
                d.operator_sign = (c.op.phase >> 1) & 1;
                for (size_t q = 0; q < code_.n(); q++) {
                    if (c.op.support() >> q & 1) d.operator_positions.push_back(q);
                }
            }
            return d;
        }
        // The next qubit of the operator: the lowest, or with a transmission
        // the least reliable (the lowest of those), so that a loss is found
        // before other qubits are committed to this operator.
        const uint64_t left = c.op.support() & ~s.measured;
        int q = lowest_bit(left);
        if (policy_ == Policy::RankLeastReliableFirst) {
            for (uint64_t m = left; m; m &= m - 1) {
                const int p = lowest_bit(m);
                if (transmission_[p] < transmission_[q]) q = p;
            }
        }
        const LossAttempt m{code_.qubits()[q], std::string(1, letter_at(c.op.x, c.op.z, q))};
        const int there = oracle(m);
        if (there < 0) {
            d.next = m;
            return d;
        }
        if (there) {
            s.measured |= uint64_t(1) << q;
            if (c.op.x >> q & 1) s.mx |= uint64_t(1) << q;
            if (c.op.z >> q & 1) s.mz |= uint64_t(1) << q;
            d.measured.push_back(m);
            d.measured_positions.push_back(q);
        } else {
            s.lost |= uint64_t(1) << q;
            d.lost.push_back(m.qubit);
        }
    }
}

// ----- Arbitrary basis (Algorithm 2, stabilizer pathfinding) -----

void LossDecoder::find_strategies() {
    const size_t n = code_.n(), N = n + 1;
    // Position 0 is the input, position j + 1 is code qubit j.
    std::vector<VertexIndex> order = {code_.inputs()[0]};
    for (VertexIndex q : code_.qubits()) order.push_back(q);
    using PauliBits = std::pair<uint64_t, uint64_t>;
    std::vector<PauliBits> group = {{0, 0}};
    for (const std::string &s : code_.graph_register().stabilizer_list()) {
        size_t start = 0;
        while (start < s.size() && (s[start] == '+' || s[start] == '-' || s[start] == 'i')) start++;
        const std::string body = s.substr(start);
        uint64_t gx = 0, gz = 0;
        for (size_t j = 0; j < N; j++) {
            const char c = body[order[j]];
            if (c == 'X' || c == 'Y') gx |= uint64_t(1) << j;
            if (c == 'Z' || c == 'Y') gz |= uint64_t(1) << j;
        }
        const size_t count = group.size();
        for (size_t i = 0; i < count; i++) group.push_back({group[i].first ^ gx, group[i].second ^ gz});
    }
    std::map<uint64_t, std::vector<PauliBits>> by_support;
    for (const auto &[x, z] : group) {
        if (x | z) by_support[x | z].push_back({x, z});
    }
    // Is it the product of two stabilizer elements on disjoint supports?
    auto trivial = [&](uint64_t x, uint64_t z) {
        const uint64_t supp = x | z;
        for (uint64_t sub = (supp - 1) & supp; sub; sub = (sub - 1) & supp) {
            auto it = by_support.find(sub);
            if (it == by_support.end()) continue;
            for (const auto &[ax, az] : it->second) {
                if (ax == (x & sub) && az == (z & sub)) return true;
            }
        }
        return false;
    };
    // X < Y < Z, the order in which the pairs of bases are tried.
    auto letter_index = [](uint64_t x, uint64_t z, size_t q) {
        const bool xb = (x >> q) & 1, zb = (z >> q) & 1;
        return xb ? (zb ? 1 : 0) : 2;
    };
    for (size_t t = 1; t <= n; t++) {
        const uint64_t others = ((uint64_t(1) << N) - 1) & ~(uint64_t(1) | (uint64_t(1) << t));
        std::map<std::pair<int, int>, std::vector<PauliBits>> buckets;
        for (const auto &[x, z] : group) {
            const uint64_t s = x | z;
            if (!(s & 1) || !((s >> t) & 1)) continue;
            if (trivial(x, z)) continue;
            buckets[{letter_index(x, z, 0), letter_index(x, z, t)}].push_back({x, z});
        }
        std::map<PauliBits, Strat> found;
        for (const auto &[k1, b1] : buckets) {
            for (const auto &[k2, b2] : buckets) {
                // Different letters on the input and on the target: they anticommute on both.
                if (!(k1 < k2 && k1.first != k2.first && k1.second != k2.second)) continue;
                for (const auto &[x1, z1] : b1) {
                    for (const auto &[x2, z2] : b2) {
                        if (((x1 & z2) ^ (z1 & x2)) & others) continue;
                        const PauliBits key = {(x1 | x2) & others, (z1 | z2) & others};
                        if (found.count(key)) continue;
                        Strat s;
                        s.target = t - 1;
                        s.x = key.first >> 1;
                        s.z = key.second >> 1;
                        s.support = s.x | s.z;
                        s.weight = popcount64(s.support);
                        s.c1x = (x1 & others) >> 1;
                        s.c1z = (z1 & others) >> 1;
                        s.c2x = (x2 & others) >> 1;
                        s.c2z = (z2 & others) >> 1;
                        found.emplace(key, s);
                    }
                }
            }
        }
        std::vector<Strat> list;
        for (const auto &kv : found) list.push_back(kv.second);
        std::sort(list.begin(), list.end(), [](const Strat &a, const Strat &b) {
            if (a.weight != b.weight) return a.weight < b.weight;
            if (a.x != b.x) return a.x < b.x;
            return a.z < b.z;
        });
        strategies_.insert(strategies_.end(), list.begin(), list.end());
    }
}

LossStrategy LossDecoder::export_strategy(const Strat &s) const {
    LossStrategy out;
    out.target = code_.qubits()[s.target];
    for (size_t q = 0; q < code_.n(); q++) {
        if (s.support >> q & 1) out.pattern.push_back({code_.qubits()[q], letter_at(s.x, s.z, q)});
    }
    for (size_t q = 0; q < code_.n(); q++) {
        out.checks.first += letter_at(s.c1x, s.c1z, q);
        out.checks.second += letter_at(s.c2x, s.c2z, q);
    }
    return out;
}

std::vector<size_t> LossDecoder::filter(const std::vector<size_t> &indices, uint64_t lost, uint64_t arb, uint64_t px,
                                        uint64_t pz) const {
    std::vector<size_t> out;
    const uint64_t done = px | pz;
    for (size_t i : indices) {
        const Strat &s = strategies_[i];
        if (s.support & (lost | arb)) continue;
        if ((lost >> s.target) & 1 || (done >> s.target) & 1) continue;
        // Compatible: no qubit where both measure a different Pauli.
        if (done & s.support & ((px ^ s.x) | (pz ^ s.z))) continue;
        out.push_back(i);
    }
    return out;
}

bool LossDecoder::any_left(const std::vector<size_t> &indices, uint64_t lost, uint64_t arb, uint64_t px,
                           uint64_t pz) const {
    const uint64_t done = px | pz;
    for (size_t i : indices) {
        const Strat &s = strategies_[i];
        if (s.support & (lost | arb)) continue;
        if ((lost >> s.target) & 1 || (done >> s.target) & 1) continue;
        if (done & s.support & ((px ^ s.x) | (pz ^ s.z))) continue;
        return true;
    }
    return false;
}

const std::vector<size_t> &LossDecoder::remaining(const ArbState &s) const {
    auto it = remaining_cache_.find(s);
    if (it == remaining_cache_.end()) {
        std::vector<size_t> all(strategies_.size());
        for (size_t i = 0; i < all.size(); i++) all[i] = i;
        it = remaining_cache_.emplace(s, filter(all, s.lost, s.arb, s.px, s.pz)).first;
    }
    return it->second;
}

/* The best strategy, among those of the current target if there is one: the
fewest qubits whose loss would leave no strategy, then the least weight, then the
fewest X or Y measurements. Ties go to the last in the order of strategies, as in
LTdecode. If the current target has no strategy left, the first one left. */
size_t LossDecoder::pick(const ArbState &s, int current) const {
    const auto key = std::make_pair(s, current);
    auto cached = pick_cache_.find(key);
    if (cached != pick_cache_.end()) return cached->second;
    const std::vector<size_t> &rem = remaining(s);
    const uint64_t done = s.px | s.pz;
    size_t best = rem[0];
    const int start = int(code_.n()) + 1;
    std::tuple<int, int, int> lowest(start, start, start);
    std::map<size_t, std::vector<size_t>> sub_cache;
    // With a transmission: ranked by (losses it can't survive, -probability
    // that the target and the pattern are all there, weight, X count). For a
    // uniform transmission the probability falls with the weight, so the
    // order is the same as without.
    const bool by_transmission = policy_ != Policy::Paper;
    std::tuple<int, double, int, int> lowest_t(start, 1.0, start, start);
    for (size_t i : rem) {
        const Strat &st = strategies_[i];
        if (current >= 0 && (int)st.target != current) continue;
        // Only a strategy at least as good on the second key can win.
        if (!by_transmission && st.weight > std::get<1>(lowest)) continue;
        const double p = by_transmission ? completion(st.support | (uint64_t(1) << st.target)) : 0.0;
        if (by_transmission && -p > std::get<1>(lowest_t)) continue;
        auto sub = sub_cache.find(st.target);
        if (sub == sub_cache.end()) {
            sub = sub_cache.emplace(st.target, filter(rem, s.lost, s.arb | (uint64_t(1) << st.target), s.px, s.pz))
                      .first;
        }
        int not_tolerant = 0;
        for (uint64_t m = st.support & ~done; m; m &= m - 1) {
            const uint64_t q = uint64_t(1) << lowest_bit(m);
            if (!any_left(sub->second, s.lost | q, s.arb | (uint64_t(1) << st.target), s.px, s.pz)) not_tolerant++;
        }
        if (by_transmission) {
            const std::tuple<int, double, int, int> score(not_tolerant, -p, st.weight, popcount64(st.x));
            if (score <= lowest_t) {
                best = i;
                lowest_t = score;
            }
            continue;
        }
        const std::tuple<int, int, int> score(not_tolerant, st.weight, popcount64(st.x));
        if (score <= lowest) {
            best = i;
            lowest = score;
        }
    }
    pick_cache_.emplace(key, best);
    return best;
}

LossDecoding LossDecoder::decode_arbitrary(const Oracle &oracle) const {
    LossDecoding d;
    ArbState st;
    const std::vector<size_t> *rem = &remaining(st);
    if (rem->empty()) {
        d.finished = true;
        return d;
    }
    int current = -1;
    const Strat *strat = &strategies_[pick(st, current)];
    current = (int)strat->target;
    bool target_measured = false, done = false, ok = false;

    auto bit = [](uint64_t mask, int q) { return (mask >> q) & 1; };
    auto finished = [&]() {
        if (!((st.px ^ strat->x) & strat->support) && !((st.pz ^ strat->z) & strat->support) &&
            bit(st.arb, current)) {
            done = true;
            ok = true;
        } else if (rem->empty()) {
            done = true;
            ok = false;
        } else {
            done = false;
            ok = false;
        }
    };
    auto attempt = [&](size_t pos, const std::string &basis) {
        const LossAttempt m{code_.qubits()[pos], basis};
        const int there = oracle(m);
        if (there < 0) {
            d.next = m;
            throw NeedOutcome();
        }
        const bool succeeded = there;
        if (succeeded) {
            d.measured.push_back(m);
        } else {
            d.lost.push_back(m.qubit);
        }
        return succeeded;
    };
    auto repick = [&]() {
        strat = &strategies_[pick(st, current)];
        current = (int)strat->target;
    };

    try {
        while (!done) {
            while (!target_measured) {
                repick();
                if (bit(st.arb, current)) {
                    target_measured = true;
                } else {
                    if (attempt(current, "arbitrary")) {
                        st.arb |= uint64_t(1) << current;
                        target_measured = true;
                    } else {
                        st.lost |= uint64_t(1) << current;
                    }
                    rem = &remaining(st);
                }
                finished();
                if (!rem->empty()) {
                    repick();
                    target_measured = bit(st.arb, current);
                }
                if (done) break;
            }
            if (done) break;
            const int q = lowest_bit(strat->support & ~(st.px | st.pz));
            const std::string letter(1, letter_at(strat->x, strat->z, q));
            if (attempt(q, letter)) {
                st.px |= strat->x & (uint64_t(1) << q);
                st.pz |= strat->z & (uint64_t(1) << q);
            } else {
                st.lost |= uint64_t(1) << q;
            }
            rem = &remaining(st);
            if (!rem->empty()) {
                repick();
                target_measured = bit(st.arb, current);
            }
            finished();
        }
    } catch (const NeedOutcome &) {
        return d;
    }
    d.finished = true;
    d.success = ok;
    if (ok) d.strategy = export_strategy(*strat);
    return d;
}

// ----- Shared -----

LossDecoding LossDecoder::decode_with(const Oracle &oracle) const {
    if (method_ != Method::Enumerate) {
        return is_pauli() ? decode_pauli_linear(oracle) : decode_arbitrary_linear(oracle);
    }
    return is_pauli() ? decode_pauli(oracle) : decode_arbitrary(oracle);
}

LossDecoding LossDecoder::decode(const std::vector<bool> &outcomes) const {
    size_t used = 0;
    LossDecoding d = decode_with([&](const LossAttempt &) { return used < outcomes.size() ? int(outcomes[used++]) : -1; });
    if (d.finished && used != outcomes.size()) {
        throw std::invalid_argument("Decoding finished after " + std::to_string(used) + " measurements but " +
                                    std::to_string(outcomes.size()) + " outcomes were given.");
    }
    return d;
}

size_t LossDecoder::position(VertexIndex v) const {
    const std::vector<VertexIndex> &qs = code_.qubits();
    const auto it = std::lower_bound(qs.begin(), qs.end(), v);
    if (it == qs.end() || *it != v) throw std::logic_error("Vertex " + std::to_string(v) + " is not a code qubit.");
    return size_t(it - qs.begin());
}

double LossDecoder::completion(uint64_t mask) const {
    double p = 1.0;
    for (; mask; mask &= mask - 1) p *= transmission_[lowest_bit(mask)];
    return p;
}

LossDecoding LossDecoder::sample(double transmission, uint64_t seed) const {
    if (!(transmission >= 0 && transmission <= 1)) throw std::invalid_argument("transmission must be in [0, 1].");
    return sample(std::vector<double>(code_.n(), transmission), seed);
}

LossDecoding LossDecoder::sample(const std::vector<double> &transmission, uint64_t seed) const {
    if (transmission.size() != code_.n()) {
        throw std::invalid_argument("Expected one transmission per code qubit (" + std::to_string(code_.n()) +
                                    "), got " + std::to_string(transmission.size()) + ".");
    }
    for (double t : transmission) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
    uint64_t state = seed;
    // One draw per attempt: 53 random bits scaled by 2^-53, exact, so the shots are the same on every platform.
    return decode_with([&](const LossAttempt &a) {
        const double u = double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
        return int(u < transmission[position(a.qubit)]);
    });
}

uint64_t LossDecoder::shot_seed(uint64_t seed, uint64_t shot) {
    uint64_t state = seed ^ (0x632be59bd9b4e019ULL * (shot + 1));
    return splitmix64(state);
}

std::vector<uint8_t> LossDecoder::sample_shots(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                               uint64_t first_shot) const {
    if (transmission.size() != code_.n()) {
        throw std::invalid_argument("Expected one transmission per code qubit (" + std::to_string(code_.n()) +
                                    "), got " + std::to_string(transmission.size()) + ".");
    }
    for (double t : transmission) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
    std::vector<uint8_t> out(shots);
    for (size_t i = 0; i < shots; i++) out[i] = sample(transmission, shot_seed(seed, first_shot + i)).success;
    return out;
}

LossRun LossDecoder::run(GraphRegister &reg, const std::vector<uint8_t> &lost, const LossRun *resume,
                         size_t max_attempts) const {
    for (VertexIndex v : code_.qubits()) {
        if (v >= reg.num_qubits()) {
            throw std::invalid_argument("The register has " + std::to_string(reg.num_qubits()) +
                                        " qubits; code qubit " + std::to_string(v) + " is not one of them.");
        }
    }
    LossRun r = resume ? *resume : LossRun{};
    // Replay the attempts of `resume`, then make up to max_attempts new ones on the register.
    size_t replayed = 0, attempts = 0;
    r.decoding = decode_with([&](const LossAttempt &a) {
        if (replayed < r.outcomes.size()) return int(r.outcomes[replayed++]);
        if (attempts == max_attempts) return -1;
        attempts++;
        const bool there = !(a.qubit < lost.size() && lost[a.qubit]);
        if (there) {
            if (a.basis == "arbitrary") {
                r.results.push_back(-1);
            } else {
                const LocCliffOp b = a.basis == "X" ? lco_X : a.basis == "Y" ? lco_Y : lco_Z;
                r.results.push_back(reg.measure(a.qubit, b));
                r.circuit.instructions.push_back(*a.instruction());
            }
        }
        r.outcomes.push_back(there);
        replayed++;
        return int(there);
    });
    if (r.decoding.finished && replayed != r.outcomes.size()) {
        throw std::invalid_argument("The run to resume has more attempts than its decoding.");
    }
    r.logical_outcome.reset();
    if (r.decoding.finished && r.decoding.success && is_pauli()) {
        r.logical_outcome = r.decoding.logical_outcome(r.results);
    }
    return r;
}

void LossDecoder::walk_tree() const {
    if (counts_) return;
    std::map<std::pair<size_t, size_t>, uint64_t> counts;
    std::vector<std::pair<uint64_t, uint64_t>> leaves;
    std::vector<std::vector<bool>> stack = {{}};
    while (!stack.empty()) {
        std::vector<bool> outcomes = std::move(stack.back());
        stack.pop_back();
        const LossDecoding d = decode(outcomes);
        if (!d.finished) {
            outcomes.push_back(true);
            stack.push_back(outcomes);
            outcomes.back() = false;
            stack.push_back(std::move(outcomes));
        } else if (d.success) {
            uint64_t ok = 0, gone = 0;
            for (const LossAttempt &m : d.measured) ok |= uint64_t(1) << position(m.qubit);
            for (VertexIndex v : d.lost) gone |= uint64_t(1) << position(v);
            if ((ok & gone) || size_t(popcount64(ok) + popcount64(gone)) != outcomes.size()) {
                throw std::logic_error("A decoding attempted a qubit twice.");
            }
            counts[{d.measured.size(), d.lost.size()}]++;
            leaves.push_back({ok, gone});
        }
    }
    std::sort(leaves.begin(), leaves.end());
    leaves_ = std::move(leaves);
    counts_ = std::move(counts);
}

std::optional<size_t> LossDecoder::loss_distance(std::optional<size_t> max_losses) const {
    const size_t limit = std::min(max_losses.value_or(code_.n()), code_.n());
    for (size_t budget = 0; budget <= limit; budget++) {
        // Every path of the decision tree with at most `budget` losses: does one end in failure?
        std::vector<std::pair<std::vector<bool>, size_t>> stack = {{{}, 0}};
        while (!stack.empty()) {
            auto [outcomes, losses] = std::move(stack.back());
            stack.pop_back();
            const LossDecoding d = decode(outcomes);
            if (d.finished) {
                if (!d.success) return losses;
                continue;
            }
            if (losses < budget) {
                std::vector<bool> lost = outcomes;
                lost.push_back(false);
                stack.push_back({std::move(lost), losses + 1});
            }
            outcomes.push_back(true);
            stack.push_back({std::move(outcomes), losses});
        }
    }
    return std::nullopt;
}

const std::map<std::pair<size_t, size_t>, uint64_t> &LossDecoder::outcome_counts() const {
    walk_tree();
    return *counts_;
}

std::vector<std::pair<std::vector<VertexIndex>, std::vector<VertexIndex>>> LossDecoder::success_leaves() const {
    walk_tree();
    auto vertices = [&](uint64_t mask) {
        std::vector<VertexIndex> out;
        for (; mask; mask &= mask - 1) out.push_back(code_.qubits()[lowest_bit(mask)]);
        return out;
    };
    std::vector<std::pair<std::vector<VertexIndex>, std::vector<VertexIndex>>> out;
    for (const auto &[ok, gone] : leaves_) out.push_back({vertices(ok), vertices(gone)});
    return out;
}

std::map<std::vector<VertexIndex>, int64_t> LossDecoder::success_polynomial() const {
    walk_tree();
    // prod(eta, ok) * prod(1 - eta, gone) = sum over subsets S of gone of (-1)^|S| prod(eta, ok | S).
    std::map<uint64_t, int64_t> terms;
    for (const auto &[ok, gone] : leaves_) {
        for (uint64_t sub = gone;; sub = (sub - 1) & gone) {
            terms[ok | sub] += (popcount64(sub) & 1) ? -1 : 1;
            if (!sub) break;
        }
    }
    std::map<std::vector<VertexIndex>, int64_t> out;
    for (const auto &[mask, c] : terms) {
        if (!c) continue;
        std::vector<VertexIndex> mono;
        for (uint64_t m = mask; m; m &= m - 1) mono.push_back(code_.qubits()[lowest_bit(m)]);
        out[mono] = c;
    }
    return out;
}

double LossDecoder::success_probability(double eta) const {
    if (!(eta >= 0 && eta <= 1)) throw std::invalid_argument("transmission must be in [0, 1].");
    double total = 0;
    for (const auto &[key, leaves] : outcome_counts()) {
        total += double(leaves) * power(eta, key.first) * power(1 - eta, key.second);
    }
    return total;
}

double LossDecoder::success_probability(const std::vector<double> &eta) const {
    if (eta.size() != code_.n()) {
        throw std::invalid_argument("Expected one transmission per code qubit (" + std::to_string(code_.n()) +
                                    "), got " + std::to_string(eta.size()) + ".");
    }
    for (double t : eta) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
    walk_tree();
    double total = 0;
    for (const auto &[ok, gone] : leaves_) {
        double p = 1.0;
        for (uint64_t m = ok; m; m &= m - 1) p *= eta[lowest_bit(m)];
        for (uint64_t m = gone; m; m &= m - 1) p *= 1 - eta[lowest_bit(m)];
        total += p;
    }
    return total;
}

std::optional<double> LossDecoder::break_even_loss() const {
    auto gain = [&](double eta) { return success_probability(eta) - eta; };
    const int steps = 4096;
    // Just below full transmission a code that tolerates a loss does better than a bare qubit.
    double hi = 1.0 - 1.0 / steps;
    if (!(gain(hi) > 1e-12)) return std::nullopt;
    double lo = 0;
    bool found = false;
    for (int i = steps - 2; i >= 1; i--) {
        const double eta = double(i) / steps;
        if (gain(eta) < 0) {
            lo = eta;
            found = true;
            break;
        }
        hi = eta;
    }
    if (!found) return 1.0;
    for (int i = 0; i < 60; i++) {
        const double mid = 0.5 * (lo + hi);
        (gain(mid) < 0 ? lo : hi) = mid;
    }
    return 1.0 - 0.5 * (lo + hi);
}

} // namespace graphsim
