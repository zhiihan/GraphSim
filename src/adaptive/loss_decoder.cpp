// loss_decoder.cpp
//
// See loss_decoder.h. GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/loss_decoder.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace graphsim {

namespace {

using gf2::letter_at;
using gf2::lowest_bit;
using gf2::popcount64;
using gf2::splitmix64;
using gf2::parse_row;

// base^exponent by repeated multiplication, so the result is the same on every platform.
double power(double base, size_t exponent) {
    double r = 1.0;
    for (size_t i = 0; i < exponent; i++) r *= base;
    return r;
}

} // namespace

std::optional<Instruction> LossAction::instruction() const {
    if (basis == "arbitrary") return std::nullopt;
    Circuit c;
    c.append(basis == "Z" ? "M" : "M" + basis, {GateTarget::qubit(qubit)}, {});
    return c.instructions[0];
}

LossDecoder::LossDecoder(const GraphCode &code, const std::string &basis, size_t logical,
                         const std::vector<double> &transmission, const std::string &method,
                         const std::vector<PauliNoise> &pauli, const std::vector<BasisRates> &rates)
    : code_(code), basis_(basis), logical_(logical), transmission_(transmission), rates_(rates) {
    if (!rates.empty()) {
        if (!transmission.empty() || !pauli.empty() || rates.size() != code.n()) {
            throw std::invalid_argument("Rates by basis need one entry per code qubit, and no other noise.");
        }
        for (const BasisRates &r : rates) {
            transmission_.push_back((r.arrive[0] + r.arrive[1] + r.arrive[2]) / 3);
            for (double f : r.flip) noisy_ = noisy_ || f > 0;
            for (double f : r.error) noisy_ = noisy_ || (f > 0 && basis == "arbitrary");
        }
    }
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
    if (method_ == Method::Optimal && transmission_.empty()) {
        throw std::invalid_argument("The optimal policy depends on the transmission: pass one.");
    }
    const size_t n = code.n();
    if (!transmission_.empty()) check_transmission(transmission_);
    set_pauli(pauli);
    std::vector<PauliRow> gens;
    for (const std::string &s : code.stabilizers()) gens.push_back(parse_row(s, n));
    stabilizers_ = gf2::PauliCoset(PauliRow(n), gens, n);
    if (!is_pauli()) {
        if (code.k() != 1) {
            throw std::invalid_argument(
                "An arbitrary-basis measurement needs a code with one logical qubit, this one has " +
                std::to_string(code.k()) + ".");
        }
        // Every decoder has the coset, for its states and the greedy and optimal policies.
        coset_ = register_group();
        logical_x_ = gf2::PauliCoset(parse_row(code.logical_x()[0], n), gens, n);
        logical_z_ = gf2::PauliCoset(parse_row(code.logical_z()[0], n), gens, n);
        if (method_ != Method::Enumerate) {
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
    coset_ = gf2::PauliCoset(base, gens, n);
    if (method_ != Method::Enumerate) {
        if (method_ == Method::Optimal) optimal_pauli(PauliState{});
        return;
    }

    std::vector<PauliRow> rows = {base};
    for (const PauliRow &g : gens) {
        const size_t count = rows.size();
        for (size_t i = 0; i < count; i++) {
            PauliRow r = rows[i];
            r.multiply_by(g);
            rows.push_back(r);
        }
    }
    for (const PauliRow &r : rows) {
        const gf2::Bits b = gf2::to_bits(r, n);
        ops_.push_back({b.x, b.z, r.phase & 3});
    }
    choose_policy();
}

void LossDecoder::choose_policy() {
    if (transmission_.empty()) return;
    // The ranked choices are a greedy heuristic and can do worse than the
    // paper's, so keep whichever policy succeeds most often at this
    // transmission (the first of equals, so a uniform transmission keeps the
    // paper's).
    // Checks never change whether a measurement succeeds, so leave them out of this comparison.
    const bool noisy = std::exchange(noisy_, false);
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
    noisy_ = noisy;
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

LossDecoder::Next LossDecoder::next_enumerate_pauli(const Masks &ms) const {
    const PauliState s = ms.pauli();
    Next next;
    const Choice c = choose(s);
    if (c.none || c.complete) {
        next.finished = true;
        next.success = c.complete;
        if (c.complete) next.op = c.op;
        return next;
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
    next.qubit = q;
    next.basis = letter_at(c.op.x, c.op.z, size_t(q));
    return next;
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

/* Algorithm 2 as LTdecode runs it, one attempt at a time. A strategy is
picked for the current target (or a new target when it has none left); the
target is measured first, then the strategy's qubits, and after every attempt
the strategy is picked again. mem.resume says which kind of attempt was made
last, since the two go on in slightly different orders. */
LossDecoder::Next LossDecoder::next_enumerate_arbitrary(const Masks &ms, Memory &mem) const {
    using Resume = Memory::Resume;
    const ArbState st = ms.arbitrary();
    const std::vector<size_t> &rem = remaining(st);
    auto bit = [](uint64_t mask, int q) { return bool((mask >> q) & 1); };
    auto repick = [&]() {
        mem.strat = pick(st, mem.current);
        mem.current = int(strategies_[mem.strat].target);
    };
    // 1: the current strategy is complete; 0: no strategy is left; -1: go on.
    auto finished = [&]() {
        const Strat &s = strategies_[mem.strat];
        if (!((st.px ^ s.x) & s.support) && !((st.pz ^ s.z) & s.support) && bit(st.arb, mem.current)) return 1;
        return rem.empty() ? 0 : -1;
    };
    auto end = [&](int result) {
        Next next;
        next.finished = true;
        next.success = result == 1;
        if (next.success) next.strategy = export_strategy(strategies_[mem.strat]);
        return next;
    };
    switch (mem.resume) {
    case Resume::Start:
        if (rem.empty()) return end(0);
        mem.current = -1;
        repick();
        mem.target_measured = false;
        break;
    case Resume::AfterTarget: {
        const int r = finished();
        if (!rem.empty()) {
            repick();
            mem.target_measured = bit(st.arb, mem.current);
        }
        if (r >= 0) return end(r);
        break;
    }
    case Resume::AfterPattern: {
        if (!rem.empty()) {
            repick();
            mem.target_measured = bit(st.arb, mem.current);
        }
        const int r = finished();
        if (r >= 0) return end(r);
        break;
    }
    }
    while (true) {
        if (!mem.target_measured) {
            repick();
            if (!bit(st.arb, mem.current)) {
                mem.resume = Resume::AfterTarget;
                Next next;
                next.qubit = mem.current;
                next.basis = 'A';
                return next;
            }
            mem.target_measured = true;
            const int r = finished();
            if (!rem.empty()) {
                repick();
                mem.target_measured = bit(st.arb, mem.current);
            }
            if (r >= 0) return end(r);
            continue;
        }
        const Strat &s = strategies_[mem.strat];
        const uint64_t left = s.support & ~(st.px | st.pz);
        if (!left) {
            // Complete, with its target measured: it has succeeded.
            const int r = finished();
            return end(r >= 0 ? r : 0);
        }
        const int q = lowest_bit(left);
        mem.resume = Resume::AfterPattern;
        Next next;
        next.qubit = q;
        next.basis = letter_at(s.x, s.z, size_t(q));
        return next;
    }
}

// ----- Shared -----

LossDecoder::State LossDecoder::decode(const std::vector<bool> &outcomes) const {
    State s = initial_state();
    size_t used = 0;
    follow(s, [&](const LossAction &) { return bool(outcomes[used++]); }, outcomes.size());
    if (used != outcomes.size()) {
        throw std::invalid_argument("Decoding finished after " + std::to_string(used) + " attempts but " +
                                    std::to_string(outcomes.size()) + " outcomes were given.");
    }
    return s;
}

void LossDecoder::check_transmission(const std::vector<double> &transmission) const {
    if (transmission.size() != code_.n()) {
        throw std::invalid_argument("Expected one transmission per code qubit (" + std::to_string(code_.n()) +
                                    "), got " + std::to_string(transmission.size()) + ".");
    }
    for (double t : transmission) {
        if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Every transmission must be in [0, 1].");
    }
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

// Whether each attempt's qubit is there. One draw per attempt: 53 random bits scaled by 2^-53, exact, so the
// shots are the same on every platform.
LossDecoder::Oracle LossDecoder::draw(const std::vector<double> &transmission, uint64_t &rng) const {
    return [this, &transmission, &rng](const LossAction &a) {
        return gf2::uniform(rng) < transmission[position(a.qubit)];
    };
}

double LossDecoder::completion(uint64_t mask, const Op &letters) const {
    if (rates_.empty()) return completion(mask);
    double p = 1.0;
    for (; mask; mask &= mask - 1) {
        const size_t q = size_t(lowest_bit(mask));
        p *= arrival(q, letter_at(letters.x, letters.z, q));
    }
    return p;
}

double LossDecoder::completion(uint64_t pending, const gf2::Bits &pattern, size_t target) const {
    if (rates_.empty()) return completion(pending);
    const uint64_t t = uint64_t(1) << target;
    const double p = completion(pending & ~t, Op{pattern.x, pattern.z, 0});
    return pending & t ? p * arrival(target, 'A') : p;
}

LossDecoder::State LossDecoder::sample(double transmission, uint64_t seed) const {
    return sample(std::vector<double>(code_.n(), transmission), seed);
}

LossDecoder::State LossDecoder::sample(const std::vector<double> &transmission, uint64_t seed) const {
    check_transmission(transmission);
    State s = initial_state();
    follow(s, draw(transmission, seed));
    return s;
}

uint64_t LossDecoder::shot_seed(uint64_t seed, uint64_t shot) {
    uint64_t state = seed ^ (0x632be59bd9b4e019ULL * (shot + 1));
    return splitmix64(state);
}

std::vector<uint8_t> LossDecoder::sample_shots(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                               uint64_t first_shot) const {
    check_transmission(transmission);
    std::vector<uint8_t> out(shots);
    for (size_t i = 0; i < shots; i++) {
        State s = initial_state();
        uint64_t rng = shot_seed(seed, first_shot + i);
        out[i] = follow(s, draw(transmission, rng)).success;
    }
    return out;
}

std::pair<LossDecoder::State, std::vector<int>> LossDecoder::run(GraphRegister &reg, const std::vector<uint8_t> &lost,
                                                                 const State &state, size_t max_attempts) const {
    for (VertexIndex v : code_.qubits()) {
        if (v >= reg.num_qubits()) {
            throw std::invalid_argument("The register has " + std::to_string(reg.num_qubits()) +
                                        " qubits; code qubit " + std::to_string(v) + " is not one of them.");
        }
    }
    if (state.dec_ != this) throw std::invalid_argument("The state belongs to another decoder.");
    State s = state;
    std::vector<int> results;
    follow(s, [&](const LossAction &a) {
        if (a.qubit < lost.size() && lost[a.qubit]) return false;
        if (a.basis != "arbitrary") {
            results.push_back(reg.measure(a.qubit, a.basis == "X" ? lco_X : a.basis == "Y" ? lco_Y : lco_Z));
        }
        return true;
    }, max_attempts);
    return {std::move(s), std::move(results)};
}

void LossDecoder::walk_tree() const {
    if (counts_) return;
    std::map<std::pair<size_t, size_t>, uint64_t> counts;
    std::vector<std::pair<uint64_t, uint64_t>> leaves;
    std::vector<State> stack = {initial_state()};
    while (!stack.empty()) {
        State s = std::move(stack.back());
        stack.pop_back();
        const Next next = policy_next(method_, s.m_, s.mem_);
        if (!next.finished) {
            stack.push_back(s);
            stack.back().advance(next, true);
            s.advance(next, false);
            stack.push_back(std::move(s));
        } else if (next.success) {
            const uint64_t ok = s.m_.arb | s.m_.px | s.m_.pz, gone = s.m_.lost;
            if ((ok & gone) || size_t(popcount64(ok) + popcount64(gone)) != s.history_.size()) {
                throw std::logic_error("A decoding attempted a qubit twice.");
            }
            counts[{size_t(popcount64(ok)), size_t(popcount64(gone))}]++;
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
        std::vector<State> stack = {initial_state()};
        while (!stack.empty()) {
            State s = std::move(stack.back());
            stack.pop_back();
            const size_t losses = size_t(popcount64(s.m_.lost));
            const Next next = policy_next(method_, s.m_, s.mem_);
            if (next.finished) {
                if (!next.success) return losses;
                continue;
            }
            if (losses < budget) {
                stack.push_back(s);
                stack.back().advance(next, false);
            }
            s.advance(next, true);
            stack.push_back(std::move(s));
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
    check_transmission(eta);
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
