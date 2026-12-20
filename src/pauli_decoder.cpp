// pauli_decoder.cpp
//
// See pauli_decoder.h. GPL-2.0-or-later, like the rest of GraphSim.

#include "pauli_decoder.h"

#include <algorithm>
#include <stdexcept>

namespace graphsim {

namespace {

int popcount32(uint32_t v) {
    int c = 0;
    for (; v; v &= v - 1) c++;
    return c;
}

int lowest_bit(uint32_t v) {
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
    for (size_t q = 0; i < s.size(); i++, q++) row.set(q, s[i] == 'I' ? 'I' : s[i]);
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

char letter_of(uint32_t x, uint32_t z, size_t q) {
    bool xb = (x >> q) & 1, zb = (z >> q) & 1;
    return xb ? (zb ? 'Y' : 'X') : 'Z';
}

} // namespace

int PauliDecoding::logical_outcome(const std::vector<int> &results) const {
    if (!finished || !success) throw std::logic_error("The decoding has not succeeded, so it has no logical outcome.");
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

PauliDecoder::PauliDecoder(const GraphCode &code, char pauli, size_t logical)
    : code_(code), pauli_(pauli), logical_(logical) {
    if (pauli != 'X' && pauli != 'Y' && pauli != 'Z') {
        throw std::invalid_argument(std::string("The logical Pauli must be 'X', 'Y' or 'Z', not '") + pauli + "'.");
    }
    if (logical >= code.k()) {
        throw std::invalid_argument("Logical qubit " + std::to_string(logical) + " is out of range for a code with " +
                                    std::to_string(code.k()) + " logical qubits.");
    }
    if (code.n() > kMaxCodeQubits) {
        throw std::invalid_argument("PauliDecoder is limited to " + std::to_string(kMaxCodeQubits) +
                                    " code qubits, the code has " + std::to_string(code.n()) + ".");
    }
    const size_t n = code.n();
    PauliRow base = parse_row(code.logical_x()[logical], n);
    PauliRow lz = parse_row(code.logical_z()[logical], n);
    if (pauli == 'Z') {
        base = lz;
    } else if (pauli == 'Y') {
        base.multiply_by(lz);  // X Z = -i Y
        base.phase = (base.phase + 1) & 3;
    }
    if (base.phase & 1) throw std::logic_error("The logical Y operator came out anti-Hermitian.");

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
            if (r.xbit(q)) op.x |= uint32_t(1) << q;
            if (r.zbit(q)) op.z |= uint32_t(1) << q;
        }
        ops_.push_back(op);
    }
}

std::vector<std::string> PauliDecoder::logical_operators() const {
    std::vector<std::string> out;
    for (const Op &op : ops_) out.push_back(op_string(op));
    return out;
}

std::string PauliDecoder::op_string(const Op &op) const {
    std::string s = (op.phase & 2) ? "-" : "+";
    for (size_t q = 0; q < code_.n(); q++) {
        s += (op.support() >> q & 1) ? letter_of(op.x, op.z, q) : 'I';
    }
    return s;
}

bool PauliDecoder::valid(const Op &op, const State &s) const {
    const uint32_t support = op.support();
    if (support & s.lost) return false;
    return !(((op.x ^ s.mx) | (op.z ^ s.mz)) & s.measured & support);
}

PauliDecoder::Choice PauliDecoder::choose(const State &s) const {
    Choice choice;
    choice.none = true;
    bool have_complete = false;
    // Keys: a fully measured operator by (weight, x, z); one still to be
    // finished by (qubits left to measure, weight, x, z), all smallest first.
    auto less_complete = [](const Op &a, const Op &b) {
        const int wa = popcount32(a.support()), wb = popcount32(b.support());
        if (wa != wb) return wa < wb;
        if (a.x != b.x) return a.x < b.x;
        return a.z < b.z;
    };
    auto less_pending = [&](const Op &a, const Op &b) {
        const int ra = popcount32(a.support() & ~s.measured), rb = popcount32(b.support() & ~s.measured);
        if (ra != rb) return ra < rb;
        return less_complete(a, b);
    };
    for (const Op &op : ops_) {
        if (!valid(op, s)) continue;
        const bool complete = !(op.support() & ~s.measured);
        if (complete) {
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

PauliDecoding PauliDecoder::decode(const std::vector<bool> &outcomes) const {
    State s;
    PauliDecoding d;
    std::vector<size_t> measured_positions;
    size_t used = 0;
    while (true) {
        const Choice c = choose(s);
        if (c.none || c.complete) {
            if (used != outcomes.size()) {
                throw std::invalid_argument("Decoding finished after " + std::to_string(used) +
                                            " measurements but " + std::to_string(outcomes.size()) +
                                            " outcomes were given.");
            }
            d.finished = true;
            d.success = c.complete;
            if (c.complete) {
                d.logical_operator = op_string(c.op);
                d.operator_sign = (c.op.phase >> 1) & 1;
                for (size_t q = 0; q < code_.n(); q++) {
                    if (c.op.support() >> q & 1) d.operator_positions.push_back(q);
                }
            }
            d.measured_positions = measured_positions;
            return d;
        }
        const int q = lowest_bit(c.op.support() & ~s.measured);
        const PauliMeasurement m{code_.qubits()[q], letter_of(c.op.x, c.op.z, q)};
        if (used == outcomes.size()) {
            d.next = m;
            d.measured_positions = measured_positions;
            return d;
        }
        if (outcomes[used++]) {
            s.measured |= uint32_t(1) << q;
            if (c.op.x >> q & 1) s.mx |= uint32_t(1) << q;
            if (c.op.z >> q & 1) s.mz |= uint32_t(1) << q;
            d.measured.push_back(m);
            measured_positions.push_back(q);
        } else {
            s.lost |= uint32_t(1) << q;
            d.lost.push_back(m.qubit);
        }
    }
}

PauliDecoding PauliDecoder::sample(double transmission, uint64_t seed) const {
    if (!(transmission >= 0 && transmission <= 1)) throw std::invalid_argument("transmission must be in [0, 1].");
    uint64_t state = seed;
    std::vector<bool> outcomes;
    while (true) {
        PauliDecoding d = decode(outcomes);
        if (d.finished) return d;
        // 53 random bits scaled by 2^-53: exact, so the shots are the same on every platform.
        const double u = double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
        outcomes.push_back(u < transmission);
    }
}

void PauliDecoder::walk(State s, size_t successes, size_t losses,
                        std::map<std::pair<size_t, size_t>, uint64_t> &out) const {
    const Choice c = choose(s);
    if (c.none) return;
    if (c.complete) {
        out[{successes, losses}]++;
        return;
    }
    const int q = lowest_bit(c.op.support() & ~s.measured);
    State ok = s;
    ok.measured |= uint32_t(1) << q;
    if (c.op.x >> q & 1) ok.mx |= uint32_t(1) << q;
    if (c.op.z >> q & 1) ok.mz |= uint32_t(1) << q;
    walk(ok, successes + 1, losses, out);
    State lost = s;
    lost.lost |= uint32_t(1) << q;
    walk(lost, successes, losses + 1, out);
}

const std::map<std::pair<size_t, size_t>, uint64_t> &PauliDecoder::outcome_counts() const {
    if (!counts_) {
        std::map<std::pair<size_t, size_t>, uint64_t> out;
        walk(State(), 0, 0, out);
        counts_ = std::move(out);
    }
    return *counts_;
}

double PauliDecoder::success_probability(double eta) const {
    if (!(eta >= 0 && eta <= 1)) throw std::invalid_argument("transmission must be in [0, 1].");
    double total = 0;
    for (const auto &[key, leaves] : outcome_counts()) {
        total += double(leaves) * power(eta, key.first) * power(1 - eta, key.second);
    }
    return total;
}

std::optional<double> PauliDecoder::break_even_loss() const {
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
