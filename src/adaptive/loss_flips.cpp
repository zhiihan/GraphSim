// loss_flips.cpp
//
// LossDecoder with Pauli noise: the checks measured after the logical
// operator, and the maximum-likelihood correction of the outcome (Bell et al.,
// Sec. III and Appendix A 2). See loss_decoder.h and flips.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/loss_decoder.h"

#include <algorithm>
#include <stdexcept>

#include "adaptive/flips.h"

namespace graphsim {

namespace {

using gf2::letter_at;
using gf2::lower;
using gf2::lowest_bit;
using gf2::popcount64;

// How many seeded elimination orders the search for a check tries per qubit and basis.
constexpr size_t kCheckOrders = 4;
// A candidate check is judged together with at most this many of the checks already made.
constexpr size_t kJudgedChecks = 9;
// A check that lowers the overlap by a smaller fraction than this says nothing.
constexpr double kNoGain = 1e-6;
// The most states the decoder remembers its answers for, per cache.
constexpr size_t kCacheLimit = size_t(1) << 18;

int parity(uint64_t v) { return popcount64(v) & 1; }

} // namespace

LossDecoder::Op LossDecoder::to_op(const PauliRow &r) const {
    const gf2::Bits b = gf2::to_bits(r, code_.n());
    return Op{b.x, b.z, r.phase & 3};
}

void LossDecoder::set_pauli(const std::vector<PauliNoise> &pauli) {
    if (pauli.empty()) return;
    if (pauli.size() != code_.n()) {
        throw std::invalid_argument("Expected one (px, py, pz) per code qubit (" + std::to_string(code_.n()) +
                                    "), got " + std::to_string(pauli.size()) + ".");
    }
    for (const PauliNoise &p : pauli) {
        if (!(p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] + p[1] + p[2] <= 1 + 1e-12)) {
            throw std::invalid_argument("px, py and pz must be probabilities with a sum of at most 1.");
        }
        noisy_ = noisy_ || p[0] > 0 || p[1] > 0 || p[2] > 0;
    }
    if (noisy_ && !is_pauli()) {
        throw std::invalid_argument("Pauli noise is only supported for the bases 'X', 'Y' and 'Z', not 'arbitrary'.");
    }
    pauli_ = pauli;
}

std::vector<double> LossDecoder::flip_rates(uint64_t px, uint64_t pz) const {
    // An outcome is flipped by the two Paulis that anticommute with its basis.
    std::vector<double> e(code_.n(), 0.0);
    for (uint64_t m = px | pz; m; m &= m - 1) {
        const size_t q = size_t(lowest_bit(m));
        const char b = letter_at(px, pz, q);
        if (!rates_.empty()) {
            e[q] = rates_[q].flip[size_t(b - 'X')];
            continue;
        }
        const PauliNoise &p = pauli_[q];
        e[q] = b == 'X' ? p[1] + p[2] : b == 'Y' ? p[0] + p[2] : p[0] + p[1];
    }
    return e;
}

//! The stabilizers that are still compatible: the identity on lost qubits, and that or the measured letter on others.
gf2::Affine LossDecoder::compatible_stabilizers(const PauliState &s, bool unmeasured_identity) const {
    Affine a;
    for (size_t q = 0; q < code_.n(); q++) {
        const uint64_t bit = uint64_t(1) << q;
        // The identity always meets every condition, so none of these can fail.
        if (s.measured & bit) stabilizers_.constrain(a, q, lower(letter_at(s.mx, s.mz, q)));
        else if ((s.lost & bit) || unmeasured_identity) stabilizers_.constrain(a, q, 'I');
    }
    return a;
}

std::vector<LossDecoder::Op> LossDecoder::completed_checks(const PauliState &s) const {
    std::vector<Op> out;
    for (uint64_t c : flips::kernel(compatible_stabilizers(s, true), code_.n() - code_.k())) {
        out.push_back(to_op(stabilizers_.row(c)));
    }
    return out;
}

bool LossDecoder::checks_left(const PauliState &s) const {
    return compatible_stabilizers(s, false).rows.size() < compatible_stabilizers(s, true).rows.size();
}

bool LossDecoder::in_a_check(const PauliState &s, size_t q, char basis) const {
    Affine a = compatible_stabilizers(s, false);
    return stabilizers_.constrain(a, q, basis);
}

double LossDecoder::correct_probability(const PauliState &s) const {
    const Key key{0, 0, s.mx, s.mz};  // lost qubits are in no completed check
    if (auto it = correct_cache_.find(key); it != correct_cache_.end()) return it->second;
    const std::optional<Op> op = pauli_solution(s, true);
    double p = 0;
    if (op) {
        std::vector<uint64_t> checks;
        for (const Op &c : completed_checks(s)) checks.push_back(c.support());
        p = flips::quality(checks, op->support(), flip_rates(s.mx, s.mz)).correct;
    }
    if (correct_cache_.size() >= kCacheLimit) correct_cache_.clear();
    return correct_cache_.emplace(key, p).first->second;
}

/* The check to complete next, or nothing when none helps. For every unmeasured
qubit and basis, the elimination finds compatible stabilizers with that letter
there and as few other unmeasured qubits as it can. The best is the one that
lowers the overlap (flips.h) most, times the chance that its qubits are all
there. The chance of an error itself is no guide: a single check of the Steane code
leaves it unchanged, two together lower it. */
std::optional<LossDecoder::Op> LossDecoder::plan_check(const PauliState &s) const {
    const Key key{s.lost, s.measured, s.mx, s.mz};
    if (auto it = check_cache_.find(key); it != check_cache_.end()) return it->second;
    const uint64_t all = (uint64_t(1) << code_.n()) - 1;
    const uint64_t free = all & ~(s.lost | s.measured);
    const uint64_t logical = pauli_solution(s, true)->support();
    std::vector<uint64_t> done;
    for (const Op &c : completed_checks(s)) done.push_back(c.support());
    // Keep the judgement cheap on large codes: the checks that share most qubits with the logical operator.
    std::stable_sort(done.begin(), done.end(), [&](uint64_t a, uint64_t b) {
        return popcount64(a & logical) > popcount64(b & logical);
    });
    if (done.size() > kJudgedChecks) done.resize(kJudgedChecks);
    const double before = flips::quality(done, logical, flip_rates(s.mx, s.mz)).overlap;

    const Affine compatible = compatible_stabilizers(s, false);
    const std::vector<std::vector<size_t>> tries = gf2::elimination_orders(free, transmission_, KeyHash()(key), kCheckOrders);
    std::vector<std::pair<uint64_t, uint64_t>> seen;
    std::optional<Op> best;
    double best_gain = kNoGain * before;
    int best_pending = 0;
    for (uint64_t m = free; m; m &= m - 1) {
        const size_t q = size_t(lowest_bit(m));
        for (char letter : {'X', 'Y', 'Z'}) {
            Affine with = compatible;
            if (!stabilizers_.constrain(with, q, letter)) continue;
            for (const std::vector<size_t> &order : tries) {
                Affine a = with;
                stabilizers_.minimize(a, order);
                const Op op = to_op(stabilizers_.row(a.solution()));
                const std::pair<uint64_t, uint64_t> bits{op.x, op.z};
                if (std::find(seen.begin(), seen.end(), bits) != seen.end()) continue;
                seen.push_back(bits);
                const uint64_t pending = op.support() & free;
                std::vector<uint64_t> checks = done;
                checks.push_back(op.support());
                const std::vector<double> e = flip_rates(s.mx | (op.x & pending), s.mz | (op.z & pending));
                double gain = before - flips::quality(checks, logical, e).overlap;
                if (!transmission_.empty()) gain *= completion(pending, op);
                const int count = popcount64(pending);
                // A relative margin, so that rounding never decides a tie.
                if (gain > best_gain * (1 + 1e-9) || (best && gain >= best_gain * (1 - 1e-9) && count < best_pending)) {
                    best = op;
                    best_gain = gain;
                    best_pending = count;
                }
            }
        }
    }
    if (check_cache_.size() >= kCacheLimit) check_cache_.clear();
    return check_cache_.emplace(key, best).first->second;
}

LossDecoder::Next LossDecoder::next_check(Next done, const Masks &ms, Memory &mem) const {
    const PauliState s = ms.pauli();
    // Finish the check being measured, unless a loss or another policy's attempt spoiled it.
    if (!mem.check || !valid(*mem.check, s) || !(mem.check->support() & ~s.measured)) mem.check = plan_check(s);
    if (!mem.check) return done;
    const uint64_t left = mem.check->support() & ~s.measured;
    int q = lowest_bit(left);
    if (!transmission_.empty()) {
        for (uint64_t r = left; r; r &= r - 1) {
            if (transmission_[size_t(lowest_bit(r))] < transmission_[size_t(q)]) q = lowest_bit(r);
        }
    }
    Next next;
    next.qubit = q;
    next.basis = letter_at(mem.check->x, mem.check->z, size_t(q));
    return next;
}

LossDecoder::Readout LossDecoder::readout(const PauliState &s) const {
    const std::optional<Op> op = pauli_solution(s, true);
    if (!op) throw std::logic_error("Only a successful decoding has a logical outcome; this one has not succeeded.");
    return Readout{*op, noisy_ ? completed_checks(s) : std::vector<Op>{}};
}

LossDecoder::Correction LossDecoder::correct(const Readout &r, uint64_t results, bool signs,
                                             const std::vector<double> &error) const {
    Correction out;
    out.outcome = parity(r.op.support() & results) ^ (signs ? int((r.op.phase >> 1) & 1) : 0);
    if (!noisy_) return out;
    std::vector<uint64_t> checks;
    uint64_t syndrome = 0;
    for (const Op &c : r.checks) {
        const int bit = parity(c.support() & results) ^ (signs ? int((c.phase >> 1) & 1) : 0);
        syndrome |= uint64_t(bit) << checks.size();
        checks.push_back(c.support());
    }
    const auto [right, flipped] = flips::likelihoods(checks, r.op.support(), syndrome, error);
    if (!(right + flipped > 0)) {
        out.error = 0.5;  // the noise model rules this syndrome out
    } else if (flipped > right * (1 + 1e-9)) {  // rounding never decides a tie
        out.outcome ^= 1;
        out.error = right / (right + flipped);
    } else {
        out.error = flipped / (right + flipped);
    }
    return out;
}

double LossDecoder::fault_probability(const std::vector<double> &transmission) const {
    check_transmission(transmission);
    if (!is_pauli()) throw std::logic_error("Only a Pauli decoder (basis 'X', 'Y' or 'Z') has a fault probability.");
    if (!faults_) {
        std::vector<Leaf> leaves;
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
                leaves.push_back({s.m_.px | s.m_.pz, s.m_.lost, noisy_ ? correct_probability(s.m_.pauli()) : 1.0});
            }
        }
        faults_ = std::move(leaves);
    }
    double good = 0;
    for (const Leaf &l : *faults_) {
        double p = l.correct;
        for (uint64_t m = l.ok; m; m &= m - 1) p *= transmission[size_t(lowest_bit(m))];
        for (uint64_t m = l.gone; m; m &= m - 1) p *= 1 - transmission[size_t(lowest_bit(m))];
        good += p;
    }
    return good < 1 ? 1 - good : 0;
}

std::vector<uint8_t> LossDecoder::sample_faults(const std::vector<double> &transmission, size_t shots, uint64_t seed,
                                                uint64_t first_shot) const {
    check_transmission(transmission);
    if (!is_pauli()) throw std::logic_error("Only a Pauli decoder (basis 'X', 'Y' or 'Z') can sample faults.");
    std::vector<uint8_t> out(shots);
    for (size_t i = 0; i < shots; i++) {
        State s = initial_state();
        uint64_t rng = shot_seed(seed, first_shot + i);
        if (!follow(s, draw(transmission, rng)).success) {
            out[i] = 1;
            continue;
        }
        if (!noisy_) continue;
        // The same draws as sample_shots, then one per measured qubit: is its outcome flipped?
        const std::vector<double> e = flip_rates(s.m_.px, s.m_.pz);
        uint64_t flipped = 0;
        for (uint64_t m = s.m_.px | s.m_.pz; m; m &= m - 1) {
            const size_t q = size_t(lowest_bit(m));
            if (gf2::uniform(rng) < e[q]) flipped |= uint64_t(1) << q;
        }
        // Results relative to the noiseless ones, so the signs drop out and the right outcome is 0.
        if (correct(readout(s.m_.pauli()), flipped, false, e).outcome) out[i] = 2;
    }
    return out;
}

} // namespace graphsim
