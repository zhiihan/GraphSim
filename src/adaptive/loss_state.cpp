// loss_state.cpp
//
// LossDecoder::State, a decoding as a value that the caller steps, and the
// single loop that every built-in policy runs in (LossDecoder::follow). See
// loss_decoder.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/loss_decoder.h"

#include <algorithm>
#include <stdexcept>

namespace graphsim {

namespace {

using gf2::letter_at;
using gf2::lowest_bit;
using gf2::popcount64;
using gf2::splitmix64;

std::string basis_name(char b) { return b == 'A' ? "arbitrary" : std::string(1, b); }

} // namespace

// ----- Policies -----

LossDecoder::Method LossDecoder::parse_method(const std::string &name) const {
    if (name.empty()) return method_;
    if (name == "enumerate") return Method::Enumerate;
    if (name == "greedy" || name == "register") return Method::Greedy;
    if (name == "optimal") return Method::Optimal;
    throw std::invalid_argument("The method must be 'enumerate', 'greedy' or 'optimal', not '" + name + "'.");
}

void LossDecoder::check_method(Method m) const {
    if (m == Method::Enumerate && method_ != Method::Enumerate) {
        throw std::invalid_argument("The 'enumerate' policy needs a decoder built with method 'enumerate'.");
    }
    if (m == Method::Optimal) {
        if (transmission_.empty()) {
            throw std::invalid_argument("The 'optimal' policy needs a decoder built with a transmission.");
        }
        if (code_.n() > kMaxOptimalQubits) {
            throw std::invalid_argument("The 'optimal' policy is limited to " + std::to_string(kMaxOptimalQubits) +
                                        " code qubits.");
        }
    }
}

LossDecoder::Next LossDecoder::policy_next(Method m, const Masks &s, Memory &mem) const {
    if (!is_pauli()) {
        // Pauli noise: once the strategy is complete, check it, as below.
        if (noisy_ && m != Method::Optimal) {
            if (const std::optional<ArbPlan> plan = arb_success(s.arbitrary())) {
                Next done;
                done.finished = done.success = true;
                done.strategy = export_plan(*plan);
                return next_check(std::move(done), s, mem);
            }
        }
        return m == Method::Enumerate ? next_enumerate_arbitrary(s, mem) : next_linear_arbitrary(m, s, mem);
    }
    Next next = m == Method::Enumerate ? next_enumerate_pauli(s) : next_linear_pauli(m, s, mem);
    // Pauli noise: the logical operator is secured, now check it. (The optimal policy plans both at once.)
    if (noisy_ && next.success && m != Method::Optimal) return next_check(std::move(next), s, mem);
    return next;
}

void LossDecoder::record(Masks &s, size_t q, char basis, bool arrived) {
    const uint64_t bit = uint64_t(1) << q;
    if (!arrived) {
        s.lost |= bit;
        return;
    }
    if (basis == 'A') s.arb |= bit;
    if (basis == 'X' || basis == 'Y') s.px |= bit;
    if (basis == 'Z' || basis == 'Y') s.pz |= bit;
}

bool LossDecoder::masks_success(const Masks &s) const {
    return is_pauli() ? bool(pauli_solution(s.pauli(), true)) : bool(arb_success(s.arbitrary()));
}

bool LossDecoder::masks_possible(const Masks &s) const {
    if (is_pauli()) return bool(pauli_solution(s.pauli(), false));
    return arb_maybe_feasible(s.arbitrary()) || bool(arb_success(s.arbitrary()));
}

LossDecoder::Next LossDecoder::follow(State &s, const Oracle &oracle, size_t max_attempts) const {
    s.proposal_.reset();
    for (size_t i = 0; i < max_attempts; i++) {
        Next next = policy_next(method_, s.m_, s.mem_);
        if (next.finished) return next;
        s.advance(next, oracle(LossAction{code_.qubits()[size_t(next.qubit)], basis_name(next.basis)}));
    }
    return Next{};
}

LossDecoder::State LossDecoder::initial_state() const {
    State s;
    s.dec_ = this;
    s.mem_.method = method_;
    return s;
}

std::optional<LossAction> LossDecoder::next_action(const State &state) const {
    if (state.dec_ != this) throw std::invalid_argument("The state belongs to another decoder.");
    return state.policy_action();
}

std::vector<std::pair<double, LossDecoder::State>> LossDecoder::branches(
    const State &state, const LossAction &action, const std::vector<double> &transmission) const {
    if (state.dec_ != this) throw std::invalid_argument("The state belongs to another decoder.");
    check_transmission(transmission);
    State arrived = state.apply(action, true);  // checks the action
    const double eta = transmission[position(action.qubit)];
    std::vector<std::pair<double, State>> out;
    if (eta > 0) out.emplace_back(eta, std::move(arrived));
    if (eta < 1) out.emplace_back(1 - eta, state.apply(action, false));
    return out;
}

// ----- State -----

const LossDecoder &LossDecoder::State::decoder() const {
    if (!dec_) throw std::logic_error("A default-constructed LossDecoder.State has no decoder.");
    return *dec_;
}

bool LossDecoder::State::success() const { return decoder().masks_success(m_); }

bool LossDecoder::State::possible() const { return decoder().masks_possible(m_); }

bool LossDecoder::State::terminal() const {
    const LossDecoder &d = decoder();
    const size_t n = d.code_.n();
    const uint64_t all = n == 64 ? ~uint64_t(0) : (uint64_t(1) << n) - 1;
    if ((m_.touched() & all) == all) return true;
    if (d.masks_success(m_)) return !(d.noisy_ && d.checks_left(m_.pauli()));
    return !d.masks_possible(m_);
}

LossDecoder::State LossDecoder::State::apply_one(size_t pos, char basis, bool arrived, bool keep_memory) const {
    State s = *this;
    s.proposal_.reset();
    if (keep_memory && proposal_ && proposal_->qubit == int(pos) && proposal_->basis == basis) {
        s.mem_ = proposal_->mem;
    } else {
        // Another attempt than the policy's: it starts again from the state.
        s.mem_ = Memory{};
        s.mem_.method = mem_.method;
    }
    s.push(pos, basis, arrived);
    return s;
}

void LossDecoder::State::push(size_t pos, char basis, bool arrived) {
    record(m_, pos, basis, arrived);
    history_.push_back(Event{LossAction{dec_->code_.qubits()[pos], basis_name(basis)}, arrived, round_});
}

void LossDecoder::State::advance(const Next &next, bool arrived) {
    proposal_.reset();
    push(size_t(next.qubit), next.basis, arrived);
    round_++;
}

namespace {

// The code position and basis letter of an attempt, checked against the decoder and the state.
std::pair<size_t, char> checked(const LossDecoder &d, uint64_t touched, VertexIndex qubit, const std::string &basis) {
    const std::vector<VertexIndex> &qs = d.code().qubits();
    const auto it = std::lower_bound(qs.begin(), qs.end(), qubit);
    if (it == qs.end() || *it != qubit) {
        throw std::invalid_argument("Vertex " + std::to_string(qubit) + " is not a code qubit.");
    }
    const size_t pos = size_t(it - qs.begin());
    char b;
    if (basis == "X" || basis == "Y" || basis == "Z") {
        b = basis[0];
    } else if (basis == "arbitrary" && !d.is_pauli()) {
        b = 'A';
    } else {
        throw std::invalid_argument(std::string("The basis must be 'X', 'Y', 'Z'") +
                                    (d.is_pauli() ? "" : " or 'arbitrary'") + ", not '" + basis + "'.");
    }
    if ((touched >> pos) & 1) {
        throw std::invalid_argument("Code qubit " + std::to_string(qubit) + " has already been attempted.");
    }
    return {pos, b};
}

} // namespace

LossDecoder::State LossDecoder::State::measure(VertexIndex qubit, const std::string &basis, bool arrived) const {
    const auto [pos, b] = checked(decoder(), m_.touched(), qubit, basis);
    State s = apply_one(pos, b, arrived, true);
    s.round_++;
    return s;
}

LossDecoder::State LossDecoder::State::apply(const LossAction &action, bool arrived) const {
    return measure(action.qubit, action.basis, arrived);
}

LossDecoder::State LossDecoder::State::step_round(const std::vector<std::pair<LossAction, bool>> &batch) const {
    State s = *this;
    bool first = true;
    for (const auto &[action, arrived] : batch) {
        const auto [pos, b] = checked(decoder(), s.m_.touched(), action.qubit, action.basis);
        s = s.apply_one(pos, b, arrived, first && batch.size() == 1);
        first = false;
    }
    if (batch.size() > 1) {
        s.mem_ = Memory{};
        s.mem_.method = mem_.method;
    }
    s.round_++;
    return s;
}

std::vector<uint8_t> LossDecoder::State::action_mask() const {
    const LossDecoder &d = decoder();
    const size_t n = d.code_.n();
    std::vector<uint8_t> mask(4 * n, 0);
    if (terminal()) return mask;
    const char bases[4] = {'X', 'Y', 'Z', 'A'};
    const int num_bases = d.is_pauli() ? 3 : 4;
    const bool checking = d.noisy_ && d.masks_success(m_);
    for (size_t q = 0; q < n; q++) {
        if ((m_.touched() >> q) & 1) continue;
        for (int b = 0; b < num_bases; b++) {
            if (checking) {
                mask[4 * q + size_t(b)] = b < 3 && d.in_a_check(m_.pauli(), q, bases[b]);
                continue;
            }
            Masks after = m_;
            record(after, q, bases[b], true);
            mask[4 * q + size_t(b)] = d.masks_possible(after);
        }
    }
    return mask;
}

std::vector<LossAction> LossDecoder::State::actions() const {
    const std::vector<uint8_t> mask = action_mask();
    std::vector<LossAction> out;
    const char bases[4] = {'X', 'Y', 'Z', 'A'};
    for (size_t i = 0; i < mask.size(); i++) {
        if (mask[i]) out.push_back(LossAction{dec_->code_.qubits()[i / 4], basis_name(bases[i % 4])});
    }
    return out;
}

std::vector<uint8_t> LossDecoder::State::status() const {
    const size_t n = decoder().code_.n();
    std::vector<uint8_t> out(n, 0);
    for (size_t q = 0; q < n; q++) {
        const uint64_t bit = uint64_t(1) << q;
        if (m_.lost & bit) out[q] = 1;
        else if (m_.arb & bit) out[q] = 5;
        else if ((m_.px | m_.pz) & bit) out[q] = uint8_t(2 + std::string("XYZ").find(letter_at(m_.px, m_.pz, q)));
    }
    return out;
}

std::optional<LossAction> LossDecoder::State::policy_action(const std::string &method) const {
    const LossDecoder &d = decoder();
    const Method m = d.parse_method(method);
    d.check_method(m);
    Memory mem;
    if (mem_.method == m) {
        mem = mem_;
    } else {
        mem.method = m;
    }
    const Next next = d.policy_next(m, m_, mem);
    if (next.finished) {
        proposal_.reset();
        return std::nullopt;
    }
    proposal_ = Proposal{next.qubit, next.basis, std::move(mem)};
    return LossAction{d.code_.qubits()[size_t(next.qubit)], basis_name(next.basis)};
}

std::vector<LossAction> LossDecoder::State::measured() const {
    std::vector<LossAction> out;
    for (const Event &e : history_) {
        if (e.arrived) out.push_back(e.action);
    }
    return out;
}

std::vector<VertexIndex> LossDecoder::State::lost() const {
    std::vector<VertexIndex> out;
    for (const Event &e : history_) {
        if (!e.arrived) out.push_back(e.action.qubit);
    }
    return out;
}

std::array<uint64_t, 4> LossDecoder::State::key() const { return {m_.lost, m_.arb, m_.px, m_.pz}; }

std::optional<std::string> LossDecoder::State::logical_operator() const {
    const LossDecoder &d = decoder();
    if (!d.is_pauli()) return std::nullopt;
    const std::optional<Op> op = d.pauli_solution(m_.pauli(), true);
    if (!op) return std::nullopt;
    return d.op_string(*op);
}

std::optional<LossStrategy> LossDecoder::State::strategy() const {
    const LossDecoder &d = decoder();
    if (d.is_pauli()) return std::nullopt;
    const std::optional<ArbPlan> plan = d.arb_success(m_.arbitrary());
    if (!plan) return std::nullopt;
    return d.export_plan(*plan);
}

Circuit LossDecoder::State::circuit() const {
    Circuit c;
    for (const Event &e : history_) {
        if (!e.arrived) continue;
        if (const std::optional<Instruction> ins = e.action.instruction()) c.instructions.push_back(*ins);
    }
    return c;
}

uint64_t LossDecoder::State::result_bits(const std::vector<int> &results) const {
    const LossDecoder &d = decoder();
    if (!success()) {
        throw std::logic_error("Only a successful decoding has a logical outcome; this one has not succeeded.");
    }
    std::vector<size_t> positions;
    for (const Event &e : history_) {
        if (e.arrived && e.action.basis != "arbitrary") positions.push_back(d.position(e.action.qubit));
    }
    if (results.size() != positions.size()) {
        throw std::invalid_argument("Expected " + std::to_string(positions.size()) +
                                    " results, one per measurement of circuit(), got " +
                                    std::to_string(results.size()) + ".");
    }
    uint64_t bits = 0;
    for (size_t i = 0; i < results.size(); i++) bits |= uint64_t(results[i] & 1) << positions[i];
    return bits;
}

LossDecoder::Correction LossDecoder::State::correction(const std::vector<int> &results) const {
    const LossDecoder &d = decoder();
    if (!d.is_pauli()) throw std::logic_error("Only a Pauli decoding has a logical outcome; see target_frame.");
    const uint64_t bits = result_bits(results);
    return d.correct(d.readout(m_.pauli()), bits, true, d.noisy_ ? d.flip_rates(m_.px, m_.pz) : std::vector<double>{});
}

int LossDecoder::State::logical_outcome(const std::vector<int> &results) const { return correction(results).outcome; }

LossDecoder::ArbCorrection LossDecoder::State::arb_correction(const std::vector<int> &results) const {
    const LossDecoder &d = decoder();
    if (d.is_pauli()) throw std::logic_error("Only an arbitrary-basis decoding has a target.");
    const uint64_t bits = result_bits(results);
    const ArbReadout r = d.arb_readout(m_);
    return d.correct(r, bits, true, d.noisy_ ? d.flip_rates(m_.px, m_.pz) : std::vector<double>{},
                     d.target_noise(r.target));
}

LossDecoder::Frame LossDecoder::State::target_frame(const std::vector<int> &results) const {
    return arb_correction(results).frame;
}

double LossDecoder::State::error_probability(const std::vector<int> &results) const {
    if (decoder().is_pauli()) return correction(results).error;
    const PauliNoise p = arb_correction(results).error;
    return p[0] + p[1] + p[2];
}

std::string LossDecoder::State::str() const {
    std::string s = "LossDecoder.State(round=" + std::to_string(round_) + ", history=[";
    for (size_t i = 0; i < history_.size(); i++) {
        const Event &e = history_[i];
        s += (i ? ", " : "") + std::to_string(e.action.qubit) + ":" + e.action.basis + (e.arrived ? "" : " lost");
    }
    s += "]";
    if (dec_) {
        if (success()) s += ", success=True";
        else if (!possible()) s += ", possible=False";
    }
    return s + ")";
}

} // namespace graphsim
