// concatenated.cpp
//
// See concatenated.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/concatenated.h"

#include <algorithm>
#include <stdexcept>

namespace graphsim {

namespace {

// Forget the decision trees seen so far once one has this many nodes.
constexpr size_t kMaxNodes = size_t(1) << 16;

// With messages of single shots, the average error rate of a block is estimated from this many samples.
constexpr size_t kRateSamples = 1000;
constexpr uint64_t kRateSeed = 0x5ca1ab1e;
// A block with noise is never planned for as if it had none.
constexpr double kMinFlip = 1e-6;

constexpr int kArbitrary = 3;
int basis_index(char b) { return b == 'A' ? kArbitrary : b - 'X'; }

} // namespace

// ----- ConcatenatedCode -----

ConcatenatedCode::ConcatenatedCode(std::vector<GraphCode> layers) : layers_(std::move(layers)) {
    if (layers_.empty()) throw std::invalid_argument("A concatenated code needs at least one layer.");
    for (const GraphCode &c : layers_) {
        if (c.k() != 1) {
            throw std::invalid_argument("Every layer needs one logical qubit, one has " + std::to_string(c.k()) + ".");
        }
    }
}

size_t ConcatenatedCode::n() const {
    size_t n = 1;
    for (const GraphCode &c : layers_) n *= c.n();
    return n;
}

GraphCode ConcatenatedCode::flatten() const {
    GraphCode out = layers_[0];
    for (size_t i = 1; i < layers_.size(); i++) out = GraphCode::concatenate(out, layers_[i]);
    return out;
}

// ----- ConcatenatedDecoder -----

ConcatenatedDecoder::ConcatenatedDecoder(const ConcatenatedCode &code, const std::string &basis, double transmission,
                                         const LossDecoder::PauliNoise &pauli, const std::string &method,
                                         bool average_messages)
    : code_(code), basis_(basis), method_(method), transmission_(transmission), pauli_(pauli),
      average_(average_messages) {
    if (basis != "X" && basis != "Y" && basis != "Z" && basis != "arbitrary") {
        throw std::invalid_argument("The basis must be 'X', 'Y', 'Z' or 'arbitrary', not '" + basis + "'.");
    }
    if (!(transmission >= 0 && transmission <= 1)) throw std::invalid_argument("transmission must be in [0, 1].");
    const auto [px, py, pz] = pauli;
    if (!(px >= 0 && py >= 0 && pz >= 0 && px + py + pz <= 1 + 1e-12)) {
        throw std::invalid_argument("px, py and pz must be probabilities with a sum of at most 1.");
    }
    top_ = basis == "arbitrary" ? kArbitrary : basis_index(basis[0]);
    const size_t depth = code.layers().size();
    blocks_.resize(depth);
    below_.resize(depth);
    below_[depth - 1] = Rates{{transmission, transmission, transmission, transmission}, {py + pz, px + pz, px + py}, pauli};
    // From the physical qubits up: the rates of a layer's qubits are those of the blocks below.
    for (size_t k = depth; k-- > 0;) {
        auto wanted = [&](int b) { return k == 0 ? b == top_ : b != kArbitrary || top_ == kArbitrary; };
        for (int b = 0; b < 4; b++) {
            if (!wanted(b)) continue;
            blocks_[k][size_t(b)] = make_block(code.layers()[k], b == kArbitrary ? 'A' : char('X' + b), below_[k]);
            if (k == 0) continue;
            const Average mean = block_rates(block(k, b), below_[k]);
            below_[k - 1].arrive[size_t(b)] = mean.arrive;
            if (b == kArbitrary) below_[k - 1].error = mean.noise;
            else below_[k - 1].flip[size_t(b)] = mean.flip;
        }
        // block_rates averages at every layer. Messages of single shots do better, much better
        // near the threshold, and the layer above must plan with the rates it will really see.
        if (k == 0 || average_ || k + 1 == depth) continue;
        for (int b = 0; b < 3; b++) {
            double &flip = below_[k - 1].flip[size_t(b)];
            if (flip > 0) flip = std::max(sampled_rates(k, b).flip, kMinFlip);
        }
        if (top_ == kArbitrary) below_[k - 1].error = sampled_rates(k, kArbitrary).noise;
    }
}

ConcatenatedDecoder::Block ConcatenatedDecoder::make_block(const GraphCode &code, char basis,
                                                           const Rates &below) const {
    Block b;
    b.decoder = std::make_unique<LossDecoder>(code, basis == 'A' ? "arbitrary" : std::string(1, basis), 0, std::vector<double>{}, method_,
                                              std::vector<LossDecoder::PauliNoise>{},
                                              std::vector<Rates>(code.n(), below));
    return b;
}

int ConcatenatedDecoder::add_node(const Block &b, LossDecoder::State state) {
    Node node;
    node.next = b.decoder->policy_next(b.decoder->method_, state.m_, state.mem_);
    if (node.next.finished && node.next.success) {
        if (b.decoder->is_pauli()) node.readout = b.decoder->readout(state.m_.pauli());
        else node.arb_readout = b.decoder->arb_readout(state.m_);
    }
    node.state = std::move(state);
    b.nodes.push_back(std::move(node));
    return int(b.nodes.size()) - 1;
}

int ConcatenatedDecoder::step(const Block &b, int node, bool arrived) {
    if (b.nodes[size_t(node)].child[arrived] < 0) {
        LossDecoder::State s = b.nodes[size_t(node)].state;
        s.advance(b.nodes[size_t(node)].next, arrived);
        const int child = add_node(b, std::move(s));
        b.nodes[size_t(node)].child[arrived] = child;
    }
    return b.nodes[size_t(node)].child[arrived];
}

ConcatenatedDecoder::Average ConcatenatedDecoder::block_rates(const Block &b, const Rates &below) {
    const LossDecoder &d = *b.decoder;
    double arrive = 0;
    std::array<double, 4> flipped{};  // by which logical parities are flipped
    std::vector<std::pair<double, LossDecoder::State>> stack = {{1.0, d.initial_state()}};
    while (!stack.empty()) {
        auto [p, s] = std::move(stack.back());
        stack.pop_back();
        const LossDecoder::Next next = d.policy_next(d.method_, s.m_, s.mem_);
        if (next.finished) {
            if (!next.success) continue;
            arrive += p;
            const std::array<double, 4> f = d.noisy_ ? d.corrected(s.m_).residual : std::array<double, 4>{1, 0, 0, 0};
            for (size_t i = 0; i < 4; i++) flipped[i] += p * f[i];
            continue;
        }
        const double eta = below.arrive[size_t(basis_index(next.basis))];
        if (eta > 0) {
            stack.push_back({p * eta, s});
            stack.back().second.advance(next, true);
        }
        if (eta < 1) {
            s.advance(next, false);
            stack.push_back({p * (1 - eta), std::move(s)});
        }
    }
    if (!(arrive > 0)) return Average{};
    Average out;
    out.arrive = std::min(arrive, 1.0);
    out.flip = std::max(0.0, 1 - flipped[0] / arrive);
    // As in LossDecoder::correct: X flips the logical Z (bit 1), Z the logical X (bit 0), Y both.
    if (!d.is_pauli()) out.noise = {flipped[2] / arrive, flipped[3] / arrive, flipped[1] / arrive};
    return out;
}

template <class Physical>
ConcatenatedDecoder::Reading ConcatenatedDecoder::read(size_t layer, int basis, size_t index, bool signs,
                                                       const Physical &physical) const {
    const Block &b = block(layer, basis);
    const LossDecoder &d = *b.decoder;
    const size_t n = d.code().n();
    const bool deepest = layer + 1 == blocks_.size();
    if (b.nodes.empty()) add_node(b, d.initial_state());
    int node = 0;
    uint64_t results = 0;
    std::vector<double> error(n, 0.0);
    std::vector<std::pair<size_t, Reading>> targets;  // the qubits teleported onto so far
    while (!b.nodes[size_t(node)].next.finished) {
        const size_t q = size_t(b.nodes[size_t(node)].next.qubit);
        const int letter = basis_index(b.nodes[size_t(node)].next.basis);
        const Reading r = deepest ? physical(index * n + q, letter)
                                  : read(layer + 1, letter, index * n + q, signs, physical);
        if (r.success && letter == kArbitrary) {
            targets.push_back({q, r});
        } else if (r.success) {
            results |= uint64_t(r.outcome) << q;
            error[q] = r.error;
        }
        node = step(b, node, r.success);
    }
    const Node &end = b.nodes[size_t(node)];
    if (!end.next.success) return Reading{};
    Reading out;
    out.success = true;
    if (basis != kArbitrary) {
        const LossDecoder::Correction c = d.correct(end.readout, results, signs, error);
        out.outcome = c.outcome;
        out.error = c.error;
        if (average_ && layer > 0) out.error = below_[layer - 1].flip[size_t(basis)];
        return out;
    }
    const auto at = std::find_if(targets.begin(), targets.end(),
                                 [&](const auto &t) { return t.first == end.arb_readout.target; });
    const Reading &inner = at->second;
    const LossDecoder::ArbCorrection c = d.correct(end.arb_readout, results, signs, error, inner.noise);
    out.arbitrary = true;
    out.target = inner.target;
    for (size_t i = 0; i < 3; i++) {
        const size_t letter = size_t(c.frame.letter[i]);
        out.frame.letter[i] = inner.frame.letter[letter];
        out.frame.sign[i] = c.frame.sign[i] ^ inner.frame.sign[letter];
    }
    out.noise = average_ && layer > 0 ? below_[layer - 1].error : c.error;
    out.error = out.noise[0] + out.noise[1] + out.noise[2];
    return out;
}

ConcatenatedDecoder::Reading ConcatenatedDecoder::there(size_t qubit) const {
    Reading r;
    r.success = true;
    r.arbitrary = true;
    r.target = qubit;
    r.noise = below_.back().error;
    r.error = r.noise[0] + r.noise[1] + r.noise[2];
    return r;
}

ConcatenatedDecoder::Reading ConcatenatedDecoder::sample_block(size_t layer, int basis, uint64_t &rng) const {
    const Rates &rates = below_.back();
    // Outcomes relative to the noiseless ones, so 1 is a flip and the signs drop out.
    return read(layer, basis, 0, false, [&](size_t qubit, int letter) {
        if (!(gf2::uniform(rng) < rates.arrive[size_t(letter)])) return Reading{};
        if (letter == kArbitrary) {
            // Its own error, as the signs of its Paulis.
            const double u = gf2::uniform(rng);
            const auto [x, y, z] = rates.error;
            Reading r = there(qubit);
            if (u < x) r.frame.sign = {0, 1, 1};
            else if (u < x + y) r.frame.sign = {1, 0, 1};
            else if (u < x + y + z) r.frame.sign = {1, 1, 0};
            return r;
        }
        const double e = rates.flip[size_t(letter)];
        return Reading{true, gf2::uniform(rng) < e ? 1 : 0, e};
    });
}

ConcatenatedDecoder::Average ConcatenatedDecoder::sampled_rates(size_t layer, int basis) const {
    Average sum;
    for (size_t i = 0; i < kRateSamples; i++) {
        uint64_t rng = LossDecoder::shot_seed(kRateSeed, i);
        const Reading r = sample_block(layer, basis, rng);
        if (!r.success) continue;
        sum.arrive++;
        sum.flip += r.error;
        for (size_t k = 0; k < 3; k++) sum.noise[k] += r.noise[k];
    }
    if (!(sum.arrive > 0)) return sum;
    sum.flip /= sum.arrive;
    for (double &p : sum.noise) p /= sum.arrive;
    sum.arrive /= double(kRateSamples);
    return sum;
}

void ConcatenatedDecoder::trim() const {
    for (const std::array<Block, 4> &layer : blocks_) {
        for (const Block &b : layer) {
            if (b.nodes.size() > kMaxNodes) b.nodes.clear();
        }
    }
}

ConcatenatedDecoder::Reading ConcatenatedDecoder::decode(const Measure &measure) const {
    trim();
    const Rates &rates = below_.back();
    return read(0, top_, 0, true, [&](size_t qubit, int letter) {
        const std::optional<int> bit = measure(qubit, letter == kArbitrary ? 'A' : char('X' + letter));
        if (bit && letter == kArbitrary) return there(qubit);
        return bit ? Reading{true, *bit & 1, rates.flip[size_t(letter)]} : Reading{};
    });
}

double ConcatenatedDecoder::success_probability() const {
    if (!logical_rates_) logical_rates_ = block_rates(block(0, top_), below_[0]);
    return logical_rates_->arrive;
}

double ConcatenatedDecoder::fault_probability() const {
    if (!average_ && blocks_.size() > 1) {
        throw std::logic_error("The exact fault probability needs messages='average'; estimate it with sample_faults.");
    }
    const double p = success_probability();
    return 1 - p * (1 - logical_rates_->flip);
}

std::vector<uint8_t> ConcatenatedDecoder::sample_faults(size_t shots, uint64_t seed, uint64_t first_shot) const {
    std::vector<uint8_t> out(shots);
    for (size_t i = 0; i < shots; i++) {
        trim();
        uint64_t rng = LossDecoder::shot_seed(seed, first_shot + i);
        const Reading r = sample_block(0, top_, rng);
        const bool wrong = r.outcome || r.frame.sign[0] || r.frame.sign[2];  // relative to the noiseless signs
        out[i] = !r.success ? 1 : wrong ? 2 : 0;
    }
    return out;
}

} // namespace graphsim
