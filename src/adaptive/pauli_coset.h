// pauli_coset.h
//
// The linear algebra shared by LossDecoder and FusionDecoder: which products
// of an operator and stabilizer generators meet conditions on single qubits.
//
// Every question the decoders ask is whether some element of a coset
// base * prod(g_i^c_i) is the identity on lost qubits, the identity or the
// measured Pauli on measured qubits, and so on. Each condition is one or two
// linear equations over GF(2) on the coefficients c, so the answer is a
// Gaussian elimination with at most 64 coefficients (one word).
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_PAULI_COSET_H
#define GRAPHSIM_PAULI_COSET_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "adaptive/gf2.h"
#include "adaptive/graphcode.h"

namespace graphsim {
namespace gf2 {

//! A Pauli on up to 64 positions, without its sign.
struct Bits {
    uint64_t x = 0, z = 0;
    uint64_t support() const { return x | z; }
};

inline Bits to_bits(const PauliRow &r, size_t width) {
    Bits b;
    for (size_t q = 0; q < width; q++) {
        if (r.xbit(q)) b.x |= uint64_t(1) << q;
        if (r.zbit(q)) b.z |= uint64_t(1) << q;
    }
    return b;
}

//! The Paulis base * prod(gens[i] for i in c) over `width` positions, for a coefficient mask c.
class PauliCoset {
  public:
    PauliCoset() = default;
    PauliCoset(PauliRow base, std::vector<PauliRow> gens, size_t width)
        : base_row_(std::move(base)), gen_rows_(std::move(gens)), base_(to_bits(base_row_, width)), colx_(width),
          colz_(width) {
        if (gen_rows_.size() > 64) throw std::logic_error("More than 64 stabilizer generators.");
        for (size_t i = 0; i < gen_rows_.size(); i++) {
            const Bits g = to_bits(gen_rows_[i], width);
            gens_.push_back(g);
            for (size_t q = 0; q < width; q++) {
                colx_[q] |= ((g.x >> q) & 1) << i;
                colz_[q] |= ((g.z >> q) & 1) << i;
            }
        }
    }

    //! The element with coefficients c, without its sign.
    Bits at(uint64_t c) const {
        Bits b = base_;
        for (; c; c &= c - 1) {
            const Bits &g = gens_[size_t(lowest_bit(c))];
            b.x ^= g.x;
            b.z ^= g.z;
        }
        return b;
    }

    //! The element with coefficients c, with its sign.
    PauliRow row(uint64_t c) const {
        PauliRow r = base_row_;
        for (; c; c &= c - 1) r.multiply_by(gen_rows_[size_t(lowest_bit(c))]);
        return r;
    }

    /*! Require that position q is `what`: 'I' the identity, 'X'/'Y'/'Z' that
    letter, 'x'/'y'/'z' the identity or that letter. False if no element is left. */
    bool constrain(Affine &a, size_t q, char what) const {
        // Bit q of x is base.x_q + sum_i c_i gens[i].x_q, so x_q = v reads colx[q] . c = v + base.x_q.
        const bool bx = (base_.x >> q) & 1, bz = (base_.z >> q) & 1;
        const uint64_t cx = colx_[q], cz = colz_[q];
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

    /*! Require that an even number of the element's bits x_p, z_p, x_q, z_q
    are set among those in v (bits 0 to 3, in that order). */
    bool constrain_parity(Affine &a, size_t p, size_t q, unsigned v) const {
        uint64_t c = 0;
        bool rhs = false;
        if (v & 1) c ^= colx_[p], rhs ^= (base_.x >> p) & 1;
        if (v & 2) c ^= colz_[p], rhs ^= (base_.z >> p) & 1;
        if (v & 4) c ^= colx_[q], rhs ^= (base_.x >> q) & 1;
        if (v & 8) c ^= colz_[q], rhs ^= (base_.z >> q) & 1;
        return a.add(c, rhs);
    }

    /*! Force the positions q + shift, for q in order, to the identity,
    skipping each one that would leave no element. Afterwards every element
    left is non-identity exactly on the skipped positions (later equations
    only shrink the set), so its support there cannot be made smaller by
    dropping any one qubit. */
    void minimize(Affine &a, const std::vector<size_t> &order, size_t shift = 0) const {
        for (size_t q : order) {
            Affine b = a;
            if (constrain(b, q + shift, 'I')) a = std::move(b);
        }
    }

  private:
    PauliRow base_row_;
    std::vector<PauliRow> gen_rows_;
    Bits base_;
    std::vector<Bits> gens_;
    std::vector<uint64_t> colx_, colz_;  // per position: which generators have an X (Z) bit there
};

/*! The positions in `free` in the orders a planner minimizes over: the first
position of an order is avoided most. The first order puts the least reliable
qubits first (when a transmission is given), then the highest; the others
shuffle it with a generator started from `seed`, so a decoding is the same on
every machine. */
inline std::vector<std::vector<size_t>> elimination_orders(uint64_t free, const std::vector<double> &transmission,
                                                           uint64_t seed, size_t count) {
    std::vector<size_t> base;
    for (uint64_t m = free; m; m &= m - 1) base.push_back(size_t(lowest_bit(m)));
    std::stable_sort(base.begin(), base.end(), [&](size_t a, size_t b) {
        if (!transmission.empty() && transmission[a] != transmission[b]) return transmission[a] < transmission[b];
        return a > b;
    });
    std::vector<std::vector<size_t>> out = {base};
    if (base.size() < 2) return out;
    for (size_t i = 1; i < count; i++) {
        std::vector<size_t> o = base;
        for (size_t j = o.size() - 1; j > 0; j--) std::swap(o[j], o[size_t(splitmix64(seed) % (j + 1))]);
        out.push_back(std::move(o));
    }
    return out;
}

//! A hash of 64-bit words, added one at a time. The same on every machine.
class WordHash {
  public:
    void add(uint64_t word) {
        state_ ^= word;
        hash_ ^= splitmix64(state_);
    }
    uint64_t value() const { return hash_; }

  private:
    uint64_t state_ = 0, hash_ = 0;
};

} // namespace gf2
} // namespace graphsim

#endif // GRAPHSIM_PAULI_COSET_H
