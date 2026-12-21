// flips.h
//
// Maximum-likelihood correction of flipped measurement outcomes.
//
// Some qubits have been measured, each in one Pauli basis, and qubit q's
// outcome is wrong with probability e_q, independently. A check is a set of
// measured qubits whose outcomes have a known parity (a stabilizer), and the
// logical operator is another set, whose parity is wanted. The flips seen by
// the checks, the syndrome, say how likely it is that the logical parity
// is flipped too. Sets are 64-bit masks over positions.
//
// Only additions, multiplications and square roots are used, no functions of a
// math library whose rounding varies. Callers compare the results with a relative
// margin, so that decisions are the same on every machine.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_FLIPS_H
#define GRAPHSIM_FLIPS_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "adaptive/gf2.h"

namespace graphsim {
namespace flips {

//! Every solution of the equations is solution() plus a combination of these (num_coefficients of them are in use).
inline std::vector<uint64_t> kernel(const gf2::Affine &a, size_t num_coefficients) {
    uint64_t pivots = 0;
    for (const gf2::Affine::Row &r : a.rows) pivots |= r.pivot;
    std::vector<uint64_t> out;
    for (size_t i = 0; i < num_coefficients; i++) {
        const uint64_t bit = uint64_t(1) << i;
        if (pivots & bit) continue;
        uint64_t v = bit;
        for (const gf2::Affine::Row &r : a.rows) {
            if (r.c & bit) v |= r.pivot;
        }
        out.push_back(v);
    }
    return out;
}

//! E[(-1)^(flips in the mask)]: the product of 1 - 2 e_q over the mask.
inline double bias(uint64_t mask, const std::vector<double> &e) {
    double w = 1.0;
    for (; mask; mask &= mask - 1) w *= 1.0 - 2.0 * e[size_t(gf2::lowest_bit(mask))];
    return w;
}

//! What a set of checks says about the logical parity, on average over the syndromes.
struct Quality {
    double correct = 0;  //!< chance that the maximum-likelihood correction gives the right parity
    /*! sum over syndromes of sqrt(P(s, right) P(s, flipped)). It bounds the
    chance of an error from above and, unlike it, falls with every check
    that says anything, also one that only helps together with others. */
    double overlap = 0;
};

/*! Exact, in time r 2^r for r independent checks: the distribution of the
syndrome is the Walsh-Hadamard transform of the biases of the products of checks. */
inline Quality quality(const std::vector<uint64_t> &checks, uint64_t logical, const std::vector<double> &e) {
    if (checks.size() > 24) throw std::invalid_argument("Too many checks for an exact average (at most 24).");
    const size_t size = size_t(1) << checks.size();
    std::vector<uint64_t> product(size, 0);
    std::vector<double> total(size), diff(size);
    for (size_t c = 0; c < size; c++) {
        if (c) product[c] = product[c & (c - 1)] ^ checks[size_t(gf2::lowest_bit(c))];
        total[c] = bias(product[c], e);
        diff[c] = bias(product[c] ^ logical, e);
    }
    for (std::vector<double> *v : {&total, &diff}) {
        for (size_t step = 1; step < size; step *= 2) {
            for (size_t i = 0; i < size; i += 2 * step) {
                for (size_t j = i; j < i + step; j++) {
                    const double a = (*v)[j], b = (*v)[j + step];
                    (*v)[j] = a + b;
                    (*v)[j + step] = a - b;
                }
            }
        }
    }
    Quality out;
    for (size_t s = 0; s < size; s++) {
        const double right = (total[s] + diff[s]) * 0.5, flipped = (total[s] - diff[s]) * 0.5;
        out.correct += right > flipped ? right : flipped;
        if (right > 0 && flipped > 0) out.overlap += std::sqrt(right * flipped);
    }
    out.correct /= double(size);
    out.overlap /= double(size);
    return out;
}

/*! The joint probabilities of a syndrome (bit i for checks[i]) with the logical
parity right (first) and flipped (second). The checks and the logical must be
independent. It sums over the flips that give the syndrome, 2^(m - r - 1) of
them for m qubits and r checks, or, if that is more, over the 2^r products
of the checks: at most about 2^(m/2) terms. */
inline std::pair<double, double> likelihoods(const std::vector<uint64_t> &checks, uint64_t logical, uint64_t syndrome,
                                             const std::vector<double> &e) {
    uint64_t qubits = logical;
    for (uint64_t c : checks) qubits |= c;
    const size_t m = size_t(gf2::popcount64(qubits)), r = checks.size();
    if (m < r + 1) throw std::logic_error("The checks and the logical operator are not independent.");
    // The sum over flips has no cancellation, so it is preferred while it is cheap.
    if (m - r - 1 <= 16 || m - r - 1 <= r) {
        std::vector<size_t> at;
        for (uint64_t q = qubits; q; q &= q - 1) at.push_back(size_t(gf2::lowest_bit(q)));
        auto pack = [&](uint64_t mask) {
            uint64_t out = 0;
            for (size_t i = 0; i < m; i++) out |= ((mask >> at[i]) & 1) << i;
            return out;
        };
        double p[2];
        for (int flipped = 0; flipped < 2; flipped++) {
            gf2::Affine a;
            bool ok = a.add(pack(logical), flipped);
            for (size_t i = 0; i < r; i++) ok = a.add(pack(checks[i]), (syndrome >> i) & 1) && ok;
            if (!ok) throw std::logic_error("The checks and the logical operator are not independent.");
            const std::vector<uint64_t> free = kernel(a, m);
            uint64_t v = a.solution();
            double sum = 0;
            for (uint64_t i = 0;;) {
                double w = 1.0;
                for (size_t q = 0; q < m; q++) w *= (v >> q) & 1 ? e[at[q]] : 1.0 - e[at[q]];
                sum += w;
                if (++i >> free.size()) break;
                v ^= free[size_t(gf2::lowest_bit(i))];  // Gray code: every combination once
            }
            p[flipped] = sum;
        }
        return {p[0], p[1]};
    }
    double total = 0, diff = 0;
    uint64_t v = 0;
    bool sign = false;
    for (uint64_t i = 0;;) {
        const double t = bias(v, e), d = bias(v ^ logical, e);
        total += sign ? -t : t;
        diff += sign ? -d : d;
        if (++i >> r) break;
        const size_t j = size_t(gf2::lowest_bit(i));
        v ^= checks[j];
        sign ^= (syndrome >> j) & 1;
    }
    const double scale = 0.5 / double(uint64_t(1) << r);
    const double right = (total + diff) * scale, flipped = (total - diff) * scale;
    return {right > 0 ? right : 0, flipped > 0 ? flipped : 0};
}

} // namespace flips
} // namespace graphsim

#endif // GRAPHSIM_FLIPS_H
