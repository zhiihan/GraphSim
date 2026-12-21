// flips.h
//
// Maximum-likelihood correction of flipped measurement outcomes.
//
// Some qubits have been measured, each in one Pauli basis, and qubit q's
// outcome is wrong with probability e_q, independently. A check is a set of
// measured qubits whose outcomes have a known parity (a stabilizer), and the
// logical operator is another set, whose parity is wanted (two such sets for
// an arbitrary basis). The flips seen by the checks, the syndrome, say how likely
// it is that the logical parity is flipped too. Sets are 64-bit masks over positions.
//
// Only additions, multiplications and square roots are used, no functions of a
// math library whose rounding varies. Callers compare the results with a relative
// margin, so that decisions are the same on every machine.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_FLIPS_H
#define GRAPHSIM_FLIPS_H

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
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

//! In place: v[s] becomes the sum over c of (-1)^|s & c| v[c].
inline void walsh_hadamard(std::vector<double> &v) {
    for (size_t step = 1; step < v.size(); step *= 2) {
        for (size_t i = 0; i < v.size(); i += 2 * step) {
            for (size_t j = i; j < i + step; j++) {
                const double a = v[j], b = v[j + step];
                v[j] = a + b;
                v[j + step] = a - b;
            }
        }
    }
}

/*! The likeliest entry. The first of those that are equal up to rounding, so
that it is the same on every machine. */
template <class Probabilities>
size_t likeliest(const Probabilities &p) {
    size_t best = 0;
    for (size_t i = 1; i < p.size(); i++) {
        if (p[i] > p[best] * (1 + 1e-9)) best = i;
    }
    return best;
}

/*! What a set of checks says about the logical parities, on average over the
syndromes. There is one parity for a Pauli measurement, two for the arbitrary
basis; f below has a bit for each, set if it is flipped. */
struct Quality {
    double correct = 0;  //!< chance that the maximum-likelihood correction gives every parity right
    /*! sum over syndromes s, and over pairs f < g, of sqrt(P(s, f) P(s, g)). It
    bounds the chance of an error from above and, unlike it, falls with every
    check that says anything, also one that only helps together with others. */
    double overlap = 0;
    //! The chance of each f after the correction; the first is `correct`.
    std::array<double, 4> residual{};
};

/*! Exact, in time r 2^r for r checks: the distribution of the syndrome and the
logical parities is the Walsh-Hadamard transform of the biases of the products
of checks and logical operators. `extra` is the distribution of an independent
flip f of the logical parities that no check sees. The overlap leaves it out. */
inline Quality quality(const std::vector<uint64_t> &checks, const std::vector<uint64_t> &logicals,
                       const std::vector<double> &e, const std::array<double, 4> &extra = {1, 0, 0, 0}) {
    if (checks.size() > 24) throw std::invalid_argument("Too many checks for an exact average (at most 24).");
    const size_t size = size_t(1) << checks.size(), kinds = size_t(1) << logicals.size();
    std::vector<std::vector<double>> t(kinds, std::vector<double>(size));
    std::vector<uint64_t> product(size, 0);
    for (size_t u = 0; u < kinds; u++) {
        uint64_t logical = 0;
        for (size_t i = 0; i < logicals.size(); i++) logical ^= (u >> i) & 1 ? logicals[i] : 0;
        for (size_t c = 0; c < size; c++) {
            if (c) product[c] = product[c & (c - 1)] ^ checks[size_t(gf2::lowest_bit(c))];
            t[u][c] = bias(product[c] ^ logical, e);
        }
        walsh_hadamard(t[u]);
    }
    Quality out;
    std::vector<double> p(kinds), q(kinds);
    for (size_t s = 0; s < size; s++) {
        for (size_t u = 0; u < kinds; u++) p[u] = t[u][s];
        walsh_hadamard(p);
        for (double &v : p) v /= double(kinds);
        for (size_t f = 0; f < kinds; f++) {
            for (size_t g = f + 1; g < kinds; g++) {
                if (p[f] > 0 && p[g] > 0) out.overlap += std::sqrt(p[f] * p[g]);
            }
            q[f] = 0;
            for (size_t g = 0; g < kinds; g++) q[f] += p[g] * extra[f ^ g];
        }
        const size_t best = likeliest(q);
        for (size_t f = 0; f < kinds; f++) out.residual[f] += q[best ^ f];
    }
    for (double &v : out.residual) v = v > 0 ? v / double(size) : 0;
    out.correct = out.residual[0];
    out.overlap /= double(size);
    return out;
}

/*! The joint probabilities of a syndrome (bit i for checks[i]) with each f, the
flips of the logical parities (bit i for logicals[i]). It sums over the flips
that give the syndrome or, if that is more, over the products of the checks
and logical operators: at most about 2^(m/2) terms for m qubits. */
inline std::vector<double> likelihoods(const std::vector<uint64_t> &checks, const std::vector<uint64_t> &logicals,
                                       uint64_t syndrome, const std::vector<double> &e) {
    uint64_t qubits = 0;
    for (uint64_t l : logicals) qubits |= l;
    for (uint64_t c : checks) qubits |= c;
    const size_t m = size_t(gf2::popcount64(qubits)), r = checks.size(), k = logicals.size();
    std::vector<double> p(size_t(1) << k, 0.0);
    // The sum over flips has no cancellation, so it is preferred while it is cheap.
    if (m <= r + k + 16 || m <= 2 * r + k) {
        std::vector<size_t> at;
        for (uint64_t q = qubits; q; q &= q - 1) at.push_back(size_t(gf2::lowest_bit(q)));
        auto pack = [&](uint64_t mask) {
            uint64_t out = 0;
            for (size_t i = 0; i < m; i++) out |= ((mask >> at[i]) & 1) << i;
            return out;
        };
        for (size_t f = 0; f < p.size(); f++) {
            gf2::Affine a;
            bool possible = true;  // no flips give a parity that the others contradict
            for (size_t i = 0; i < k; i++) possible = possible && a.add(pack(logicals[i]), (f >> i) & 1);
            for (size_t i = 0; i < r; i++) possible = possible && a.add(pack(checks[i]), (syndrome >> i) & 1);
            if (!possible) continue;
            const std::vector<uint64_t> free = kernel(a, m);
            uint64_t v = a.solution();
            for (uint64_t i = 0;;) {
                double w = 1.0;
                for (size_t q = 0; q < m; q++) w *= (v >> q) & 1 ? e[at[q]] : 1.0 - e[at[q]];
                p[f] += w;
                if (++i >> free.size()) break;
                v ^= free[size_t(gf2::lowest_bit(i))];  // Gray code: every combination once
            }
        }
        return p;
    }
    uint64_t v = 0;
    bool sign = false;
    std::vector<uint64_t> logical(p.size(), 0);
    for (size_t u = 1; u < p.size(); u++) logical[u] = logical[u & (u - 1)] ^ logicals[size_t(gf2::lowest_bit(u))];
    for (uint64_t i = 0;;) {
        for (size_t u = 0; u < p.size(); u++) {
            const double t = bias(v ^ logical[u], e);
            p[u] += sign ? -t : t;
        }
        if (++i >> r) break;
        const size_t j = size_t(gf2::lowest_bit(i));
        v ^= checks[j];
        sign ^= (syndrome >> j) & 1;
    }
    walsh_hadamard(p);
    const double scale = 1.0 / double(uint64_t(1) << (r + k));
    for (double &x : p) x = x > 0 ? x * scale : 0;
    return p;
}

} // namespace flips
} // namespace graphsim

#endif // GRAPHSIM_FLIPS_H
