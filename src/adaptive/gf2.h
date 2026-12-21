// gf2.h
//
// Small helpers shared by the decoders (LossDecoder, FusionDecoder): Paulis
// as pairs of 64-bit masks, linear equations over GF(2) on up to 64
// coefficients, and the counter-based random numbers that keep sampling the
// same on every machine.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_GF2_H
#define GRAPHSIM_GF2_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "adaptive/graphcode.h"
#include "core/neighborset.h"

namespace graphsim {
namespace gf2 {

inline int popcount64(uint64_t v) { return int(bits::popcount(v)); }

//! Index of the lowest set bit. v must not be 0.
inline int lowest_bit(uint64_t v) { return int(bits::lowest_bit(v)); }

inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

//! A uniform double in [0, 1) from 53 random bits, exact on every platform.
inline double uniform(uint64_t &state) { return double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0); }

//! 'I', 'X', 'Y' or 'Z' for the bits at position q.
inline char letter_at(uint64_t x, uint64_t z, size_t q) {
    const bool xb = (x >> q) & 1, zb = (z >> q) & 1;
    return xb ? (zb ? 'Y' : 'X') : (zb ? 'Z' : 'I');
}

//! 'x', 'y' or 'z' for 'X', 'Y' or 'Z' (in a constraint: the identity or that letter).
inline char lower(char c) { return char(c - 'A' + 'a'); }

//! A Pauli string such as "+XZI" or "-iYI" over n qubits.
inline PauliRow parse_row(const std::string &s, size_t n) {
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

//! Linear equations over GF(2) on up to 64 coefficients, in reduced row echelon form.
struct Affine {
    struct Row {
        uint64_t c, pivot;
        bool rhs;
    };
    std::vector<Row> rows;

    //! Add the equation c . coefficients = rhs. False, leaving it unchanged, if it contradicts the others.
    bool add(uint64_t c, bool rhs) {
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

    //! One solution: the free coefficients set to 0.
    uint64_t solution() const {
        uint64_t c = 0;
        for (const Row &r : rows) {
            if (r.rhs) c |= r.pivot;
        }
        return c;
    }
};

} // namespace gf2
} // namespace graphsim

#endif // GRAPHSIM_GF2_H
