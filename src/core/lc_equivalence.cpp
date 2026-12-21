// lc_equivalence.cpp -- are two registers related by local Clifford operations?
//
// Bouchet's test in the form of Van den Nest, Dehaene and De Moor, "An
// efficient algorithm to recognize local Clifford equivalence of graph
// states", Phys. Rev. A 70, 034302 (2004), arXiv:quant-ph/0405023.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "core/graphsim.h"

namespace {

using Bits = std::vector<uint64_t>;

bool get_bit(const Bits &b, size_t i) { return (b[i >> 6] >> (i & 63)) & 1; }
void flip_bit(Bits &b, size_t i) { b[i >> 6] ^= uint64_t(1) << (i & 63); }
void xor_into(Bits &dst, const Bits &src) {
    for (size_t w = 0; w < dst.size(); w++) dst[w] ^= src[w];
}

/* A basis of the null space of the rows (each `cols` bits wide), over GF(2). */
std::vector<Bits> null_space(std::vector<Bits> rows, size_t cols) {
    const size_t words = (cols + 63) / 64;
    std::vector<size_t> pivot_col;
    size_t rank = 0;
    for (size_t c = 0; c < cols && rank < rows.size(); c++) {
        size_t p = rank;
        while (p < rows.size() && !get_bit(rows[p], c)) p++;
        if (p == rows.size()) continue;
        std::swap(rows[p], rows[rank]);
        for (size_t r = 0; r < rows.size(); r++) {
            if (r != rank && get_bit(rows[r], c)) xor_into(rows[r], rows[rank]);
        }
        pivot_col.push_back(c);
        rank++;
    }
    std::vector<bool> is_pivot(cols, false);
    for (size_t c : pivot_col) is_pivot[c] = true;
    std::vector<Bits> basis;
    for (size_t f = 0; f < cols; f++) {
        if (is_pivot[f]) continue;
        Bits v(words, 0);
        flip_bit(v, f);
        for (size_t r = 0; r < rank; r++) {
            if (get_bit(rows[r], f)) flip_bit(v, pivot_col[r]);
        }
        basis.push_back(v);
    }
    return basis;
}

/* Bouchet's test on one connected component, the vertices vs of both graphs
(adjacency t for the first, u for the second). Returns (a, b, c, d) per vertex
of vs for a local Clifford Q = [[A, B], [C, D]] (acting on (x; z)) that maps the
generators [I; t] into the span of [I; u]: u A + u B t + C + D t = 0 (Eq. 4 of
Van den Nest et al., in our notation), with a d + b c = 1 on every qubit. */
using Solution = std::vector<std::array<bool, 4>>;

std::vector<Solution> solve_connected(const std::vector<std::vector<bool>> &t, const std::vector<std::vector<bool>> &u,
                                      const std::vector<size_t> &vs, size_t limit = 1) {
    const size_t m = vs.size(), cols = 4 * m, words = (cols + 63) / 64;
    // Unknowns: a_k, b_k, c_k, d_k in columns k, m + k, 2m + k, 3m + k.
    std::vector<Bits> rows;
    rows.reserve(m * m);
    for (size_t j = 0; j < m; j++) {
        for (size_t k = 0; k < m; k++) {
            Bits r(words, 0);
            if (u[vs[j]][vs[k]]) flip_bit(r, k);              // u_jk a_k
            for (size_t i = 0; i < m; i++) {                   // sum_i u_ji t_ik b_i
                if (u[vs[j]][vs[i]] && t[vs[i]][vs[k]]) flip_bit(r, m + i);
            }
            if (j == k) flip_bit(r, 2 * m + j);                // delta_jk c_j
            if (t[vs[j]][vs[k]]) flip_bit(r, 3 * m + j);       // t_jk d_j
            rows.push_back(r);
        }
    }
    const std::vector<Bits> basis = null_space(rows, cols);
    auto valid = [m](const Bits &v) {
        for (size_t i = 0; i < m; i++) {
            const bool a = get_bit(v, i), b = get_bit(v, m + i), c = get_bit(v, 2 * m + i), d = get_bit(v, 3 * m + i);
            if (!((a && d) ^ (b && c))) return false;
        }
        return true;
    };
    // Lemma 1 of Van den Nest et al. (from Bouchet): with at most 4 basis
    // vectors, try the whole space; with more, a solution exists exactly when a
    // sum of two basis vectors is one. (The basis vectors are tried as well.)
    // Up to `limit` solutions (different ones give different, equally valid
    // local Cliffords: lc_sequence picks the one with the fewest steps).
    std::vector<Bits> found;
    auto consider = [&](const Bits &v) {
        if (found.size() < limit && valid(v)) found.push_back(v);
    };
    if (basis.size() <= 4) {
        for (uint32_t mask = 1; mask < (uint32_t(1) << basis.size()) && found.size() < limit; mask++) {
            Bits v(words, 0);
            for (size_t i = 0; i < basis.size(); i++) {
                if (mask >> i & 1) xor_into(v, basis[i]);
            }
            consider(v);
        }
    } else {
        for (size_t i = 0; i < basis.size() && found.size() < limit; i++) {
            consider(basis[i]);
            for (size_t j = i + 1; j < basis.size() && found.size() < limit; j++) {
                Bits v = basis[i];
                xor_into(v, basis[j]);
                consider(v);
            }
        }
    }
    std::vector<Solution> out;
    for (const Bits &f : found) {
        Solution sol(m);
        for (size_t i = 0; i < m; i++) {
            sol[i] = {get_bit(f, i), get_bit(f, m + i), get_bit(f, 2 * m + i), get_bit(f, 3 * m + i)};
        }
        out.push_back(sol);
    }
    return out;
}

/* The X and Z parts (2 bits: x | z << 1) of o X o^dagger and o Z o^dagger, for
each of the 24 local Cliffords. Read off one-qubit registers, so they follow
the simulator's own conventions. */
struct Images {
    int x[24], z[24];
    Images() {
        auto bits = [](const std::string &s) {
            const char c = s.back();
            return (c == 'X' || c == 'Y' ? 1 : 0) | (c == 'Z' || c == 'Y' ? 2 : 0);
        };
        for (int o = 0; o < 24; o++) {
            GraphRegister plus(1);  // H|0> = |+>, stabilized by X
            plus.local_op(0, lco_H);
            plus.local_op(0, LocCliffOp(o));
            x[o] = bits(plus.stabilizer_list()[0]);
            GraphRegister zero(1);  // a new qubit is |0>, stabilized by Z
            zero.local_op(0, LocCliffOp(o));
            z[o] = bits(zero.stabilizer_list()[0]);
        }
    }
};

const Images &images() {
    static const Images table;
    return table;
}

/* A local Clifford whose action on Paulis, up to sign, is the symplectic map
x' = a x + b z, z' = c x + d z. */
LocCliffOp clifford_for(bool a, bool b, bool c, bool d) {
    const int want_x = int(a) | int(c) << 1, want_z = int(b) | int(d) << 1;
    for (int o = 0; o < 24; o++) {
        if (images().x[o] == want_x && images().z[o] == want_z) return LocCliffOp(o);
    }
    throw std::logic_error("No local Clifford has this symplectic action.");
}

/* Signs and X/Z bits of canonical_stabilizers(). */
struct SignedRows {
    std::vector<bool> minus;
    std::vector<Bits> x, z;
};

SignedRows signed_rows(const GraphRegister &gr) {
    const size_t n = gr.num_qubits(), words = (n + 63) / 64;
    SignedRows out;
    for (const std::string &s : gr.canonical_stabilizers()) {
        size_t start = 0;
        bool minus = false;
        while (start < s.size() && (s[start] == '+' || s[start] == '-' || s[start] == 'i' || s[start] == ' ')) {
            if (s[start] == '-') minus = !minus;
            start++;
        }
        Bits x(words, 0), z(words, 0);
        for (size_t q = 0; q < n; q++) {
            const char c = s[start + q];
            if (c == 'X' || c == 'Y') flip_bit(x, q);
            if (c == 'Z' || c == 'Y') flip_bit(z, q);
        }
        out.minus.push_back(minus);
        out.x.push_back(x);
        out.z.push_back(z);
    }
    return out;
}

using Adjacency = std::vector<std::vector<bool>>;

Adjacency adjacency(const GraphRegister &gr) {
    const size_t n = gr.num_qubits();
    Adjacency m(n, std::vector<bool>(n, false));
    for (size_t i = 0; i < n; i++) {
        for (VertexIndex j : gr.vertices[i].neighbors) m[i][j] = true;
    }
    return m;
}

/* Bouchet's test per connected component: for each, its vertices and up to
`limit` solutions (a, b, c, d per vertex) of a local Clifford that maps the
graph state of t to that of u there (up to Paulis). Nothing when there is
none. */
struct Component {
    std::vector<size_t> vs;
    std::vector<Solution> solutions;
};

std::optional<std::vector<Component>> bouchet_components(const Adjacency &t, const Adjacency &u, size_t limit) {
    const size_t n = t.size();
    // Local complementation keeps the connected components, so equivalent
    // graphs have the same ones, and the equations below split over them.
    // Bouchet's lemma is about connected graphs, so solve each on its own.
    auto components = [n](const std::vector<std::vector<bool>> &m) {
        std::vector<int> comp(n, -1);
        int count = 0;
        for (size_t s = 0; s < n; s++) {
            if (comp[s] >= 0) continue;
            std::vector<size_t> stack = {s};
            comp[s] = count;
            while (!stack.empty()) {
                const size_t v = stack.back();
                stack.pop_back();
                for (size_t w = 0; w < n; w++) {
                    if (m[v][w] && comp[w] < 0) {
                        comp[w] = count;
                        stack.push_back(w);
                    }
                }
            }
            count++;
        }
        return comp;
    };
    const std::vector<int> ct = components(t), cu = components(u);
    // Same partition: the first vertex of each component gives the same labels.
    if (ct != cu) return std::nullopt;

    std::vector<Component> out;
    const int num_components = n ? *std::max_element(ct.begin(), ct.end()) + 1 : 0;
    for (int comp = 0; comp < num_components; comp++) {
        std::vector<size_t> vs;
        for (size_t v = 0; v < n; v++) {
            if (ct[v] == comp) vs.push_back(v);
        }
        auto sols = solve_connected(t, u, vs, limit);
        if (sols.empty()) return std::nullopt;
        out.push_back({vs, std::move(sols)});
    }
    return out;
}

/* Per vertex, the symplectic map (a, b, c, d) of a local Clifford that maps
the graph state of t to that of u (up to Paulis), or nothing. */
std::optional<Solution> bouchet(const Adjacency &t, const Adjacency &u) {
    const auto comps = bouchet_components(t, u, 1);
    if (!comps) return std::nullopt;
    Solution q(t.size());
    for (const Component &c : *comps) {
        for (size_t i = 0; i < c.vs.size(); i++) q[c.vs[i]] = c.solutions[0][i];
    }
    return q;
}

}  // namespace

std::optional<vector<LocCliffOp>> GraphRegister::lc_operation(const GraphRegister &other) const {
    const size_t n = num_qubits();
    if (other.num_qubits() != n) return std::nullopt;
    if (n == 0) return vector<LocCliffOp>();

    const auto t = adjacency(*this), u = adjacency(other);
    const auto sol = bouchet(t, u);
    if (!sol) return std::nullopt;
    const std::vector<std::array<bool, 4>> &q = *sol;

    // Undo this register's VOPs, apply Q, apply the other's VOPs. The result is
    // the other state up to a Pauli, which comes from the signs.
    GraphRegister work(*this);
    vector<LocCliffOp> ops(n, lco_Id);
    for (size_t i = 0; i < n; i++) {
        const LocCliffOp c = clifford_for(q[i][0], q[i][1], q[i][2], q[i][3]);
        ops[i] = other.vertices[i].byprod * c * vertices[i].byprod.herm_adjoint();
        work.local_op(i, ops[i]);
    }
    const SignedRows have = signed_rows(work), want = signed_rows(other);
    // Find a Pauli P (bits px, pz) that anticommutes with exactly the rows whose
    // signs differ: sum_q px_q gz_q + pz_q gx_q = differs, for each row g.
    const size_t pw = (2 * n + 1 + 63) / 64;
    std::vector<Bits> eq;
    for (size_t r = 0; r < n; r++) {
        if (have.x[r] != want.x[r] || have.z[r] != want.z[r]) {
            throw std::logic_error("lc_operation: the stabilizer groups do not match.");
        }
        Bits e(pw, 0);
        for (size_t q = 0; q < n; q++) {
            if (get_bit(have.z[r], q)) flip_bit(e, q);      // px_q
            if (get_bit(have.x[r], q)) flip_bit(e, n + q);  // pz_q
        }
        if (have.minus[r] != want.minus[r]) flip_bit(e, 2 * n);
        eq.push_back(e);
    }
    // Solve by elimination; the rows are independent, so it always has a solution.
    std::vector<size_t> piv;
    size_t rank = 0;
    for (size_t c = 0; c < 2 * n && rank < eq.size(); c++) {
        size_t p = rank;
        while (p < eq.size() && !get_bit(eq[p], c)) p++;
        if (p == eq.size()) continue;
        std::swap(eq[p], eq[rank]);
        for (size_t r = 0; r < eq.size(); r++) {
            if (r != rank && get_bit(eq[r], c)) xor_into(eq[r], eq[rank]);
        }
        piv.push_back(c);
        rank++;
    }
    for (size_t r = 0; r < rank; r++) {
        if (!get_bit(eq[r], 2 * n)) continue;
        const size_t c = piv[r];
        const LocCliffOp pauli = c < n ? lco_X : lco_Z;
        const size_t q = c < n ? c : c - n;
        ops[q] = pauli * ops[q];
        work.local_op(q, pauli);
    }
    if (work.canonical_stabilizers() != other.canonical_stabilizers()) {
        throw std::logic_error("lc_operation: the local Clifford found does not map the states.");
    }
    return ops;
}

bool GraphRegister::lc_equivalent(const GraphRegister &other) const { return lc_operation(other).has_value(); }

/* Local complementations from Bouchet's solution. Q (per vertex (a, b, c, d),
acting on (x; z)) maps the stabilizer [I; t] of this graph into the span of
[I; u]. Local complementation at v is, up to Paulis, the local Clifford with
symplectic map [[1, 1], [0, 1]] on v and [[1, 0], [1, 1]] on its neighbours;
both are their own inverses, so after it Q * L maps the new graph to u. On
the vertices that changes b_v to a_v + b_v at v and a_w to a_w + b_w at each
neighbour w, and nothing else.

Once every b is 0, Q is the identity and the graphs are equal: the x part of
Q [I; t] is then A, which must be invertible (A = I, so D = I), and the z part
C + t must equal u, whose diagonal is zero (C = 0, t = u). So:

- a vertex v with b_v = a_v = 1: complement at v, which clears b_v;
- otherwise every vertex S with b = 1 has a = 0. The x part A + B t is
  invertible, so t restricted to S is too, and a vertex v in S has a
  neighbour in S. Complementing at v sets a = 1 on those neighbours (and
  keeps b_v), so the first case comes next.

Each b is cleared within two steps: at most 2n local complementations. */
namespace {

/* The steps above for one solution q, on a copy of t (which they update). */
vector<VertexIndex> greedy_sequence(Adjacency &t, Solution q) {
    const size_t n = t.size();
    vector<VertexIndex> seq;
    auto complement = [&](size_t v) {
        std::vector<size_t> nbrs;
        for (size_t w = 0; w < n; w++) {
            if (t[v][w]) nbrs.push_back(w);
        }
        for (size_t i = 0; i < nbrs.size(); i++) {
            for (size_t j = i + 1; j < nbrs.size(); j++) {
                t[nbrs[i]][nbrs[j]] = t[nbrs[j]][nbrs[i]] = !t[nbrs[i]][nbrs[j]];
            }
        }
        // Q * L: v's second column gains its first; each neighbour's first column gains its second.
        q[v][1] = q[v][1] ^ q[v][0];
        q[v][3] = q[v][3] ^ q[v][2];
        for (size_t w : nbrs) {
            q[w][0] = q[w][0] ^ q[w][1];
            q[w][2] = q[w][2] ^ q[w][3];
        }
        seq.push_back(v);
    };
    for (size_t steps = 0;; steps++) {
        if (steps > 2 * n + 1) throw std::logic_error("lc_sequence: no progress.");
        size_t ready = n, waiting = n;
        for (size_t v = 0; v < n; v++) {
            if (!q[v][1]) continue;
            if (q[v][0]) {
                ready = v;
                break;
            }
            if (waiting == n) waiting = v;
        }
        if (ready < n) {
            complement(ready);
        } else if (waiting < n) {
            complement(waiting);
        } else {
            break;
        }
    }
    return seq;
}

}  // namespace

std::optional<vector<VertexIndex>> GraphRegister::lc_sequence(const GraphRegister &other) const {
    const size_t n = num_qubits();
    if (other.num_qubits() != n) return std::nullopt;
    Adjacency t = adjacency(*this);
    const Adjacency u = adjacency(other);
    // Bouchet's solution is not unique, and each gives its own sequence: try
    // up to 32 per connected component and keep the shortest. Components do
    // not interact, so each is done on its own (the rest set to the identity).
    const auto comps = bouchet_components(t, u, 32);
    if (!comps) return std::nullopt;
    vector<VertexIndex> seq;
    for (const Component &c : *comps) {
        // Already equal here: nothing to do (a solution found may still be a
        // nontrivial symmetry of the graph, which would take steps).
        bool equal = true;
        for (size_t i : c.vs) {
            for (size_t j : c.vs) equal = equal && t[i][j] == u[i][j];
        }
        if (equal) continue;
        std::optional<vector<VertexIndex>> best;
        Adjacency best_t;
        for (const Solution &sol : c.solutions) {
            Solution q(n, {true, false, false, true});
            for (size_t i = 0; i < c.vs.size(); i++) q[c.vs[i]] = sol[i];
            Adjacency work = t;
            vector<VertexIndex> s = greedy_sequence(work, q);
            if (!best || s.size() < best->size()) {
                best = std::move(s);
                best_t = std::move(work);
            }
        }
        seq.insert(seq.end(), best->begin(), best->end());
        t = std::move(best_t);
    }
    if (t != u) throw std::logic_error("lc_sequence: the graphs do not match at the end.");
    return seq;
}
