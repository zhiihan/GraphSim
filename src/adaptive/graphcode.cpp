// graphcode.cpp
//
// See graphcode.h. GPL-2.0-or-later, like the rest of GraphSim.

#include "adaptive/graphcode.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

#include "core/stabilizer.h"

namespace graphsim {

namespace {

size_t words_for(size_t bits) { return (bits + 63) / 64; }

std::string row_text(const PauliRow &row, size_t len) {
    static const char *signs[] = {"+", "+i", "-", "-i"};
    std::string s = signs[row.phase & 3];
    for (size_t q = 0; q < len; q++) s += row.letter(q);
    return s;
}

int popcount64(uint64_t v) { return (int)bits::popcount(v); }

std::string join(const std::vector<VertexIndex> &vs) {
    std::string out;
    for (size_t i = 0; i < vs.size(); i++) out += (i ? ", " : "") + std::to_string(vs[i]);
    return out;
}

// Restrict a row on all qubits to the given columns, keeping its phase.
PauliRow restrict(const PauliRow &row, const std::vector<VertexIndex> &cols) {
    PauliRow out(cols.size());
    for (size_t j = 0; j < cols.size(); j++) out.set(j, row.letter(cols[j]));
    out.phase = row.phase;
    return out;
}

// Gaussian elimination to reduced row echelon form over the given columns.
// A column is (qubit, is_z). Rows [start, end) take part; pivot rows are moved
// to the front of that range in column order. Returns the number of pivots
// and, for each pivot, its column index.
size_t eliminate(std::vector<PauliRow> &rows, size_t start, size_t end,
                 const std::vector<std::pair<size_t, bool>> &columns, std::vector<size_t> *pivot_columns = nullptr) {
    size_t r = start;
    for (size_t c = 0; c < columns.size() && r < end; c++) {
        const size_t q = columns[c].first;
        const bool is_z = columns[c].second;
        auto bit = [&](const PauliRow &row) { return is_z ? row.zbit(q) : row.xbit(q); };
        size_t piv = r;
        while (piv < end && !bit(rows[piv])) piv++;
        if (piv == end) continue;
        std::swap(rows[r], rows[piv]);
        for (size_t i = start; i < end; i++) {
            if (i != r && bit(rows[i])) rows[i].multiply_by(rows[r]);
        }
        if (pivot_columns) pivot_columns->push_back(c);
        r++;
    }
    return r - start;
}

// Columns qubit by qubit, X before Z: the order Stim's canonical forms use.
std::vector<std::pair<size_t, bool>> columns_of(const std::vector<size_t> &qubits) {
    std::vector<std::pair<size_t, bool>> cols;
    for (size_t q : qubits) {
        cols.push_back({q, false});
        cols.push_back({q, true});
    }
    return cols;
}

std::vector<size_t> iota(size_t n) {
    std::vector<size_t> v(n);
    for (size_t i = 0; i < n; i++) v[i] = i;
    return v;
}

// Each of the 24 local Cliffords as H and S gates in time order (shortest
// first), found by breadth-first search over GraphSim's own multiplication.
const std::vector<std::string> &vop_words() {
    static const std::vector<std::string> words = [] {
        std::vector<std::string> w(num_LocCliffOps);
        std::vector<bool> seen(num_LocCliffOps, false);
        std::vector<LocCliffOp> queue = {lco_Id};
        seen[lco_Id.op] = true;
        for (size_t i = 0; i < queue.size(); i++) {
            LocCliffOp cur = queue[i];
            for (char g : {'H', 'S'}) {
                LocCliffOp next = (g == 'H' ? lco_H : lco_S) * cur;
                if (!seen[next.op]) {
                    seen[next.op] = true;
                    w[next.op] = w[cur.op] + g;
                    queue.push_back(next);
                }
            }
        }
        return w;
    }();
    return words;
}

double binomial(size_t n, size_t k) {
    return std::exp(std::lgamma((double)n + 1) - std::lgamma((double)k + 1) - std::lgamma((double)(n - k) + 1));
}

} // namespace

// ----- PauliRow -----

PauliRow::PauliRow(size_t num_qubits) : x(words_for(num_qubits), 0), z(words_for(num_qubits), 0) {}

void PauliRow::set(size_t q, char pauli) {
    uint64_t m = uint64_t(1) << (q & 63);
    bool xb = pauli == 'X' || pauli == 'Y', zb = pauli == 'Z' || pauli == 'Y';
    x[q >> 6] = xb ? x[q >> 6] | m : x[q >> 6] & ~m;
    z[q >> 6] = zb ? z[q >> 6] | m : z[q >> 6] & ~m;
}

char PauliRow::letter(size_t q) const { return "IZXY"[(xbit(q) ? 2 : 0) + (zbit(q) ? 1 : 0)]; }

void PauliRow::multiply_by(const PauliRow &o) {
    // Letter products that pick up +i: XY, YZ, ZX; -i: YX, ZY, XZ.
    int ph = 0;
    for (size_t w = 0; w < x.size(); w++) {
        uint64_t x1 = x[w], z1 = z[w], x2 = o.x[w], z2 = o.z[w];
        uint64_t plus = (x1 & ~z1 & x2 & z2) | (x1 & z1 & ~x2 & z2) | (~x1 & z1 & x2 & ~z2);
        uint64_t minus = (x1 & z1 & x2 & ~z2) | (~x1 & z1 & x2 & z2) | (x1 & ~z1 & ~x2 & z2);
        ph += popcount64(plus) - popcount64(minus);
        x[w] = x1 ^ x2;
        z[w] = z1 ^ z2;
    }
    phase = (unsigned)(((int)phase + (int)o.phase + ph) % 4 + 4) % 4;
}

bool PauliRow::commutes_with(const PauliRow &o) const {
    int parity = 0;
    for (size_t w = 0; w < x.size(); w++) parity ^= popcount64((x[w] & o.z[w]) ^ (z[w] & o.x[w])) & 1;
    return parity == 0;
}

// ----- GraphCode -----

GraphCode::GraphCode(const GraphRegister &reg, const std::vector<VertexIndex> &inputs)
    : reg_(reg), inputs_(inputs) {
    const size_t N = reg.num_qubits();
    if (inputs.empty()) throw std::invalid_argument("A graph code needs at least one input vertex.");
    std::vector<bool> is_input(N, false);
    for (VertexIndex v : inputs) {
        if (v >= N) {
            throw std::invalid_argument("Input vertex " + std::to_string(v) + " is out of range for a register of " +
                                        std::to_string(N) + " qubits.");
        }
        if (is_input[v]) throw std::invalid_argument("Input vertex " + std::to_string(v) + " is listed twice.");
        is_input[v] = true;
    }
    for (VertexIndex v = 0; v < N; v++) {
        if (!is_input[v]) qubits_.push_back(v);
    }
    if (qubits_.empty()) throw std::invalid_argument("Every vertex is an input, so there are no code qubits.");

    // The register's stabilizer generators as bit rows.
    std::vector<VertexIndex> all(N);
    for (size_t i = 0; i < N; i++) all[i] = (VertexIndex)i;
    Stabilizer st(reg, all);
    std::vector<PauliRow> rows(N, PauliRow(N));
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) rows[i].set(j, "IXYZ"[st.paulis[i][j].op]);
        rows[i].phase = st.rowsigns[i].ph & 3;
    }
    const std::vector<PauliRow> generators = rows;  // row v is vertex v's generator

    // Reduce on the input columns (input by input, X before Z). The inputs
    // are maximally entangled with the code qubits exactly when all 2k
    // columns have a pivot.
    std::vector<size_t> input_qubits(inputs.begin(), inputs.end());
    size_t rank = eliminate(rows, 0, N, columns_of(input_qubits));
    const size_t k = inputs.size();
    if (rank < 2 * k) {
        // Find a stabilizer element that lives on the inputs alone.
        std::vector<PauliRow> copy = rows;
        size_t r = eliminate(copy, 0, N, columns_of(std::vector<size_t>(qubits_.begin(), qubits_.end())));
        std::string witness;
        if (r < N) {
            PauliRow on_inputs = restrict(copy[r], inputs);
            witness = " The state has the stabilizer " + row_text(on_inputs, k) + " on inputs " + join(inputs) +
                      " alone.";
        }
        throw std::invalid_argument("The inputs " + join(inputs) +
                                    " are not maximally entangled with the code qubits, so they do not define a "
                                    "code (the input columns of the stabilizer have rank " +
                                    std::to_string(rank) + ", not " + std::to_string(2 * k) + ")." + witness);
    }

    // Every input column is a pivot, so row 2i is X on input i and row 2i+1 is
    // Z on input i (identity on the other inputs); the rest are the identity
    // on all inputs. The register is (H ⊗ E)|Φ+> (an input in |+> joined to
    // the graph by CZs, as in Hwang and Heo, arXiv:1511.05647), so X on input
    // i goes with the logical Z of qubit i, and Z on input i with its logical X.
    for (size_t i = 2 * k; i < N; i++) stabilizers_.push_back(restrict(rows[i], qubits_));
    eliminate(stabilizers_, 0, stabilizers_.size(), columns_of(iota(qubits_.size())), &stabilizer_pivots_);

    // Logical operators from the graph, as the encoder makes them. The
    // register's generator for vertex v is U K_v U^dagger, with K_v = X_v
    // Z_N(v) and U the VOPs. Fix its part on the inputs with the reduced rows
    // above (row 2j is X on input j, row 2j+1 is Z on input j), so that it is
    // exactly X_i (for Z̄_i) or Z_i (for X̄_i) there, and keep its part on the
    // code qubits. With no VOPs and no edges between inputs, Z̄_i is Z on the
    // neighbors of input i (Hwang and Heo), and X̄_i is the code part of K_b
    // for a neighbor b of input i; of those, the lightest is used. These are
    // the operators of Bell, Pettersson and Paesani (PRX Quantum 4, 020328)
    // with X and Z swapped.
    auto fixed = [&](PauliRow g, size_t i, char letter) {
        for (size_t j = 0; j < k; j++) {
            VertexIndex v = inputs[j];
            bool want_x = j == i && letter == 'X', want_z = j == i && letter == 'Z';
            if (g.xbit(v) != want_x) g.multiply_by(rows[2 * j]);
            if (g.zbit(v) != want_z) g.multiply_by(rows[2 * j + 1]);
        }
        return restrict(g, qubits_);
    };
    auto weight = [&](const PauliRow &r) {
        size_t w = 0;
        for (size_t q = 0; q < qubits_.size(); q++) w += r.letter(q) != 'I';
        return w;
    };
    for (size_t i = 0; i < k; i++) {
        VertexIndex in = inputs[i];
        logical_z_.push_back(fixed(generators[in], i, 'X'));
        std::vector<VertexIndex> nbs(reg.vertices[in].neighbors.begin(), reg.vertices[in].neighbors.end());
        std::sort(nbs.begin(), nbs.end());
        std::optional<PauliRow> best;
        for (VertexIndex b : nbs) {
            if (is_input[b]) continue;
            PauliRow cand = fixed(generators[b], i, 'Z');
            if (!best || weight(cand) < weight(*best)) best = cand;
        }
        // No code-qubit neighbor (possible only with VOPs on the input, or
        // edges between inputs): use the reduced row itself.
        logical_x_.push_back(best ? *best : restrict(rows[2 * i + 1], qubits_));
    }
}

std::vector<std::string> GraphCode::stabilizers() const {
    std::vector<std::string> out;
    for (auto &r : stabilizers_) out.push_back(row_text(r, n()));
    return out;
}

std::vector<std::string> GraphCode::logical_x() const {
    std::vector<std::string> out;
    for (auto &r : logical_x_) out.push_back(row_text(r, n()));
    return out;
}

std::pair<std::vector<std::string>, std::vector<std::string>> GraphCode::canonical_logicals() const {
    // Clear the stabilizers' pivot columns (they are in reduced row echelon
    // form), which leaves one representative per logical operator that
    // depends only on the code, not on the graph that represents it.
    auto cols = columns_of(iota(qubits_.size()));
    auto reduce = [&](PauliRow row) {
        for (size_t s = 0; s < stabilizers_.size(); s++) {
            const size_t q = cols[stabilizer_pivots_[s]].first;
            const bool is_z = cols[stabilizer_pivots_[s]].second;
            if (is_z ? row.zbit(q) : row.xbit(q)) row.multiply_by(stabilizers_[s]);
        }
        return row_text(row, n());
    };
    std::pair<std::vector<std::string>, std::vector<std::string>> out;
    for (auto &r : logical_x_) out.first.push_back(reduce(r));
    for (auto &r : logical_z_) out.second.push_back(reduce(r));
    return out;
}

std::vector<std::string> GraphCode::logical_z() const {
    std::vector<std::string> out;
    for (auto &r : logical_z_) out.push_back(row_text(r, n()));
    return out;
}

GraphCode::Search GraphCode::search(std::optional<size_t> max_weight) const {
    const size_t n = this->n(), k = this->k();
    const size_t ns = stabilizers_.size();
    std::vector<const PauliRow *> gens;
    for (auto &r : stabilizers_) gens.push_back(&r);
    for (size_t i = 0; i < k; i++) {
        gens.push_back(&logical_x_[i]);
        gens.push_back(&logical_z_[i]);
    }
    const size_t m = gens.size();  // n + k
    const size_t W = words_for(m);
    const size_t limit = max_weight ? std::min(*max_weight, n) : n;

    // Search by weight: a Pauli is a nontrivial logical operator when it
    // commutes with every stabilizer but not with some logical operator.
    // syndrome[q][p] has bit r set when letter p (0=X, 1=Z) on qubit q
    // anticommutes with generator r.
    std::vector<std::vector<std::vector<uint64_t>>> syndrome(n, std::vector<std::vector<uint64_t>>(3, std::vector<uint64_t>(W, 0)));
    for (size_t q = 0; q < n; q++) {
        for (size_t r = 0; r < m; r++) {
            bool gx = gens[r]->xbit(q), gz = gens[r]->zbit(q);
            uint64_t bit = uint64_t(1) << (r & 63);
            if (gz) syndrome[q][0][r >> 6] |= bit;       // X anticommutes with Z and Y
            if (gx) syndrome[q][1][r >> 6] |= bit;       // Z anticommutes with X and Y
            if (gx != gz) syndrome[q][2][r >> 6] |= bit;  // Y anticommutes with X and Z
        }
    }
    std::vector<uint64_t> stab_mask(W, 0);
    for (size_t r = 0; r < ns; r++) stab_mask[r >> 6] |= uint64_t(1) << (r & 63);

    auto is_logical = [&](const std::vector<uint64_t> &s) {
        bool any_logical = false;
        for (size_t w = 0; w < W; w++) {
            if (s[w] & stab_mask[w]) return false;
            if (s[w] & ~stab_mask[w]) any_logical = true;
        }
        return any_logical;
    };

    // Walking the whole group costs 2^m; searching weight w costs C(n, w) 3^w.
    const double group_cost = m < 60 ? std::ldexp(1.0, (int)m) : INFINITY;
    double spent = 0;
    for (size_t w = 1; w <= limit; w++) {
        double level = binomial(n, w) * std::pow(3.0, (double)w);
        if (spent + level > group_cost) {
            // Gray code over all products of generators.
            const size_t QW = words_for(n);
            std::vector<uint64_t> cx(QW, 0), cz(QW, 0), best_x, best_z;
            size_t best = SIZE_MAX;
            uint64_t idx = 0;
            const uint64_t logical_bits = ((m == 64 ? ~uint64_t(0) : (uint64_t(1) << m) - 1)) & ~((uint64_t(1) << ns) - 1);
            for (uint64_t g = 1; g < (uint64_t(1) << m); g++) {
                unsigned flip = bits::lowest_bit(g);
                idx ^= uint64_t(1) << flip;
                const PauliRow &row = *gens[flip];
                size_t weight = 0;
                for (size_t w2 = 0; w2 < QW; w2++) {
                    cx[w2] ^= row.x[w2];
                    cz[w2] ^= row.z[w2];
                    weight += popcount64(cx[w2] | cz[w2]);
                }
                if ((idx & logical_bits) && weight < best) {
                    best = weight;
                    best_x = cx;
                    best_z = cz;
                }
            }
            Search res;
            if (best > limit) return res;
            res.weight = best;
            res.witness = PauliRow(n);
            res.witness.x = best_x;
            res.witness.z = best_z;
            return res;
        }
        spent += level;
        // Depth-first search over supports of size w and letters on them.
        std::vector<size_t> support(w);
        std::vector<int> letters(w);
        std::vector<std::vector<uint64_t>> acc(w + 1, std::vector<uint64_t>(W, 0));
        Search res;
        std::function<bool(size_t, size_t)> dfs = [&](size_t depth, size_t first) -> bool {
            if (depth == w) return is_logical(acc[w]);
            for (size_t q = first; q + (w - depth) <= n; q++) {
                for (int p = 0; p < 3; p++) {
                    for (size_t i = 0; i < W; i++) acc[depth + 1][i] = acc[depth][i] ^ syndrome[q][p][i];
                    support[depth] = q;
                    letters[depth] = p;
                    if (dfs(depth + 1, q + 1)) return true;
                }
            }
            return false;
        };
        if (dfs(0, 0)) {
            res.weight = w;
            res.witness = PauliRow(n);
            for (size_t i = 0; i < w; i++) res.witness.set(support[i], "XZY"[letters[i]]);
            return res;
        }
    }
    return Search{};
}

std::optional<size_t> GraphCode::distance(std::optional<size_t> max_weight) const {
    return search(max_weight).weight;
}

std::optional<std::string> GraphCode::min_weight_logical(std::optional<size_t> max_weight) const {
    Search s = search(max_weight);
    if (!s.weight) return std::nullopt;
    s.witness.phase = 0;
    return row_text(s.witness, n());
}

GraphCode GraphCode::from_edges(const std::vector<std::pair<VertexIndex, VertexIndex>> &edges, VertexIndex input,
                                std::optional<size_t> num_vertices) {
    size_t N = (size_t)input + 1;
    for (const auto &e : edges) N = std::max({N, (size_t)e.first + 1, (size_t)e.second + 1});
    if (num_vertices) {
        if (*num_vertices < N) {
            throw std::invalid_argument("num_vertices is " + std::to_string(*num_vertices) +
                                        " but the edges and input use vertex " + std::to_string(N - 1) + ".");
        }
        N = *num_vertices;
    }
    GraphRegister reg((VertexIndex)N);  // starts in |0>^N
    for (size_t v = 0; v < N; v++) reg.hadamard((VertexIndex)v);  // |+>^N, the empty graph state
    std::set<std::pair<VertexIndex, VertexIndex>> seen;
    for (const auto &e : edges) {
        if (e.first == e.second) {
            throw std::invalid_argument("Edge (" + std::to_string(e.first) + ", " + std::to_string(e.second) +
                                        ") is a self-loop.");
        }
        auto key = std::minmax(e.first, e.second);
        if (!seen.insert(key).second) {
            throw std::invalid_argument("Edge (" + std::to_string(key.first) + ", " + std::to_string(key.second) +
                                        ") is listed twice.");
        }
        reg.add_edge(e.first, e.second);
    }
    return GraphCode(reg, {input});
}

GraphCode GraphCode::from_circuit(const Circuit &circuit, VertexIndex input, uint64_t seed) {
    if (circuit.num_qubits() < 2) {
        throw std::invalid_argument("A graph code needs a circuit on at least 2 qubits (the input and a code qubit).");
    }
    std::mt19937_64 rng(seed);
    ShotResult shot = circuit.run(rng, true);
    return GraphCode(shot.final_register, {input});
}

GraphCode GraphCode::concatenate(const GraphCode &outer, const GraphCode &inner) {
    if (outer.k() != 1 || inner.k() != 1) {
        throw std::invalid_argument("Only codes with one logical qubit can be concatenated.");
    }
    const size_t n = outer.n(), m = inner.n();
    // Wires: the result's vertices, then the outer code qubits, which the inner encoders use up.
    const size_t kept = 1 + n * m;
    std::vector<VertexIndex> wire(n + 1);
    for (size_t i = 0; i < n; i++) wire[outer.qubits_[i]] = VertexIndex(kept + i);
    wire[outer.inputs_[0]] = 0;

    // Prepare the outer register, then encode each of its code qubits.
    const auto &words = vop_words();
    std::ostringstream out;
    out << "H";
    for (VertexIndex w : wire) out << ' ' << w;
    out << '\n';
    for (VertexIndex a = 0; a <= n; a++) {
        for (VertexIndex b : outer.reg_.vertices[a].neighbors) {
            if (a < b) out << "CZ " << wire[a] << ' ' << wire[b] << '\n';
        }
    }
    for (VertexIndex a = 0; a <= n; a++) {
        for (char g : words[outer.reg_.vertices[a].byprod.op]) out << g << ' ' << wire[a] << '\n';
    }
    Circuit circuit(out.str());
    const Circuit encoder = inner.encoder_circuit();
    for (size_t i = 0; i < n; i++) {
        std::vector<VertexIndex> to(m + 1);
        to[inner.inputs_[0]] = VertexIndex(kept + i);
        for (size_t j = 0; j < m; j++) to[inner.qubits_[j]] = VertexIndex(1 + i * m + j);
        for (Instruction ins : encoder.instructions) {
            for (GateTarget &t : ins.targets) {
                if (t.kind == GateTarget::QUBIT) t = GateTarget::qubit(to[size_t(t.value)]);
            }
            circuit.instructions.push_back(std::move(ins));
        }
    }
    // The encoders' feedback undoes their random outcomes, so any seed gives this state.
    std::mt19937_64 rng(0);
    const GraphRegister full = circuit.run(rng, true).final_register;
    GraphRegister reg{VertexIndex(kept)};
    for (VertexIndex v = 0; v < kept; v++) {
        reg.vertices[v].byprod = full.vertices[v].byprod;
        for (VertexIndex w : full.vertices[v].neighbors) {
            if (w >= kept) throw std::logic_error("A measured qubit is still entangled.");
            reg.vertices[v].neighbors.insert(w);
        }
    }
    return GraphCode(reg, {0});
}

Circuit GraphCode::encoder_circuit() const {
    const size_t N = reg_.num_qubits();
    const auto &words = vop_words();
    std::vector<bool> is_input(N, false);
    for (VertexIndex v : inputs_) is_input[v] = true;

    // The register is (U_in ⊗ U_out)|G> = (I ⊗ U_out M U_in^T)|Φ+>
    // = (H ⊗ E)|Φ+> with E = U_out M U_in^T H, where M is the
    // measurement-based encoder of the bare graph G: put the data on the
    // input vertices, the code qubits in |+>, apply the CZs and measure the
    // inputs in X. Outcome 1 on input i applies Z_i to the data before M,
    // which afterwards is M Z_i M^dagger: the code part of the bare graph's
    // stabilizer element that is Z on input i, i.e. the bare code's logical
    // X. Feedback undoes it.
    GraphRegister bare(reg_);
    for (auto &v : bare.vertices) v.byprod = lco_Id;
    GraphCode bare_code(bare, inputs_);

    std::ostringstream out;
    auto gates = [&](VertexIndex q, const std::string &word) {
        for (char g : word) out << g << ' ' << q << '\n';
    };
    // H, then U_in^T: H and S are symmetric, so the transpose runs the word
    // backwards.
    for (VertexIndex v : inputs_) {
        std::string w = words[reg_.vertices[v].byprod.op];
        std::reverse(w.begin(), w.end());
        gates(v, "H" + w);
    }
    out << "RX";
    for (VertexIndex q : qubits_) out << ' ' << q;
    out << "\nTICK\n";
    bool any_edge = false;
    std::ostringstream cz;
    for (VertexIndex a = 0; a < N; a++) {
        for (VertexIndex b : reg_.vertices[a].neighbors) {
            if (a < b) {
                cz << ' ' << a << ' ' << b;
                any_edge = true;
            }
        }
    }
    if (any_edge) out << "CZ" << cz.str() << "\nTICK\n";
    out << "MX";
    for (VertexIndex v : inputs_) out << ' ' << v;
    out << '\n';
    const size_t k = inputs_.size();
    for (size_t i = 0; i < k; i++) {
        const PauliRow &fix = bare_code.logical_x_[i];
        for (size_t j = 0; j < qubits_.size(); j++) {
            char p = fix.letter(j);
            if (p == 'I') continue;
            out << 'C' << p << " rec[-" << (k - i) << "] " << qubits_[j] << '\n';
        }
    }
    for (VertexIndex q : qubits_) gates(q, words[reg_.vertices[q].byprod.op]);
    return Circuit(out.str());
}

} // namespace graphsim
