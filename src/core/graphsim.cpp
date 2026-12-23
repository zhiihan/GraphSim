// graphsim.cpp

#include "core/graphsim.h"

#include <ctime>
#include <atomic>
#include <random>
#include <utility>
#include <algorithm>
#include <iterator>

//! Lowest-numbered neighbor of a vertex, skipping 'avoid' if any other
//! neighbor exists. Picking by index (instead of storage order)
//! makes the resulting graph the same on every platform and standard library.
static VertexIndex lowest_neighbor(const NeighborSet &nbs, VertexIndex avoid) {
    for (VertexIndex n : nbs) { // in ascending order
        if (n != avoid) return n;
    }
    return avoid;
}

//! The elements of a neighbor set, in ascending order.
static vector<VertexIndex> to_vector(const NeighborSet &nbs) {
    vector<VertexIndex> v;
    v.reserve(nbs.size());
    for (VertexIndex n : nbs) v.push_back(n);
    return v;
}

//! Instantiate a quantum register with 'numQubits' qubits, initally all in
//! state |0>.
/*! Random measurement outcomes come from the register's own generator, seeded
from std::random_device. Call seed() for reproducible outcomes. */
// Library-wide default for GraphRegister::fast_cphase.
static std::atomic<bool> fast_cphase_default(false);

void GraphRegister::set_default_fast_cphase(bool on) { fast_cphase_default = on; }

bool GraphRegister::default_fast_cphase() { return fast_cphase_default; }

GraphRegister::GraphRegister(VertexIndex numQubits)
    : vertices(numQubits), fast_cphase(fast_cphase_default) {
    random_device rd;
    rng.seed(((uint64_t)rd() << 32) ^ (uint64_t)rd());
}

//! Seed the generator used for random measurement outcomes.
void GraphRegister::seed(uint64_t s) { rng.seed(s); }

//! Random coin toss for measurement outcomes.
int GraphRegister::random_bit() { return (int)(rng() >> 63); }

//! Copy constructor
/*! Clones a register */
GraphRegister::GraphRegister(const GraphRegister &gr)
    : vertices(gr.vertices), rng(gr.rng), fast_cphase(gr.fast_cphase) {}

//! Merge another quantum register with this one, returning a new combined register.
GraphRegister GraphRegister::merge(const GraphRegister &other) const {
    GraphRegister result(*this);
    VertexIndex offset = result.vertices.size();
    result.vertices.reserve(offset + other.vertices.size());
    for (const auto &v : other.vertices) {
        result.vertices.emplace_back();
        QubitVertex &new_v = result.vertices.back();
        new_v.byprod = v.byprod;
        for (VertexIndex neighbor : v.neighbors) {
            new_v.neighbors.insert(neighbor + offset);
        }
    }
    // Dense rows are sized for the old number of qubits.
    for (auto &v : result.vertices) v.neighbors.rebalance(result.vertices.size());
    return result;
}

//! Returns the number of qubits in the register.
VertexIndex GraphRegister::num_qubits() const {
    return vertices.size();
}

//! Add an edge to the graph underlying the state.
void GraphRegister::add_edge(VertexIndex v1, VertexIndex v2) {
    assert(v1 != v2);
    if (v1 >= vertices.size() || v2 >= vertices.size()) {
        VertexIndex max_v = std::max(v1, v2);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    vertices[v1].neighbors.insert(v2);
    vertices[v2].neighbors.insert(v1);
    vertices[v1].neighbors.rebalance(vertices.size());
    vertices[v2].neighbors.rebalance(vertices.size());
    // D cerr << "adding edge " << v1 << " - " << v2 << endl;
}

//! Delete an edge to the graph underlying the state.
void GraphRegister::del_edge(VertexIndex v1, VertexIndex v2) {
    if (v1 >= vertices.size() || v2 >= vertices.size()) {
        VertexIndex max_v = std::max(v1, v2);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    vertices[v1].neighbors.erase(v2);
    vertices[v2].neighbors.erase(v1);
    vertices[v1].neighbors.rebalance(vertices.size());
    vertices[v2].neighbors.rebalance(vertices.size());
}

//! Toggle an edge to the graph underlying the state.
/*! (i.e. add it if not present, and delete it if present.) */
void GraphRegister::toggle_edge(VertexIndex v1, VertexIndex v2) {
    if (v1 >= vertices.size() || v2 >= vertices.size()) {
        VertexIndex max_v = std::max(v1, v2);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    int n1 = vertices[v1].neighbors.erase(v2);
    if (n1 == 1) {
        vertices[v2].neighbors.erase(v1);
        vertices[v1].neighbors.rebalance(vertices.size());
        vertices[v2].neighbors.rebalance(vertices.size());
    } else {
        assert(n1 == 0);
        add_edge(v1, v2);
    }
}

//! Prints out the description of the current state
/*! in terms of adjacency lists of the graph and the VOps.*/
void GraphRegister::print_adj_list(ostream &os) const {
    for (VertexIndex i = 0; i < vertices.size(); i++) {
        print_adj_list_line(os, i);
    }
}

//! Prints the line for Vertex i in the adjacency list representation of the
//! state.
void GraphRegister::print_adj_list_line(ostream &os, VertexIndex i) const {
    os << "Vertex " << i << ": VOp " << vertices[i].byprod.get_name()
       << ", neighbors ";
    for (VtxIdxIterConst j = vertices[i].neighbors.begin();
         j != vertices[i].neighbors.end(); j++) {
        os << *j << " ";
    }
    os << endl;
}

// Pybindings for exporting the data
vector<unordered_set<unsigned long>> GraphRegister::adjacency_list() const {
    const size_t n = vertices.size();

    vector<unordered_set<unsigned long>> adj_list(n);

    for (VertexIndex i = 0; i < vertices.size(); i++) {
        for (VtxIdxIterConst j = vertices[i].neighbors.begin();
             j != vertices[i].neighbors.end(); ++j) {
            adj_list[i].insert(*j);
        }
    }
    return adj_list;
}

// Pybindings for exporting the data
vector<string> GraphRegister::vop_list() const {
    const size_t n = vertices.size();

    vector<string> vop_list(n);

    for (VertexIndex i = 0; i < vertices.size(); i++) {
        vop_list[i] = vertices[i].byprod.get_name();
    }
    return vop_list;
}

// Pybindings for exporting the data
vector<string> GraphRegister::stabilizer_list() const {
    const size_t n = vertices.size();
    vector<VertexIndex> all_qubits(n);
    for (VertexIndex i = 0; i < n; i++) all_qubits[i] = i;
    Stabilizer full_stabilizer(*this, all_qubits);

    vector<string> stab_list(n);

    for (unsigned i = 0; i < n; i++) {
        // Start the string with the phase (+ or -)
        string row_str = full_stabilizer.rowsigns[i].get_name();
        
        for (unsigned j = 0; j < n; j++) {
            // Append each Pauli operator (X, Y, Z, or I)
            // substr(0, 1) ensures we get "X" instead of "lco_X"
            row_str += full_stabilizer.paulis[i][j].get_name().substr(0, 1);
        }
        stab_list[i] = row_str;
    }

    return stab_list;
}

/*! Use the cphase look-up table. This is called by cphase after VOps that do
not commute with the cphase gate have been removed as far as possible. */
void GraphRegister::cphase_with_table(VertexIndex v1, VertexIndex v2) {
    // Structure of the table:
    // first index: whether there was an edge between the operands before
    //   (0=no, 1= yes)
    // second and third index: byprod op of v1 and v2
    // third index: information to obtain:
    //    0= whether after the cphase there is an edges
    //    1,2= new values of the byprod ops of v1 and v2Id
    static const unsigned short cphase_tbl[2][24][24][3] =
#include "cphase.tbl"
        ;
    ConnectionInfo ci = getConnectionInfo(v1, v2);
    unsigned op1 = vertices[v1].byprod.op;
    unsigned op2 = vertices[v2].byprod.op;
    // The table must only be used if a vertex has either no
    // non-operand neighbors, or a diagonal byprod op
    assert((!ci.non1) || vertices[v1].byprod.is_diagonal());
    assert((!ci.non2) || vertices[v2].byprod.is_diagonal());
    if (cphase_tbl[ci.wasEdge][op1][op2][0]) {
        add_edge(v1, v2);
    } else {
        del_edge(v1, v2);
    }
    vertices[v1].byprod.op = cphase_tbl[ci.wasEdge][op1][op2][1];
    vertices[v2].byprod.op = cphase_tbl[ci.wasEdge][op1][op2][2];
    // The condition above must also hold afterwards:
    ci = getConnectionInfo(v1, v2);
    assert((!ci.non1) || vertices[v1].byprod.is_diagonal());
    assert((!ci.non2) || vertices[v2].byprod.is_diagonal());
}

/*! Check whether the qubits are connected to each other and to non-operand
 * vertices.*/
ConnectionInfo GraphRegister::getConnectionInfo(VertexIndex v1,
                                                VertexIndex v2) {
    ConnectionInfo ci;
    ci.wasEdge = vertices[v1].neighbors.contains(v2);
    if (!ci.wasEdge) {
        ci.non1 = vertices[v1].neighbors.size() >= 1;
        ci.non2 = vertices[v2].neighbors.size() >= 1;
    } else {
        ci.non1 = vertices[v1].neighbors.size() >= 2;
        ci.non2 = vertices[v2].neighbors.size() >= 2;
    }
    return ci;
}

//! Do a conditional phase gate between the two qubits.
void GraphRegister::cphase(VertexIndex v1, VertexIndex v2) {
    if (v1 >= vertices.size() || v2 >= vertices.size()) {
        VertexIndex max_v = std::max(v1, v2);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
// If there are non-operand neighbors, we can use neighborhood inversion
// to remove the byprod operators.
// These will store whether the operand vertices have nonoperand neighbors.
    if (fast_cphase && cphase_fast(v1, v2)) {
        return;
    }
    ConnectionInfo ci = getConnectionInfo(v1, v2);

    if (ci.non1) {
        remove_byprod_op(v1, v2);
    }
    ci = getConnectionInfo(v1, v2);
    if (ci.non2) {
        remove_byprod_op(v2, v1);
    }
    ci = getConnectionInfo(v1, v2);
    if (ci.non1 && !vertices[v1].byprod.is_diagonal()) {
        // this can happen if v1 was first skipped
        remove_byprod_op(v1, v2);
    }
    cphase_with_table(v1, v2);
}

//! Try to apply a CZ with the O(d) update rules of Hu and Khesin.
/*! Write the state as C|G>, with C the product of the VOps. Then
CZ C|G> = C (1/2)((I + P_1) + (I - P_1) Q_2)|G>, where P = C_1^dag Z C_1 and
Q = C_2^dag Z C_2 are Paulis up to sign (arXiv:2109.10210, Section IV). If P
or Q is +-Z, Table I there gives the new graph by toggling only edges at one
operand, so the update takes O(d) for d the operands' degree:

  (Z, Z): CZ_{1,2} |G>
  (Z, X): prod_{x in N(2)} CZ_{1,x} |G>
  (Z, Y): S_1 Z_1 prod_{x in N(2) + {2}} CZ_{1,x} |G>

where CZ_{x,x} means Z_x. A sign on P multiplies the result by Q_2, and a
sign on Q multiplies it by P_1. The local operators on the left are absorbed
into the VOps.

Returns false, changing nothing, if neither P nor Q is +-Z: then, in the
worst case, any update needs Omega(d^2) edge toggles (Theorem IV.2 there), and
cphase uses the original algorithm. Requires v1 != v2, both in range. */
bool GraphRegister::cphase_fast(VertexIndex v1, VertexIndex v2) {
    assert(v1 != v2 && v1 < vertices.size() && v2 < vertices.size());
    LocCliffOp p = lco_Z;
    LocCliffOp q = lco_Z;
    bool p_neg = p.conjugate(vertices[v1].byprod.herm_adjoint()) == rp_m1;
    bool q_neg = q.conjugate(vertices[v2].byprod.herm_adjoint()) == rp_m1;
    // a is an operand whose Pauli is Z; b is the other one, with Pauli r.
    VertexIndex a, b;
    LocCliffOp r = lco_Z;
    if (p == lco_Z) {
        a = v1;
        b = v2;
        r = q;
    } else if (q == lco_Z) {
        a = v2;
        b = v1;
        r = p;
    } else {
        return false;
    }
    // Signs: (I + P) + (I - P) Q is symmetric in P and Q, and flipping the
    // sign of one of them multiplies the state by the other.
    if (p_neg) {
        vertices[v2].byprod = vertices[v2].byprod * q;
    }
    if (q_neg) {
        vertices[v1].byprod = vertices[v1].byprod * p;
    }
    if (r == lco_Z) {
        toggle_edge(a, b);
        return true;
    }
    // r is X or Y: CZ_{a,x} for every neighbor x of b (Z_a if x == a) ...
    const vector<VertexIndex> nb(vertices[b].neighbors.begin(),
                                 vertices[b].neighbors.end());
    LocCliffOp d = lco_Id;
    for (VertexIndex x : nb) {
        if (x == a) {
            d = lco_Z;
        } else {
            toggle_edge(a, x);
        }
    }
    if (r == lco_Y) {
        // ... and for Y also CZ_{a,b}, then S_a Z_a.
        toggle_edge(a, b);
        d = lco_S * lco_Z * d;
    }
    vertices[a].byprod = vertices[a].byprod * d;
    return true;
}

//! Do a controlled not gate between the vertices vc (control) and vt (target).
void GraphRegister::cnot(VertexIndex vc, VertexIndex vt) {
    if (vc >= vertices.size() || vt >= vertices.size()) {
        VertexIndex max_v = std::max(vc, vt);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    hadamard(vt);
    cphase(vc, vt);
    hadamard(vt);
}

// Bulk edge toggles
//
// Local complementation and X/Y measurements toggle all edges inside a set
// of vertices, or between two sets. Each affected row is updated on its own:
// row u gets the set of u's partners toggled. A row stored as a bitset does
// this with one XOR of the partners' bitset (see neighborset.h), so a local
// complementation about a vertex of degree d costs d row XORs instead of
// d(d-1)/2 edge toggles. Rows stored as sorted lists are merged with the
// partners, which must be in ascending order.

//! Words a mask needs to cover the given rows, or 0 if none is a bitset
//! (then no mask is needed).
static size_t mask_words(const vector<QubitVertex> &vertices,
                         const vector<VertexIndex> &rows) {
    bool any_dense = false;
    size_t words = 0;
    for (VertexIndex u : rows) {
        const NeighborSet &nb = vertices[u].neighbors;
        if (nb.is_dense()) {
            any_dense = true;
            words = std::max(words, nb.num_words());
        }
    }
    if (!any_dense) return 0;
    return std::max(words, bits::words_for(vertices.size()));
}

static vector<uint64_t> make_mask(const vector<VertexIndex> &vs, size_t words) {
    vector<uint64_t> m(words, 0);
    for (VertexIndex v : vs) {
        m[v / bits::word_bits] |= uint64_t(1) << (v % bits::word_bits);
    }
    return m;
}

//! Toggle u's row with the vertices in 'partners' (as a sorted list and, if the
//! row is a bitset, as a mask), leaving out u itself.
static void toggle_row(NeighborSet &row, VertexIndex u,
                       const vector<VertexIndex> &partners,
                       const vector<uint64_t> &mask,
                       vector<uint32_t> &scratch) {
    if (row.is_dense()) {
        row.make_dense(mask.size());
        row.xor_bits(mask);
        row.erase(u); // the mask may contain u: no self-loops
    } else {
        row.xor_sorted(partners, u, scratch);
    }
}

//! Toggle every edge between two distinct vertices of vs (complement the
//! subgraph induced by vs). vs must be in ascending order, without repeats.
void GraphRegister::toggle_clique(const vector<VertexIndex> &vs) {
    if (vs.size() < 2) return;
    size_t words = mask_words(vertices, vs);
    vector<uint64_t> mask;
    if (words) mask = make_mask(vs, words);
    vector<uint32_t> scratch;
    for (VertexIndex u : vs) {
        toggle_row(vertices[u].neighbors, u, vs, mask, scratch);
    }
    for (VertexIndex u : vs) vertices[u].neighbors.rebalance(vertices.size());
}

//! Toggles the edges between the vertex sets vs1 and vs2.
/*! That is, every edge {u, w} with u in vs1, w in vs2 and u != w, once, even
if both ends are in both sets. */
void GraphRegister::toggle_edges(vector<VertexIndex> vs1,
                                 vector<VertexIndex> vs2) {
    std::sort(vs1.begin(), vs1.end());
    vs1.erase(std::unique(vs1.begin(), vs1.end()), vs1.end());
    std::sort(vs2.begin(), vs2.end());
    vs2.erase(std::unique(vs2.begin(), vs2.end()), vs2.end());
    vector<VertexIndex> both;
    std::set_union(vs1.begin(), vs1.end(), vs2.begin(), vs2.end(),
                   std::back_inserter(both));
    // u's partners are vs2 if u is in vs1, vs1 if u is in vs2, so the union
    // if u is in both. That relation is symmetric, so each edge is toggled
    // at both ends.
    size_t words = mask_words(vertices, both);
    vector<uint64_t> m1, m2, m12;
    if (words) {
        m1 = make_mask(vs1, words);
        m2 = make_mask(vs2, words);
        m12 = make_mask(both, words);
    }
    vector<uint32_t> scratch;
    for (VertexIndex u : both) {
        bool in1 = std::binary_search(vs1.begin(), vs1.end(), u);
        bool in2 = std::binary_search(vs2.begin(), vs2.end(), u);
        NeighborSet &row = vertices[u].neighbors;
        if (in1 && in2) {
            toggle_row(row, u, both, m12, scratch);
        } else if (in1) {
            toggle_row(row, u, vs2, m2, scratch);
        } else {
            toggle_row(row, u, vs1, m1, scratch);
        }
    }
    for (VertexIndex u : both) vertices[u].neighbors.rebalance(vertices.size());
}

//! Measure the bare graph state in the Z basis.
int GraphRegister::graph_Z_measure(VertexIndex v, int force) {
    int res;
    if (force == -1) {
        res = random_bit();
    } else {
        res = force;
    }
    const vector<VertexIndex> nbg = to_vector(vertices[v].neighbors);
    for (auto i = nbg.begin(); i != nbg.end(); i++) {
        del_edge(v, *i);
        if (res) {
            vertices[*i].byprod = vertices[*i].byprod * lco_Z;
        }
    }
    if (!res) {
        vertices[v].byprod = vertices[v].byprod * lco_H;
    } else {
        vertices[v].byprod = vertices[v].byprod * lco_X * lco_H;
    }
    return res;
}

//! Measure the bare graph state in the Y basis.
int GraphRegister::graph_Y_measure(VertexIndex v, int force) {
    int res;
    if (force == -1) {
        res = random_bit();
    } else {
        res = force;
    }
    vector<VertexIndex> vnbg = to_vector(vertices[v].neighbors);
    for (auto i = vnbg.begin(); i != vnbg.end(); i++) {
        if (res) {
            vertices[*i].byprod = vertices[*i].byprod * lco_spiZ;
        } else {
            vertices[*i].byprod = vertices[*i].byprod * lco_smiZ;
        }
    }
    vnbg.insert(std::lower_bound(vnbg.begin(), vnbg.end(), v), v); // Now, vnbg is the set of v and its neighbours.
    toggle_clique(vnbg);
    if (!res) {
        // Messergebnis: +|0y>
        vertices[v].byprod = vertices[v].byprod * lco_S;
    } else {
        // Messergebnis: -|0y>
        vertices[v].byprod = vertices[v].byprod * lco_S.herm_adjoint();
    }
    return res;
}

//! Measure the bare graph state in the X basis.
int GraphRegister::graph_X_measure(VertexIndex v, bool *determined, int force) {
    if (vertices[v].neighbors.size() == 0) {
        // not entangled qubit => result always 0
        if (determined != NULL)
            *determined = true;
        return 0;
    }
    if (determined != NULL)
        *determined = false;
    // entangled qubit => let's get on with the complicated procedure
    // throw a die:
    int res;
    if (force == -1) {
        res = random_bit();
    } else {
        res = force;
    }
    // the chosen vertex (lowest index, so the result is platform-independent)
    VertexIndex vb = lowest_neighbor(vertices[v].neighbors, v);
    // D cerr << "vb = " << vb << endl;
    //  preparation step: store the neighborhood of v and vb
    const vector<VertexIndex> vn = to_vector(vertices[v].neighbors);
    const vector<VertexIndex> vbn = to_vector(vertices[vb].neighbors);
    // First, put the byproduct ops:
    if (!res) {
        // measured a |+>:
        // lco_spiY on vb
        vertices[vb].byprod = vertices[vb].byprod * lco_spiY;
        // Z on all in nbg(v) \ nbg(vb) \ {vb}
        for (VertexIndex i : vn) {
            if (i != vb && !vertices[vb].neighbors.contains(i)) {
                vertices[i].byprod = vertices[i].byprod * lco_Z;
            }
        }
    } else {
        // measured a |->:
        // lco_smiY on vb, and lco_Z on v:
        vertices[vb].byprod = vertices[vb].byprod * lco_smiY;
        vertices[v].byprod = vertices[v].byprod * lco_Z;
        // Z on all in nbg(vb) \ nbg(v) \ {v}
        for (VertexIndex i : vbn) {
            if (i != v && !vertices[v].neighbors.contains(i)) {
                vertices[i].byprod = vertices[i].byprod * lco_Z;
            }
        }
    }
    // Toggling the edges in three steps
    // STEP 1: complement with Edges (nbg(v), nbg(vb)):
    toggle_edges(vn, vbn);
    // STEP 2: complement with the complete subgraph induced by the
    // intersection of nbg(v) and nbg(vb):
    vector<VertexIndex> isc;
    std::set_intersection(vn.begin(), vn.end(), vbn.begin(), vbn.end(),
                          std::back_inserter(isc));
    toggle_clique(isc);
    // STEP 3: Toggle all edges from vb to nbg(v) \ {vb}
    toggle_edges(vector<VertexIndex>(1, vb), vn);
    return res;
}

//! Measure qubit v in basis 'basis'.
/* For basis, pass a LocCliffOp object which has to be equal to one of lco_X,
lco_Y or lco_Z. If you want to now, whether the result was choosen at random or
determined by the state, pass a bool pointer in which this information will be
written. If you want to force the result to be a certain value, pass 0 or 1 to
'force'. This only works, if the result is not determined. If it is, 'force' is
ignored.*/
int GraphRegister::measure(VertexIndex v, LocCliffOp basis, bool *determined,
                           int force) {
    assert(basis.op >= lco_X.op && basis.op <= lco_Z.op);
    if (determined != NULL) {
        *determined = false;
    }
    assert(force >= -1 && force <= 1);
    LocCliffOp basis_orig = basis;
    RightPhase rp = basis.conjugate(vertices[v].byprod.herm_adjoint());
    assert(rp == rp_p1 || rp == rp_m1);
    if (force != -1 && rp == rp_m1) {
        force = force ^ 0x01;
    }
    int res;
    switch (basis.op) {
    case 1 /* lco_X */:
        res = graph_X_measure(v, determined, force);
        break;
    case 2 /* lco_Y */:
        res = graph_Y_measure(v, force);
        break;
    case 3 /* lco_Z */:
        res = graph_Z_measure(v, force);
        break;
    default:
        exit(1);
    }
    if (rp == rp_m1) {
        res = !res;
    } else {
        assert(rp == rp_p1);
    }
    // check: the measured vertex should be singled out:
    assert(vertices[v].neighbors.size() == 0);
    // Check that the vertex is now in the correct eigenstate:
    LocCliffOp assert_op = lco_X;
    assert(assert_op.conjugate(vertices[v].byprod) == (res ? rp_m1 : rp_p1));
    assert(assert_op == basis_orig);
    return res;
}

//! Do a neighborhood inversion (i.e. local complementation) about vertex v.
/* This changes the state's graph representation but not the state itself, as
the necessary correction to the VOps are applied. */
void GraphRegister::lc_rewrite(VertexIndex v) { lc_rewrite_repeated(v, 1); }

//! The same as calling lc_rewrite(v) the given number of times.
/*! Complementing the neighborhood twice restores it, so the edges change only
if times is odd. The VOps are multiplied each time, and four times is the
identity. An even number therefore costs O(d) instead of O(d^2). */
void GraphRegister::lc_rewrite_repeated(VertexIndex v, unsigned times) {
    times %= 4;
    if (times == 0) return;
    // Invert the neighborhood:
    const vector<VertexIndex> vn = to_vector(vertices[v].neighbors);
    if (times % 2) toggle_clique(vn);
    // and adjust the local Cliffords, of the neighbors and of v:
    LocCliffOp on_neighbors = lco_Id;
    LocCliffOp on_v = lco_Id;
    for (unsigned k = 0; k < times; k++) {
        on_neighbors = on_neighbors * lco_spiZ.herm_adjoint();
        on_v = on_v * lco_smiX.herm_adjoint();
    }
    for (VertexIndex i : vn) {
        vertices[i].byprod = vertices[i].byprod * on_neighbors;
    }
    vertices[v].byprod = vertices[v].byprod * on_v;
}

//! Do local complementation about vertex v, only changing the edges (not local Cliffords).
void GraphRegister::local_complement(VertexIndex v) {
    toggle_clique(to_vector(vertices[v].neighbors));
}

//! Do neighborhood inversions to reduce the VOp of vertex v to the identity.
/* 'avoid' is avoided as swapping partner, i.e. the swapping partner will not
be 'avoid' unless this is the only neighbor of v. If no neighbor is available,
the program exits with error message.*/
bool GraphRegister::remove_byprod_op(VertexIndex v, VertexIndex avoid) {
    // A lookup table on how any LC operator can be composed from them
    // generators lco_spiZ (denoted 'V') and lco_smiX (denoted 'U'):
    // (The lookup table was generated from sqrt-gen.nb and copied here
    // manually.)
    const char *comp_tbl[24] = {
        "UUUU", "UU",    "VVUU",  "VV",    "VUU",  "V",    "VVV", "UUV",
        "UVU",  "UVUUU", "UVVVU", "UUUVU", "UVV",  "VVU",  "UUU", "U",
        "VVVU", "UUVU",  "VU",    "VUUU",  "UUUV", "UVVV", "UV",  "UVUU"};
    // Of course, we need a neighborhood
    if (vertices[v].neighbors.size() == 0) {
        cerr << "remove_byprod_op: called with isolated vertex. Aborting.\n";
    }
    // This will be the swapping partner: the lowest-numbered neighbor other
    // than 'avoid', or 'avoid' itself if it is the only neighbor.
    VertexIndex vb = lowest_neighbor(vertices[v].neighbors, avoid);
    const char *comp = comp_tbl[vertices[v].byprod.op];
    for (int pos = strlen(comp) - 1; pos >= 0;) {
        // Take a run of the same generator together: UUUU, for a VOp that is
        // already the identity, then costs nothing.
        const char generator = comp[pos];
        unsigned times = 0;
        for (; pos >= 0 && comp[pos] == generator; pos--) times++;
        assert(generator == 'U' || generator == 'V');
        // A U will vanish if we do an inversion on v. For a V we need to
        // invert on a neighbor of v.
        lc_rewrite_repeated(generator == 'U' ? v : vb, times);
    }
    // Now, we should have lco_Id left
    assert(vertices[v].byprod == lco_Id);
    return true;
}

// ---------------------------------------------------------------------------
// Reduced and canonical forms
//
// Definitions from T. Hsieh, Y. Lim, H. Wang, "Improved Graph Formalism for
// Quantum Circuit Simulation", arXiv:2109.10210, Section III. A register
// (C_1 x ... x C_n)|G> is in reduced form when every VOP is C_i = c_i z_i
// (z_i applied first) with c_i in {I, S, H} and z_i in {I, Z}, and no edge
// joins two qubits whose c is H. It is in canonical form when, in addition,
// every neighbor of a qubit whose c is H has a higher index. The canonical
// form of a state is unique (Theorem III.4).
//
// The rewrites only use lc_rewrite, which keeps the state, so the
// state is the same before and after. Which vertex is rewritten is always
// decided by index, so the result does not depend on storage order.
// ---------------------------------------------------------------------------

namespace {

// The 24 local Cliffords split into 6 cosets C * {I, X, Y, Z} of the Pauli
// group. Each coset is named by a product of H and S that lies in it.
enum Coset { CO_I = 0, CO_S, CO_H, CO_SH, CO_HS, CO_HSH };

struct CosetEntry {
    unsigned char coset;
    unsigned char pauli; // 0..3 for I, X, Y, Z: op = rep(coset) * pauli
};

const LocCliffOp &coset_rep(int c) {
    static const LocCliffOp reps[6] = {
        lco_Id,        lco_S,         lco_H,
        lco_S * lco_H, lco_H * lco_S, lco_H * lco_S * lco_H};
    return reps[c];
}

const CosetEntry &coset_of(LocCliffOp op) {
    static const auto table = [] {
        std::vector<CosetEntry> t(num_LocCliffOps);
        std::vector<bool> seen(num_LocCliffOps, false);
        for (unsigned char c = 0; c < 6; c++) {
            for (unsigned char p = 0; p < 4; p++) {
                LocCliffOp prod = coset_rep(c) * LocCliffOp(p);
                assert(!seen[prod.op]);
                seen[prod.op] = true;
                t[prod.op] = CosetEntry{c, p};
            }
        }
        return t;
    }();
    return table[op.op];
}

int coset(const QubitVertex &v) { return coset_of(v.byprod).coset; }

bool is_identity_or_s(int c) { return c == CO_I || c == CO_S; }

} // namespace

//! Pivot on the edge (x, y): three local complementations, x, y, x.
/*! The state is unchanged. Up to Pauli operators, the VOPs of x and y are
multiplied (on the right) by H, and no other VOP changes. This is Theorem III.11
of arXiv:2109.10210 (Elliott et al.). */
void GraphRegister::pivot(VertexIndex x, VertexIndex y) {
    assert(vertices[x].neighbors.count(y));
    lc_rewrite(x);
    lc_rewrite(y);
    lc_rewrite(x);
}

//! Rewrite the graph until every VOP is in the coset of I, S or H and no edge
//! joins two vertices in the coset of H.
/* Up to Paulis, lc_rewrite(v) multiplies v's VOP by HSH and each
neighbor's by S. A pivot on (x, y) multiplies x's and y's by H. */
void GraphRegister::reduce_cosets() {
    const VertexIndex n = vertices.size();

    // 1. HS -> S and HSH -> I by inverting about the vertex itself. The
    // neighbors gain an S, which keeps {I, S} in {I, S} and anything else out
    // of it, so each step puts one more vertex in {I, S}: at most n steps.
    for (bool changed = true; changed;) {
        changed = false;
        for (VertexIndex v = 0; v < n; v++) {
            int c = coset(vertices[v]);
            if (c == CO_HS || c == CO_HSH) {
                lc_rewrite(v);
                changed = true;
            }
        }
    }

    // 2. Now every coset is I, S, H or SH. Remove the SH's. If v has a neighbor
    // y in H or SH, a pivot on (v, y) sends v to S and y to I or S. Otherwise
    // inverting about v sends it to H, and its neighbors stay in {I, S}.
    // Either way the number of SH's drops.
    for (bool changed = true; changed;) {
        changed = false;
        for (VertexIndex v = 0; v < n; v++) {
            if (coset(vertices[v]) != CO_SH) continue;
            changed = true;
            bool found = false;
            VertexIndex y = 0;
            for (VertexIndex u : vertices[v].neighbors) {
                int cu = coset(vertices[u]);
                if ((cu == CO_H || cu == CO_SH) && (!found || u < y)) {
                    y = u;
                    found = true;
                }
            }
            if (found) {
                pivot(v, y);
            } else {
                lc_rewrite(v);
            }
        }
    }

    // 3. Every coset is I, S or H. A pivot on an edge between two H's sends
    // both to I, and leaves the others.
    for (bool changed = true; changed;) {
        changed = false;
        for (VertexIndex x = 0; x < n; x++) {
            if (coset(vertices[x]) != CO_H) continue;
            bool found = false;
            VertexIndex y = 0;
            for (VertexIndex u : vertices[x].neighbors) {
                if (coset(vertices[u]) == CO_H && (!found || u < y)) {
                    y = u;
                    found = true;
                }
            }
            if (found) {
                pivot(x, y);
                changed = true;
            }
        }
    }
}

//! Write each VOP as c * P, with c in {I, S, H} and P a Pauli, and move the
//! X parts of the P's onto the neighbors as Z's.
/* On a graph state X_v |G> = Z_N(v) |G>, and Paulis commute up to a global
phase, so each VOP becomes c_v z_v with z_v = Z^(b_v + sum of a_u over the
neighbors u), where P_v = X^a_v Z^b_v up to phase. */
void GraphRegister::absorb_paulis() {
    const VertexIndex n = vertices.size();
    vector<unsigned char> xs(n), zs(n);
    for (VertexIndex v = 0; v < n; v++) {
        const CosetEntry &e = coset_of(vertices[v].byprod);
        assert(e.coset == CO_I || e.coset == CO_S || e.coset == CO_H);
        xs[v] = (e.pauli == 1 || e.pauli == 2);
        zs[v] = (e.pauli == 2 || e.pauli == 3);
    }
    for (VertexIndex v = 0; v < n; v++) {
        if (!xs[v]) continue;
        for (VertexIndex u : vertices[v].neighbors) zs[u] ^= 1;
    }
    for (VertexIndex v = 0; v < n; v++) {
        const LocCliffOp &c = coset_rep(coset(vertices[v]));
        vertices[v].byprod = zs[v] ? c * lco_Z : c;
    }
}

//! A copy of the register in reduced form. The state does not change.
/*! Reduced form (Definition III.1 of arXiv:2109.10210): every VOP is c z,
with c in {I, S, H} and z in {I, Z} (z applied first), and no edge joins
two vertices whose c is H. A state has many reduced forms; canonical_form()
picks a unique one. */
GraphRegister GraphRegister::reduced_form() const {
    GraphRegister out(*this);
    out.reduce_cosets();
    out.absorb_paulis();
    return out;
}

//! A copy of the register in canonical form. The state does not change.
/*! Canonical form (Definition III.2 of arXiv:2109.10210): reduced form, and
every neighbor of a vertex whose c is H has a higher index. Two registers
hold the same state (up to global phase) if and only if their canonical forms
have the same edges and VOPs (Theorem III.4). */
GraphRegister GraphRegister::canonical_form() const {
    GraphRegister out(*this);
    out.reduce_cosets();
    const VertexIndex n = out.vertices.size();
    // Move each H down to its lowest neighbor y below it. If y is in the coset
    // of I, a pivot on (x, y) moves the H: x -> I, y -> H. If y is in S,
    // inverting about x first sends x to SH and y to I (x's other neighbors
    // stay in {I, S}), then the pivot gives x -> S, y -> H. The sum of the
    // indices of the H's drops each time, so this ends. The number of H's is
    // fixed by the state (Lemma III.3), so no edge between two H's can
    // appear: the form stays reduced.
    for (bool changed = true; changed;) {
        changed = false;
        for (VertexIndex x = n; x-- > 0;) {
            if (coset(out.vertices[x]) != CO_H) continue;
            bool found = false;
            VertexIndex y = 0;
            for (VertexIndex u : out.vertices[x].neighbors) {
                if (u < x && (!found || u < y)) {
                    y = u;
                    found = true;
                }
            }
            if (!found) continue;
            assert(coset(out.vertices[y]) == CO_I || coset(out.vertices[y]) == CO_S);
            if (coset(out.vertices[y]) == CO_S) out.lc_rewrite(x);
            out.pivot(x, y);
            changed = true;
        }
    }
    out.absorb_paulis();
    return out;
}

//! Whether the register is in reduced form (see reduced_form()).
bool GraphRegister::is_reduced() const {
    const LocCliffOp allowed[6] = {lco_Id, lco_Z,         lco_S,
                                   lco_S * lco_Z, lco_H, lco_H * lco_Z};
    for (VertexIndex v = 0; v < vertices.size(); v++) {
        const LocCliffOp op = vertices[v].byprod;
        if (std::find(allowed, allowed + 6, op) == allowed + 6) return false;
        if (coset(vertices[v]) != CO_H) continue;
        for (VertexIndex u : vertices[v].neighbors) {
            if (coset(vertices[u]) == CO_H) return false;
        }
    }
    return true;
}

//! Whether the register is in canonical form (see canonical_form()).
bool GraphRegister::is_canonical() const {
    if (!is_reduced()) return false;
    for (VertexIndex v = 0; v < vertices.size(); v++) {
        if (coset(vertices[v]) != CO_H) continue;
        for (VertexIndex u : vertices[v].neighbors) {
            if (u < v) return false;
        }
    }
    return true;
}

//! The stabilizer group in Stim's canonical form.
/*! The generators are put in reduced row echelon form, with the columns in
the order X_0, Z_0, X_1, Z_1, ..., as Stim's TableauSimulator.
canonical_stabilizers() does. That form is unique, so two registers hold the
same state if and only if they give the same list, and the list matches
Stim's for the same state. The format is that of stabilizer_list(). */
vector<string> GraphRegister::canonical_stabilizers() const {
    const VertexIndex n = vertices.size();
    vector<VertexIndex> all(n);
    for (VertexIndex i = 0; i < n; i++) all[i] = i;
    Stabilizer s(*this, all);

    auto has = [&](VertexIndex row, VertexIndex q, int b) {
        unsigned short p = s.paulis[row][q].op;
        return b == 0 ? (p == 1 || p == 2) : (p == 2 || p == 3);
    };
    VertexIndex min_pivot = 0;
    for (VertexIndex q = 0; q < n; q++) {
        for (int b = 0; b < 2; b++) {
            VertexIndex pivot_row = min_pivot;
            while (pivot_row < n && !has(pivot_row, q, b)) pivot_row++;
            if (pivot_row == n) continue;
            for (VertexIndex r = 0; r < n; r++) {
                if (r != pivot_row && has(r, q, b)) s.add_row(r, pivot_row);
            }
            if (pivot_row != min_pivot) {
                std::swap(s.paulis[pivot_row], s.paulis[min_pivot]);
                std::swap(s.rowsigns[pivot_row], s.rowsigns[min_pivot]);
            }
            min_pivot++;
        }
    }

    vector<string> out(n);
    for (VertexIndex i = 0; i < n; i++) {
        out[i] = s.rowsigns[i].get_name();
        for (VertexIndex j = 0; j < n; j++) {
            out[i] += s.paulis[i][j].get_name().substr(0, 1);
        }
    }
    return out;
}

// ---=== stabilizer graphs ===---

/*! How a VOp C is drawn in a stabilizer graph: C = H^hollow S^loop Z^negative
X^flip up to a global phase. On a graph state, X on a vertex is Z on all its
neighbors, so flip changes the neighbors' signs. */
struct Decoration {
    bool drawable, hollow, loop, negative, flip;
};

//! Indexed by LocCliffOp::op. The VOps with permutation D or F have no such form.
static const Decoration decorations[num_LocCliffOps] = {
    {1, 0, 0, 0, 0}, {1, 0, 0, 0, 1}, {1, 0, 0, 1, 1}, {1, 0, 0, 1, 0}, // IA XA YA ZA
    {1, 0, 1, 1, 1}, {1, 0, 1, 1, 0}, {1, 0, 1, 0, 0}, {1, 0, 1, 0, 1}, // IB XB YB ZB
    {1, 1, 0, 1, 1}, {1, 1, 0, 1, 0}, {1, 1, 0, 0, 0}, {1, 1, 0, 0, 1}, // IC XC YC ZC
    {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, // ID XD YD ZD
    {1, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 0, 1}, {1, 1, 1, 0, 0}, // IE XE YE ZE
    {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, // IF XF YF ZF
};

static bool drawable(LocCliffOp op) { return decorations[op.op].drawable; }

//! The state as a stabilizer graph. The register does not change.
/*! If every VOp can be drawn, the edges are the register's own. Otherwise a
copy is rewritten by local complementations until they can, with the same
choices as graphsim-wasm's stabilizerGraph.ts, so both show the same graph. */
StabilizerGraph GraphRegister::stabilizer_graph() const {
    GraphRegister reg(*this);
    const VertexIndex n = reg.vertices.size();
    const size_t limit = 2 * size_t(n) + 16;
    auto undrawable = [&reg, n] {
        vector<VertexIndex> bad;
        for (VertexIndex v = 0; v < n; v++) {
            if (!drawable(reg.vertices[v].byprod)) bad.push_back(v);
        }
        return bad;
    };
    vector<VertexIndex> bad = undrawable();
    // Rewriting at a vertex makes its VOp drawable, but changes its neighbors'.
    for (size_t k = 0; k < limit && !bad.empty(); k++) {
        for (VertexIndex v : bad) {
            if (!drawable(reg.vertices[v].byprod)) reg.lc_rewrite(v);
        }
        bad = undrawable();
    }
    // If that goes around in circles, rewrite where the fewest are left.
    for (size_t k = 0; k < limit && !bad.empty(); k++) {
        // The change in the number of undrawable VOps from lc_rewrite(v).
        auto change = [&reg](VertexIndex v) {
            const LocCliffOp op = reg.vertices[v].byprod;
            long d = long(drawable(op)) - long(drawable(op * lco_smiX.herm_adjoint()));
            for (VertexIndex u : reg.vertices[v].neighbors) {
                const LocCliffOp nb = reg.vertices[u].byprod;
                d += long(drawable(nb)) - long(drawable(nb * lco_spiZ.herm_adjoint()));
            }
            return d;
        };
        VertexIndex best = bad[0];
        long best_change = change(best);
        for (VertexIndex u : reg.vertices[bad[0]].neighbors) {
            const long c = change(u);
            if (c < best_change) {
                best = u;
                best_change = c;
            }
        }
        reg.lc_rewrite(best);
        bad = undrawable();
    }
    // A reduced form only has VOps that can be drawn, so this always works.
    if (!bad.empty()) reg = reg.reduced_form();

    StabilizerGraph g;
    g.hollow.resize(n);
    g.loop.resize(n);
    g.negative.resize(n);
    g.neighbors.resize(n);
    for (VertexIndex v = 0; v < n; v++) {
        const Decoration &d = decorations[reg.vertices[v].byprod.op];
        g.hollow[v] = d.hollow;
        g.loop[v] = d.loop;
        if (d.negative) g.negative[v] = !g.negative[v];
        g.neighbors[v] = to_vector(reg.vertices[v].neighbors);
        if (d.flip) {
            for (VertexIndex u : g.neighbors[v]) g.negative[u] = !g.negative[u];
        }
    }
    return g;
}

//! Prints one line per vertex: its node, loop and sign, and its neighbors.
void StabilizerGraph::print(ostream &os) const {
    for (size_t v = 0; v < neighbors.size(); v++) {
        os << "Vertex " << v << ": " << (hollow[v] ? "hollow" : "solid");
        if (loop[v]) os << ", loop";
        if (negative[v]) os << ", minus";
        os << ", neighbors ";
        for (VertexIndex u : neighbors[v]) os << u << " ";
        os << endl;
    }
}
