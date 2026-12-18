// graphsim.cpp

#include "graphsim.h"

#include <ctime>
#include <atomic>
#include <random>
#include <utility>
#include <algorithm>

//! Lowest-numbered neighbor of a vertex, skipping 'avoid' if any other
//! neighbor exists. Picking by index (instead of hash-set iteration order)
//! makes the resulting graph the same on every platform and standard library.
static VertexIndex lowest_neighbor(const unordered_set<VertexIndex> &nbs,
                                   VertexIndex avoid) {
    VertexIndex best = 0;
    bool found = false;
    for (VertexIndex n : nbs) {
        if (n != avoid && (!found || n < best)) {
            best = n;
            found = true;
        }
    }
    return found ? best : avoid;
}

//! Instantiate a quantum register with 'numQubits' qubits, initally all in
//! state |0>.
/*! Random measurement outcomes come from the register's own generator, seeded
from std::random_device. Call seed() for reproducible outcomes. If randomize
> -1 the generator is instead seeded with the current time plus the value of
randomize, as in the original release (useful to get different seeds in
parallel runs). */
// Library-wide default for GraphRegister::fast_cphase.
static std::atomic<bool> fast_cphase_default(false);

void GraphRegister::set_default_fast_cphase(bool on) { fast_cphase_default = on; }

bool GraphRegister::default_fast_cphase() { return fast_cphase_default; }

GraphRegister::GraphRegister(VertexIndex numQubits, int randomize)
    : vertices(numQubits), fast_cphase(fast_cphase_default) {
    if (randomize > -1) {
        rng.seed((uint64_t)time(NULL) + (uint64_t)randomize);
    } else {
        random_device rd;
        rng.seed(((uint64_t)rd() << 32) ^ (uint64_t)rd());
    }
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
    // D cerr << "adding edge " << v1 << " - " << v2 << endl;
}

//! Delete an edge to the graph underlying the state.
void GraphRegister::del_edge(VertexIndex v1, VertexIndex v2) {
    DBGOUT("deling edge " << v1 << " - " << v2 << endl);
    if (v1 >= vertices.size() || v2 >= vertices.size()) {
        VertexIndex max_v = std::max(v1, v2);
        VertexIndex required = max_v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    vertices[v1].neighbors.erase(v2);
    vertices[v2].neighbors.erase(v1);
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
    } else {
        assert(n1 == 0);
        add_edge(v1, v2);
    }
}

//! Create the Stabilizer of the state.
/*! This is useful to print out the stabilizer (or to compare with CHP).
You can also use print_stabilizer.*/
Stabilizer &GraphRegister::get_full_stabilizer(void) const {

    vector<VertexIndex> all_qubits;
    all_qubits.reserve(vertices.size());

    for (VertexIterConst i = vertices.begin(); i != vertices.end(); ++i) {
        all_qubits.push_back(i - vertices.begin());
    }
    
    sort(all_qubits.begin(), all_qubits.end());
    
    Stabilizer *s = new Stabilizer(*this, all_qubits);
    return *s;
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

//! Print the current state in stabilizer representation.
void GraphRegister::print_stabilizer(ostream &os) const {
    get_full_stabilizer().print(os);
}

// Pybindings for exporting the data
vector<vector<unsigned long>> GraphRegister::adjacency_matrix() const {
    const size_t n = vertices.size();

    vector<vector<unsigned long>> arr(n, vector<unsigned long>(n, 0));
    for (VertexIndex i = 0; i < vertices.size(); i++) {
        for (VtxIdxIterConst it = vertices[i].neighbors.begin();
             it != vertices[i].neighbors.end(); ++it) {
            VertexIndex j = *it; // dereference iterator
            arr[i][j] = 1;
            arr[j][i] = 1;
        }
    }
    return arr;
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
#ifdef DEBUGOUTPUT
    DBGOUT("cphase_with_table called on:\n");
    print_adj_list_line(cout, v1);
    print_adj_list_line(cout, v2);
#endif
    ConnectionInfo ci = getConnectionInfo(v1, v2);
    unsigned op1 = vertices[v1].byprod.op;
    unsigned op2 = vertices[v2].byprod.op;
    // The table must only be used if a vertex has either no
    // non-operand neighbors, or a diagonal byprod op
    assert((!ci.non1) || vertices[v1].byprod.is_diagonal());
    assert((!ci.non2) || vertices[v2].byprod.is_diagonal());
    if (cphase_tbl[ci.wasEdge][op1][op2][0]) {
        add_edge(v1, v2);
        DBGOUT("adding edge" << endl);
    } else {
        del_edge(v1, v2);
        DBGOUT("deling edge" << endl);
    }
    vertices[v1].byprod.op = cphase_tbl[ci.wasEdge][op1][op2][1];
    vertices[v2].byprod.op = cphase_tbl[ci.wasEdge][op1][op2][2];
#ifdef DEBUGOUTPUT
    DBGOUT("cphase_with_table: after:\n");
    print_adj_list_line(cout, v1);
    print_adj_list_line(cout, v2);
#endif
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
    ci.wasEdge =
        vertices[v1].neighbors.find(v2) != vertices[v1].neighbors.end();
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
#ifdef DEBUGOUTPUT
    DBGOUT("before cphase between " << v1 << " and " << v2 << endl);
    print_adj_list_line(cout, v1);
    print_adj_list_line(cout, v2);
#endif
    if (fast_cphase && cphase_fast(v1, v2)) {
        return;
    }
    ConnectionInfo ci = getConnectionInfo(v1, v2);

    if (ci.non1) {
        DBGOUT("cphase: left vertex has NONs -> putting it to Id\n");
        remove_byprod_op(v1, v2);
    }
    ci = getConnectionInfo(v1, v2);
    if (ci.non2) {
        DBGOUT("cphase: right vertex has NONs -> putting it to Id\n");
        remove_byprod_op(v2, v1);
    }
    ci = getConnectionInfo(v1, v2);
    if (ci.non1 && !vertices[v1].byprod.is_diagonal()) {
        // this can happen if v1 was first skipped
        DBGOUT("cphase: left one needs treatment again -> putting it to Id\n");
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

Returns false, changing nothing, if neither P nor Q is +-Z: then every
update needs O(d^2) edge toggles (Theorem IV.2 there), and cphase uses the
original algorithm. Requires v1 != v2, both in range. */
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
    const unordered_set<VertexIndex> nb = vertices[b].neighbors;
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

//! This structure is needed only by toggle_edges
struct Edge : public pair<VertexIndex, VertexIndex> {
    Edge(const VertexIndex a, const VertexIndex b) {
        if (a < b) {
            first = a;
            second = b;
        } else {
            first = b;
            second = a;
        }
    }
};

//! This structure is needed only by toggle_edges
struct edge_hash {
    size_t operator()(const Edge &e) const { return e.first << 16 ^ e.second; };
};

//! Toggles the edges between the vertex sets vs1 and vs2.
/*! The function takes extra care not to invert an edge twice. If vs1 and
vs2 are disjunct, this cannot happen and we do not need the function.
If vs1 == v2s, we can do without, too. */
void GraphRegister::toggle_edges(const unordered_set<VertexIndex> vs1,
                                 const unordered_set<VertexIndex> vs2) {
    unordered_set<Edge, edge_hash> procd_edges;
    for (VtxIdxIterConst i = vs1.begin(); i != vs1.end(); i++) {
        for (VtxIdxIterConst j = vs2.begin(); j != vs2.end(); j++) {
            if ((*i != *j) &&
                (procd_edges.find(Edge(*i, *j)) == procd_edges.end())) {
                procd_edges.insert(Edge(*i, *j));
                toggle_edge(*i, *j);
            }
        }
    }
}

//! Measure the bare graph state in the Z basis.
int GraphRegister::graph_Z_measure(VertexIndex v, int force) {
    int res;
    if (force == -1) {
        res = random_bit();
    } else {
        res = force;
    }
    DBGOUT("gZm" << v << "," << res << " ");
#ifdef DEBUGOUTPUT
    print_adj_list_line(cout, v);
#endif
    unordered_set<VertexIndex> nbg = vertices[v].neighbors;
    for (VtxIdxIter i = nbg.begin(); i != nbg.end(); i++) {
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
    DBGOUT("gYm" << v << "," << res << " ");
    unordered_set<VertexIndex> vnbg = vertices[v].neighbors;
    for (VtxIdxIter i = vnbg.begin(); i != vnbg.end(); i++) {
        if (res) {
            vertices[*i].byprod = vertices[*i].byprod * lco_spiZ;
        } else {
            vertices[*i].byprod = vertices[*i].byprod * lco_smiZ;
        }
    }
    vnbg.insert(v); // Now, vnbg is the set of v and its neighbours.
    for (VtxIdxIter i = vnbg.begin(); i != vnbg.end(); i++) {
        for (VtxIdxIter j = i; j != vnbg.end(); j++) {
            if (i != j) {
                toggle_edge(*i, *j);
            }
        }
    }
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
        DBGOUT("gXm" << v << ",D ");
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
    DBGOUT("gXm" << v << "," << res << " ");
    DBGOUT("forced: " << force << endl);
    // the chosen vertex (lowest index, so the result is platform-independent)
    VertexIndex vb = lowest_neighbor(vertices[v].neighbors, v);
    // D cerr << "vb = " << vb << endl;
    //  preparation step: store the neighborhood of v and vb
    unordered_set<VertexIndex> vn = vertices[v].neighbors;
    unordered_set<VertexIndex> vbn = vertices[vb].neighbors;
    // First, put the byproduct ops:
    if (!res) {
        // measured a |+>:
        // lco_spiY on vb
        vertices[vb].byprod = vertices[vb].byprod * lco_spiY;
        // Z on all in nbg(v) \ nbg(vb) \ {vb}
        for (VtxIdxIter i = vertices[v].neighbors.begin();
             i != vertices[v].neighbors.end(); i++) {
            if (*i != vb && vertices[vb].neighbors.find(*i) ==
                                vertices[vb].neighbors.end()) {
                vertices[*i].byprod = vertices[*i].byprod * lco_Z;
            }
        }
    } else {
        // measured a |->:
        // lco_smiY on vb, and lco_Z on v:
        vertices[vb].byprod = vertices[vb].byprod * lco_smiY;
        vertices[v].byprod = vertices[v].byprod * lco_Z;
        // Z on all in nbg(vb) \ nbg(v) \ {v}
        for (VtxIdxIter i = vertices[vb].neighbors.begin();
             i != vertices[vb].neighbors.end(); i++) {
            if (*i != v &&
                vertices[v].neighbors.find(*i) == vertices[v].neighbors.end()) {
                vertices[*i].byprod = vertices[*i].byprod * lco_Z;
            }
        }
    }
    // Toggling the edges in three steps
    // STEP 1: complement with Edges (nbg(v), nbg(vb)):
    toggle_edges(vn, vbn);
    // STEP 2: complement with the complete subgraph induced by the
    // intersection of nbg(v) and nbg(vb):
    // First, make the intersection
    unordered_set<VertexIndex> isc;
    for (VtxIdxIter i = vn.begin(); i != vn.end(); i++) {
        if (vbn.find(*i) != vbn.end()) {
            isc.insert(*i);
        }
    }
    // Now, toggle the edges
    for (VtxIdxIter i = isc.begin(); i != isc.end(); i++) {
        for (VtxIdxIter j = i; j != isc.end(); j++) {
            if (*i != *j) {
                toggle_edge(*i, *j);
            }
        }
    }
    // STEP 3: Toggle all edges from vb to nbg(v) \ {vb}
    for (VtxIdxIter i = vn.begin(); i != vn.end(); i++) {
        if (*i != vb) {
            toggle_edge(vb, *i);
        }
    }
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
void GraphRegister::invert_neighborhood(VertexIndex v) {
// Invert the neighborhood:
#ifdef DEBUGOUTPUT
    DBGOUT("Inverting about ");
    print_adj_list_line(cout, v);
#endif
    unordered_set<VertexIndex> vn = vertices[v].neighbors;
    for (VtxIdxIter i = vn.begin(); i != vn.end(); i++) {
        for (VtxIdxIter j = i; j != vn.end(); j++) {
            if (*i != *j) {
                // cerr << "toggling " << *i << "," << *j << endl;
                toggle_edge(*i, *j);
            }
        }
        // and adjust the local Cliffords:
        vertices[*i].byprod = vertices[*i].byprod * lco_spiZ.herm_adjoint();
    }
    // finally, adjust the local Clifford of v:
    vertices[v].byprod = vertices[v].byprod * lco_smiX.herm_adjoint();
}

//! Do local complementation about vertex v, only changing the edges (not local Cliffords).
void GraphRegister::local_complementation(VertexIndex v) {
    unordered_set<VertexIndex> vn = vertices[v].neighbors;
    for (VtxIdxIter i = vn.begin(); i != vn.end(); i++) {
        for (VtxIdxIter j = i; j != vn.end(); j++) {
            if (*i != *j) {
                toggle_edge(*i, *j);
            }
        }
    }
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
#ifdef DEBUGOUTPUT
    DBGOUT("remove_byprod_op called: (v, avoid, vb):\n");
    print_adj_list_line(cout, v);
    print_adj_list_line(cout, avoid);
    print_adj_list_line(cout, vb);
#endif
    const char *comp = comp_tbl[vertices[v].byprod.op];
    DBGOUT("using " << comp << endl);
    for (int pos = strlen(comp) - 1; pos >= 0; pos--) {
        if (comp[pos] == 'U') {
            // A U will vanish if we do an inversion on v
            DBGOUT("U ->");
            invert_neighborhood(v);
        } else {
            assert(comp[pos] == 'V');
            DBGOUT("V ->");
            // For this we need to invert on a neighbor of v
            invert_neighborhood(vb);
        }
    }
#ifdef DEBUGOUTPUT
    DBGOUT("remove_byprod_op, after: (v, avoid, vb):\n");
    print_adj_list_line(cout, v);
    print_adj_list_line(cout, avoid);
    print_adj_list_line(cout, vb);
#endif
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
// The rewrites only use invert_neighborhood, which keeps the state, so the
// state is the same before and after. Which vertex is rewritten is always
// decided by index, so the result does not depend on hash-set order.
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
    invert_neighborhood(x);
    invert_neighborhood(y);
    invert_neighborhood(x);
}

//! Rewrite the graph until every VOP is in the coset of I, S or H and no edge
//! joins two vertices in the coset of H.
/* Up to Paulis, invert_neighborhood(v) multiplies v's VOP by HSH and each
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
                invert_neighborhood(v);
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
                invert_neighborhood(v);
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

//! Rewrite the register into reduced form without changing its state.
/*! Reduced form (Definition III.1 of arXiv:2109.10210): every VOP is c z,
with c in {I, S, H} and z in {I, Z} (z applied first), and no edge joins
two vertices whose c is H. A state has many reduced forms; canonicalize()
picks a unique one. */
void GraphRegister::reduce() {
    reduce_cosets();
    absorb_paulis();
}

//! Rewrite the register into canonical form without changing its state.
/*! Canonical form (Definition III.2 of arXiv:2109.10210): reduced form, and
every neighbor of a vertex whose c is H has a higher index. Two registers
hold the same state (up to global phase) if and only if their canonical forms
have the same edges and VOPs (Theorem III.4). */
void GraphRegister::canonicalize() {
    reduce_cosets();
    const VertexIndex n = vertices.size();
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
            if (coset(vertices[x]) != CO_H) continue;
            bool found = false;
            VertexIndex y = 0;
            for (VertexIndex u : vertices[x].neighbors) {
                if (u < x && (!found || u < y)) {
                    y = u;
                    found = true;
                }
            }
            if (!found) continue;
            assert(coset(vertices[y]) == CO_I || coset(vertices[y]) == CO_S);
            if (coset(vertices[y]) == CO_S) invert_neighborhood(x);
            pivot(x, y);
            changed = true;
        }
    }
    absorb_paulis();
}

//! Whether the register is in reduced form (see reduce()).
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

//! Whether the register is in canonical form (see canonicalize()).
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
