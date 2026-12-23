// graphsim.h

/*!\mainpage
This is 'graphsim', a simulator for stabilizer quantum cuircuits using the
graph state formalism.

graphsim version 0.10, dated 2005-Jan-27

(c) Simon Anders (sanders@fs.tum.de), University of Innsbruck

See the article

  S. Anders, H. J. Briegel:
  Fast simulation of Stabilizer Circuits using a Graph States Formalism
  quant-ph/0504117

for a description of this software.

----

// This file is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2, or (at your option)
// any later version.

// This file is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with this file; see the file COPYING.  If not, browse to
// http://www.fsf.org/licenses/gpl.html

*/

/*!\file
This header file defines the main interface of graphsim.

(c) Simon Anders, University of Innsbruck, 2005
released under GPL.
*/

#ifndef GRAPHSIM_H
#define GRAPHSIM_H

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <atomic>
#include <optional>
#include <random>
#include <unordered_set>
#include <vector>

#include "core/loccliff.h"
#include "core/neighborset.h"
#include "core/stabilizer.h"

#include <cstdlib>
#include <cstring>

using namespace std;

/*! A GraphRegister object maintains a list of its vertices (qubits), each
described by an object of the class QubitVertex described here.*/
struct QubitVertex {
    /*!byprod is the vertex operator (VOp) associated with the qubit (the name
    stems from the term 'byproduct operator' used for the similar concept in
    the one-way quantum computer.*/
    LocCliffOp byprod;
    /*! neigbors is the adjacency list for this vertex: a sorted list, or a
    bitset once the vertex has many neighbors (see neighborset.h). */
    NeighborSet neighbors;
    /*! Upon construction, a qubit vertex is initialised with the Hadamard
    operation as VOp, and with wmpty neighbor list. This makes it represent
    a |0>. */
    QubitVertex(void) : byprod(lco_H){};
};

/*! This structure is only for internal use for the cphase functions. */
struct ConnectionInfo {
    bool wasEdge;
    bool non1;
    bool non2;
};

/*! A state drawn as a stabilizer graph (Elliott, Eastin and Caves,
quant-ph/0703278): |+> on every qubit, CZ on every edge, then on each qubit Z
(negative), S (loop) and H (hollow), in that order. */
struct StabilizerGraph {
    vector<bool> hollow;
    vector<bool> loop;
    vector<bool> negative;
    //! The neighbors of each vertex, in ascending order.
    vector<vector<VertexIndex>> neighbors;
    void print(ostream &os = cout) const;
};

//! A quantum register.
/*! GraphRegister is the central class of graphsim. It represents a register of
qubits that can be entangled with each other. It offers functions to initialize
the register, let gates operate on the qubits, do measurements and print out the
state. */
class GraphRegister {
  public:
    /*! This vector stores all the qubits, represented as QubitVertex objects.
    The index of the vector is usually taken as of type VertexIndex. */
    vector<QubitVertex> vertices;
    /*! Random measurement outcomes. Each register has its own generator, so
    a seeded register gives the same outcomes on every run and platform. */
    std::mt19937_64 rng;
    /*! If true, cphase first tries the O(d) update rules of Hu and Khesin,
    arXiv:2109.10210 (see cphase_fast). Off by default: the rules give an
    equivalent state but a different graph and VOps than the original
    algorithm. */
    bool fast_cphase;
    /*! The value of fast_cphase for new registers (not copies), including
    the ones a Circuit simulates on. Default false. */
    static void set_default_fast_cphase(bool on);
    static bool default_fast_cphase();
    GraphRegister(VertexIndex numQubits = 0);
    void seed(uint64_t s);
    int random_bit();
    GraphRegister(const GraphRegister &gr);
    ~GraphRegister(){};
    GraphRegister merge(const GraphRegister &other) const;
    VertexIndex num_qubits() const;
    void local_op(VertexIndex v, LocCliffOp o);
    void identity(VertexIndex v);
    void hadamard(VertexIndex v);
    void phaserot(VertexIndex v);
    void phaserot_dag(VertexIndex v);
    void bitflip(VertexIndex v);
    void phaseflip(VertexIndex v);
    void pauli_y(VertexIndex v);
    void sqrt_x(VertexIndex v);
    void sqrt_x_dag(VertexIndex v);
    void sqrt_y(VertexIndex v);
    void sqrt_y_dag(VertexIndex v);
    void cphase(VertexIndex v1, VertexIndex v2);
    bool cphase_fast(VertexIndex v1, VertexIndex v2);
    void cnot(VertexIndex vc, VertexIndex vt);
    int measure(VertexIndex v, LocCliffOp basis = lco_Z,
                bool *determined = NULL, int force = -1);
    void lc_rewrite(VertexIndex v);
    void local_complement(VertexIndex v);
    void print_adj_list(ostream &os = cout) const;
    void print_adj_list_line(ostream &os, VertexIndex i) const;
    void add_edge(VertexIndex v1, VertexIndex v2);
    void del_edge(VertexIndex v1, VertexIndex v2);
    void toggle_edge(VertexIndex v1, VertexIndex v2);
    vector<unordered_set<unsigned long>> adjacency_list() const;
    vector<string> vop_list() const;
    StabilizerGraph stabilizer_graph() const;
    vector<string> stabilizer_list() const;
    vector<string> canonical_stabilizers() const;
    GraphRegister reduced_form() const;
    GraphRegister canonical_form() const;
    bool is_reduced() const;
    bool is_canonical() const;
    /*! Local Cliffords that map this register's state to other's (up to global
    phase): applying local_op(v, ops[v]) to every v gives a register with the
    same canonical form as other. Empty when the states are not related by
    local Cliffords, or have different numbers of qubits. Vertex labels are
    kept (no relabelling). Bouchet's test as in Van den Nest, Dehaene and
    De Moor, PRA 70, 034302 (2004): O(n^4). */
    std::optional<vector<LocCliffOp>> lc_operation(const GraphRegister &other) const;
    //! Whether lc_operation(other) finds local Cliffords.
    bool lc_equivalent(const GraphRegister &other) const;
    /*! Vertices v1, v2, ... such that local complementation about each in
    turn (local_complement, or lc_rewrite to keep the state)
    turns this register's graph into other's. Only the graphs are compared:
    VOPs are ignored. Empty when the graphs are not LC equivalent. At most 2n
    steps (short, not always the shortest), found from Bouchet's solutions in
    O(n^4). */
    std::optional<vector<VertexIndex>> lc_sequence(const GraphRegister &other) const;

  private:
    int graph_Z_measure(VertexIndex v, int force = -1);
    int graph_Y_measure(VertexIndex v, int force = -1);
    int graph_X_measure(VertexIndex v, bool *determined = NULL, int force = -1);
    void toggle_edges(vector<VertexIndex> vs1, vector<VertexIndex> vs2);
    void toggle_clique(const vector<VertexIndex> &vs);
    void lc_rewrite_repeated(VertexIndex v, unsigned times);
    bool remove_byprod_op(VertexIndex v, VertexIndex use_not);
    void cphase_with_table(VertexIndex v1, VertexIndex v2);
    ConnectionInfo getConnectionInfo(VertexIndex v1, VertexIndex v2);
    void pivot(VertexIndex x, VertexIndex y);
    void reduce_cosets();
    void absorb_paulis();
};

/*! As we often iterate over sublists of GraphRegister::vertices, this
iterator typedef is a handy abbreviation. */
typedef vector<QubitVertex>::iterator VertexIter;
/*! Another iterator, this one for the adjacency lists QubitVertex::neigbors. */
typedef NeighborSet::const_iterator VtxIdxIter;

/*! A constant version of VertexIter */
typedef vector<QubitVertex>::const_iterator VertexIterConst;
/*! A constant version of VtxIdxIter */
typedef NeighborSet::const_iterator VtxIdxIterConst;

/*! Apply the local (i.e. single-qubit) operation o on vertex v. */
inline void GraphRegister::local_op(VertexIndex v, LocCliffOp o) {
    if (v >= vertices.size()) {
        VertexIndex required = v + 1;
        GraphRegister temp(required - vertices.size());
        *this = this->merge(temp);
    }
    vertices[v].byprod = o * vertices[v].byprod;
}

/*! Apply a Hadamard gate on vertex v */
inline void GraphRegister::hadamard(VertexIndex v) { local_op(v, lco_H); }

/*! Apply a phaserot gate on vertex v. Phaserot means the gate
S = |0><0| + i |1><1|. */
inline void GraphRegister::phaserot(VertexIndex v) { local_op(v, lco_S); }

/*! Apply a bitflip gate (i.e. a Pauli X) on vertex v */
inline void GraphRegister::bitflip(VertexIndex v) { local_op(v, lco_X); }

/*! Apply a phaseflip gate (i.e. a Pauli Z) on vertex v */
inline void GraphRegister::phaseflip(VertexIndex v) { local_op(v, lco_Z); }

/*! Apply a Pauli Y on vertex v */
inline void GraphRegister::pauli_y(VertexIndex v) { local_op(v, lco_Y); }

/*! Apply the inverse of phaserot on vertex v */
inline void GraphRegister::phaserot_dag(VertexIndex v) { local_op(v, lco_Sh); }

/*! Apply a square root of X on vertex v: exp(-i pi/4 X) up to phase, which is
HSH and Stim's SQRT_X. */
inline void GraphRegister::sqrt_x(VertexIndex v) { local_op(v, lco_smiX); }

/*! Apply the inverse of sqrt_x on vertex v */
inline void GraphRegister::sqrt_x_dag(VertexIndex v) { local_op(v, lco_spiX); }

/*! Apply a square root of Y on vertex v: exp(-i pi/4 Y) up to phase, which is
Stim's SQRT_Y. */
inline void GraphRegister::sqrt_y(VertexIndex v) { local_op(v, lco_smiY); }

/*! Apply the inverse of sqrt_y on vertex v */
inline void GraphRegister::sqrt_y_dag(VertexIndex v) { local_op(v, lco_spiY); }

/*! Apply an identity gate on vertex v */
inline void GraphRegister::identity(VertexIndex v) { local_op(v, lco_Id); }

#endif // GRAPHSIM_H
