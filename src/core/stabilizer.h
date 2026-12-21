// stabilizer.h

/*!\file
defines the Stabilizer class */

#ifndef STABILIZER_H
#define STABILIZER_H

#include "core/loccliff.h"
#include <cassert>
#include <iostream>
#include <vector>

#include <unordered_set>
using std::unordered_set;

// forward declarations, definition in graphsim.h:

typedef unsigned long VertexIndex;
struct QubitVertex;
class GraphRegister;

//! A stabilizer describing a quantum state.
/* Built from a GraphRegister for stabilizer_list and canonical_stabilizers. */
struct Stabilizer {
    VertexIndex numQubits;
    vector<vector<LocCliffOp>> paulis;
    vector<RightPhase> rowsigns;
    vector<VertexIndex> vtxidx;
    Stabilizer(const GraphRegister &gr,
               const std::vector<VertexIndex> &qubits);
    void add_row(unsigned target, unsigned addend);
    void conjugate(unsigned row, unsigned col, const LocCliffOp trans);
};

#endif // STABILIZER_H
