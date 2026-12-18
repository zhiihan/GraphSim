#include "stabilizer.h"
#include "graphsim.h"
#include <cstdlib>

Stabilizer::Stabilizer(const GraphRegister &gr,
                       const vector<VertexIndex> &qubits)
    : paulis(qubits.size(), vector<LocCliffOp>(qubits.size(), lco_Id)),
      rowsigns(qubits.size()), vtxidx(qubits.size()) {
    numQubits = qubits.size();
    // Build the graph adjacency matrix with Z's and X's in the diagonal
    // and apply the local Clifford unitaries:
    int in = 0;
    for (auto i = qubits.begin(); i != qubits.end(); i++, in++) {
        rowsigns[in] = RightPhase(0);
        vtxidx[in] = *i;
        int jn = 0;
        for (auto j = qubits.begin(); j != qubits.end(); j++, jn++) {
            if (i == j) {
                paulis[in][jn] = lco_X;
            } else {
                if (gr.vertices[*i].neighbors.find(*j) !=
                    gr.vertices[*i].neighbors.end()) {
                    paulis[in][jn] = lco_Z;
                } else {
                    paulis[in][jn] = lco_Id;
                }
            }
            // Now the local Clifford unitaries:
            conjugate(in, jn, gr.vertices[*j].byprod);
        }
    }
}

//! Replace row 'target' by the product of rows 'target' and 'addend', sign
//! included.
void Stabilizer::add_row(unsigned target, unsigned addend) {
    rowsigns[target] = rowsigns[target] + rowsigns[addend];
    for (unsigned col = 0; col < numQubits; col++) {
        rowsigns[target] =
            rowsigns[target] +
            LocCliffOp::mult_phase(paulis[target][col], paulis[addend][col]);
        paulis[target][col] = paulis[target][col] * paulis[addend][col];
    }
}

void Stabilizer::conjugate(unsigned row, unsigned col, const LocCliffOp trans) {
    rowsigns[row] = rowsigns[row] + paulis[row][col].conjugate(trans);
}
