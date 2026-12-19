// Python bindings for graphsim::GraphCode.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "graphcode.h"

namespace py = pybind11;
using namespace graphsim;

void bind_graphcode(py::module_ &m) {
    py::class_<GraphCode>(m, "GraphCode", R"doc(
        A quantum error-correcting code defined by a register and its input vertices.

        The register holds a stabilizer state on n + k qubits, k of which are
        inputs. Its state is (H ⊗ E)|Φ+>, where E encodes k logical qubits into
        the other n (code) qubits: each input is like a |+> joined to the code
        qubits by CZs. For a graph state this is the graph code of Schlingemann
        and Werner, and the logical Z of an input is Z on its neighbors (Hwang
        and Heo, arXiv:1511.05647); with VOPs, any stabilizer code can be
        written this way. The register is copied, so later changes to it don't change
        the code.

        Pauli strings are over the code qubits in the order of ``qubits``, with
        a sign, in the format of ``GraphRegister.stabilizer_list()``.
    )doc")
        .def(py::init<const GraphRegister &, const std::vector<VertexIndex> &>(), py::arg("register"),
             py::arg("inputs"), R"doc(
            The code of a register with the given input vertices.

            Raises ValueError if there are no inputs, an input is repeated or
            out of range, every vertex is an input, or the inputs are not
            maximally entangled with the other qubits (then no code exists).
        )doc")
        .def_property_readonly("n", &GraphCode::n, "Number of code qubits.")
        .def_property_readonly("k", &GraphCode::k, "Number of logical qubits (input vertices).")
        .def_property_readonly("inputs", &GraphCode::inputs, "The input vertices, one per logical qubit.")
        .def_property_readonly("qubits", &GraphCode::qubits,
                               "The code qubits: every vertex that is not an input, in increasing order.")
        .def_property_readonly("register", [](const GraphCode &c) { return c.graph_register(); },
                               "A copy of the register the code was made from.")
        .def("stabilizers", &GraphCode::stabilizers,
             "The n - k stabilizer generators, in canonical (reduced row echelon) form.")
        .def("logical_x", &GraphCode::logical_x,
             "The logical X operator of each logical qubit: the code part of the stabilizer element that is Z on its input.")
        .def("logical_z", &GraphCode::logical_z,
             "The logical Z operator of each logical qubit: the code part of the stabilizer element that is X on its input\n"
             "(for a graph state, Z on the input's neighbors).")
        .def("canonical_logicals", &GraphCode::canonical_logicals, R"doc(
            The logical X and Z operators in canonical form, as a pair (logical_x, logical_z).

            Each is reduced by the stabilizers (in their canonical form), so it
            depends only on the code and its logical operators, not on the graph:
            two registers that define the same code give the same strings, even
            when logical_x() and logical_z() differ by stabilizers. These are the
            same logical operators as logical_x() and logical_z(), but usually
            not as light.
        )doc")
        .def("distance", &GraphCode::distance, py::arg("max_weight") = py::none(), R"doc(
            The code distance: the least weight of a logical operator that is not a stabilizer.

            Exact. It searches Paulis by weight, or walks all 2^(n+k) elements of
            the stabilizer group when that is cheaper, so it suits codes up to a
            few dozen qubits, or larger codes of small distance. With max_weight,
            returns None as soon as it knows the distance is larger.
        )doc")
        .def("min_weight_logical", &GraphCode::min_weight_logical, py::arg("max_weight") = py::none(),
             "A nontrivial logical operator of least weight (its sign is +), or None if it weighs more than max_weight.")
        .def("encoder_circuit", &GraphCode::encoder_circuit, R"doc(
            A circuit that encodes the k logical qubits.

            Logical qubit i starts on qubit inputs[i] and every code qubit starts
            in any state (they are reset to |+>). The circuit applies H to the
            inputs, the CZs of the graph, measures the inputs in X and fixes the outcomes with
            classical feedback (``CZ rec[-1] 3``), then applies the code qubits'
            VOPs. Afterwards X_i and Z_i of the input state are logical_x()[i] and
            logical_z()[i] on the code qubits. Valid Stim.
        )doc")
        .def("__repr__", [](const GraphCode &c) {
            std::string ins;
            for (size_t i = 0; i < c.inputs().size(); i++) ins += (i ? ", " : "") + std::to_string(c.inputs()[i]);
            return "graphsim.GraphCode(n=" + std::to_string(c.n()) + ", k=" + std::to_string(c.k()) + ", inputs=[" +
                   ins + "])";
        });
}
