// Python bindings for graphsim::GraphCode.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "graphcode.h"
#include "pauli_decoder.h"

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

    py::class_<PauliMeasurement>(m, "PauliMeasurement", "A single-qubit Pauli measurement to attempt: a vertex of the register and a basis.")
        .def_readonly("qubit", &PauliMeasurement::qubit, "The vertex of the register to measure.")
        .def_property_readonly("basis", [](const PauliMeasurement &p) { return std::string(1, p.basis); },
                               "'X', 'Y' or 'Z'.")
        .def("__eq__", [](const PauliMeasurement &a, const PauliMeasurement &b) { return a == b; })
        .def("__hash__", [](const PauliMeasurement &p) { return std::hash<size_t>()(p.qubit * 4 + (p.basis & 3)); })
        .def("__repr__", [](const PauliMeasurement &p) {
            return "PauliMeasurement(qubit=" + std::to_string(p.qubit) + ", basis='" + std::string(1, p.basis) + "')";
        });

    py::class_<PauliDecoding>(m, "PauliDecoding", "Where a PauliDecoder has got to, given the outcomes so far.")
        .def_readonly("finished", &PauliDecoding::finished, "Whether decoding has ended.")
        .def_readonly("success", &PauliDecoding::success, "Whether the logical Pauli was measured (once finished).")
        .def_property_readonly("next", [](const PauliDecoding &d) { return d.next; },
                               "The measurement to attempt next, or None once finished.")
        .def_readonly("measured", &PauliDecoding::measured, "The successful measurements, in order.")
        .def_readonly("lost", &PauliDecoding::lost, "The qubits found lost, in order.")
        .def_readonly("logical_operator", &PauliDecoding::logical_operator,
                      "On success, the logical operator that was read out, as a signed Pauli string over the code qubits.")
        .def("logical_outcome", &PauliDecoding::logical_outcome, py::arg("results"),
             "The measured value of the logical Pauli as a bit (0 for +1), from the outcome bit of each\n"
             "successful measurement in `measured`, in order. Only after success.")
        .def("__repr__", [](const PauliDecoding &d) {
            std::string s = "PauliDecoding(finished=" + std::string(d.finished ? "True" : "False");
            if (d.finished) s += std::string(", success=") + (d.success ? "True" : "False");
            if (d.next) {
                s += ", next=(" + std::to_string(d.next->qubit) + ", '" + std::string(1, d.next->basis) + "')";
            }
            return s + ")";
        });

    py::class_<PauliDecoder>(m, "PauliDecoder", R"doc(
        Loss-tolerant measurement of a logical Pauli of a graph code.

        Measures logical X, Y or Z of one logical qubit by measuring code qubits one at a time
        in Pauli bases, when a qubit may be lost and is only found out to be lost when measured
        (Bell, Pettersson and Paesani, PRX Quantum 4, 020328, Sec. II A and Algorithm 1).
        The next measurement comes from the lightest logical operator still compatible with the
        measurements made and the qubits lost. It is a function of the outcomes so far, so the
        decision tree can be walked exactly. Limited to 7 code qubits.
    )doc")
        .def(py::init<const GraphCode &, char, size_t>(), py::arg("code"), py::arg("pauli"), py::arg("logical") = 0,
             "A decoder for the logical Pauli 'X', 'Y' or 'Z' of logical qubit `logical` of the code.")
        .def_property_readonly("pauli", [](const PauliDecoder &d) { return std::string(1, d.pauli()); })
        .def_property_readonly("logical", &PauliDecoder::logical)
        .def("logical_operators", &PauliDecoder::logical_operators,
             "The logical operators that measure the Pauli: it times each stabilizer, as signed Pauli strings.")
        .def("decode", &PauliDecoder::decode, py::arg("outcomes") = std::vector<bool>{}, R"doc(
            Replay a decoding from the outcomes of its attempts so far.

            outcomes[i] says whether the i-th measurement the decoder asked for succeeded (True)
            or its qubit was lost (False). The result says what to measure next, or that decoding
            has ended.
        )doc")
        .def("sample", &PauliDecoder::sample, py::arg("transmission"), py::arg("seed"),
             "Decode once, each attempt succeeding with probability `transmission`. Reproducible from the seed.")
        .def("outcome_counts", &PauliDecoder::outcome_counts,
             "The successful leaves of the decision tree: {(successes, losses): number of leaves}.")
        .def("success_probability", &PauliDecoder::success_probability, py::arg("transmission"),
             "Exact probability of a successful logical measurement when each qubit is transmitted with this probability.")
        .def("break_even_loss", &PauliDecoder::break_even_loss,
             "The physical loss rate below which the logical loss rate is lower, or None if there is none.")
        .def("__repr__", [](const PauliDecoder &d) {
            return "graphsim.PauliDecoder(pauli='" + std::string(1, d.pauli()) + "', logical=" +
                   std::to_string(d.logical()) + ")";
        });
}
