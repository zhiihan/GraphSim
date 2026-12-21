// bindings_concatenated.cpp
//
// Python bindings for ConcatenatedCode and ConcatenatedDecoder (concatenated.h).
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "adaptive/concatenated.h"

namespace py = pybind11;
using namespace graphsim;

void bind_concatenated(py::module_ &m) {
    py::class_<ConcatenatedCode>(m, "ConcatenatedCode", R"doc(
        A concatenated graph code: every code qubit of a layer is encoded in a block of the next.

        ``layers`` are GraphCodes with one logical qubit each, the outermost first. A Pauli on a
        qubit of a layer is that logical Pauli of its block.
    )doc")
        .def(py::init<std::vector<GraphCode>>(), py::arg("layers"))
        .def_property_readonly("layers", &ConcatenatedCode::layers, "The code of each layer, the outermost first.")
        .def_property_readonly("n", &ConcatenatedCode::n, "The number of physical qubits.")
        .def("flatten", &ConcatenatedCode::flatten, R"doc(
            The same code as one GraphCode, for example to draw it or to simulate its encoder.

            Its input is vertex 0 and physical qubit i is vertex i + 1. The physical qubits of an
            innermost block are consecutive, as are the blocks of a larger block.
        )doc")
        .def("__repr__", [](const ConcatenatedCode &c) {
            std::string s = "graphsim.ConcatenatedCode(n=" + std::to_string(c.n()) + ", layers=[";
            for (size_t i = 0; i < c.layers().size(); i++) s += (i ? ", " : "") + std::to_string(c.layers()[i].n());
            return s + "])";
        });

    using Decoder = ConcatenatedDecoder;
    py::class_<Decoder, std::shared_ptr<Decoder>> decoder(m, "ConcatenatedDecoder", R"doc(
        Loss- and error-tolerant measurement of the logical qubit of a concatenated code.

        A LossDecoder runs on every block. When it asks for a qubit in some basis, the block
        below measures that logical Pauli, down to the physical qubits. A block that fails is a
        lost qubit to the layer above (Bell, Pettersson and Paesani, PRX Quantum 4, 020328,
        Sec. IV B).

        A block that succeeds passes up its corrected outcome and how likely that is wrong.
        With messages='shot' this is the probability given the block's results in this shot;
        with 'average' it is the block's average error rate, as in the paper.
    )doc");
    py::class_<Decoder::Reading>(decoder, "Result", "The result of a logical measurement.")
        .def_readonly("success", &Decoder::Reading::success, "Whether the logical qubit was measured (False: it is lost).")
        .def_property_readonly("outcome", [](const Decoder::Reading &r) -> std::optional<int> {
            if (!r.success || r.arbitrary) return std::nullopt;
            return r.outcome;
        }, "The corrected logical outcome as a bit (0 for +1), or None if it is lost or the basis is\n"
           "arbitrary.")
        .def_property_readonly("target", [](const Decoder::Reading &r) -> std::optional<size_t> {
            if (!r.success || !r.arbitrary) return std::nullopt;
            return r.target;
        }, "Arbitrary basis: the physical qubit that the logical one was teleported onto, else None.")
        .def_property_readonly("target_operators", [](const Decoder::Reading &r) -> py::object {
            if (!r.success || !r.arbitrary) return py::none();
            py::dict out;
            for (size_t i = 0; i < 3; i++) out[py::str(std::string(1, char('X' + i)))] = r.frame.pauli(i);
            return out;
        }, "Arbitrary basis: where the logical Paulis are on the target, as in\n"
           "LossDecoder.State.target_operators, else None.")
        .def_property_readonly("error_probability", [](const Decoder::Reading &r) -> std::optional<double> {
            if (!r.success) return std::nullopt;
            return r.error;
        }, "The probability that the outcome is wrong all the same (arbitrary basis: that the target\n"
           "has a Pauli error on top of target_operators), or None if it is lost. It is\n"
           "computed from the messages, so it is exact for messages='shot' only.")
        .def("__repr__", [](const Decoder::Reading &r) {
            if (!r.success) return std::string("graphsim.ConcatenatedDecoder.Result(success=False)");
            return "graphsim.ConcatenatedDecoder.Result(success=True, " +
                   (r.arbitrary ? "target=" + std::to_string(r.target) : "outcome=" + std::to_string(r.outcome)) +
                   ", error_probability=" + py::repr(py::float_(r.error)).cast<std::string>() + ")";
        });
    decoder
        .def(py::init([](const ConcatenatedCode &code, const std::string &basis, double transmission,
                         const std::optional<LossDecoder::PauliNoise> &pauli, const std::string &method,
                         const std::string &messages) {
                 if (messages != "shot" && messages != "average") {
                     throw py::value_error("messages must be 'shot' or 'average', not '" + messages + "'.");
                 }
                 return std::make_shared<Decoder>(code, basis, transmission,
                                                  pauli.value_or(LossDecoder::PauliNoise{0, 0, 0}), method,
                                                  messages == "average");
             }),
             py::arg("code"), py::arg("basis"), py::kw_only(), py::arg("transmission") = 1.0,
             py::arg("pauli") = py::none(), py::arg("method") = "greedy", py::arg("messages") = "shot", R"doc(
            A decoder for the logical ``basis``, 'X', 'Y', 'Z' or 'arbitrary'.

            ``transmission`` and ``pauli``, (px, py, pz) or None, are the noise on every physical
            qubit, as in LossDecoder. ``method`` is the LossDecoder method of every block. The
            decision tree of a block is walked in every layer but the outermost, so those
            layers need small codes (up to about 14 qubits).
        )doc")
        .def_property_readonly("code", &Decoder::code)
        .def_property_readonly("basis", &Decoder::basis)
        .def_property_readonly("method", &Decoder::method)
        .def_property_readonly("transmission", &Decoder::transmission)
        .def_property_readonly("pauli", [](const Decoder &d) { return py::make_tuple(d.pauli()[0], d.pauli()[1], d.pauli()[2]); })
        .def_property_readonly("messages", [](const Decoder &d) { return d.average_messages() ? "average" : "shot"; })
        .def("decode", [](const Decoder &d, const std::function<std::optional<int>(size_t, std::string)> &measure) {
                 return d.decode([&](size_t q, char basis) { return measure(q, basis == 'A' ? "arbitrary" : std::string(1, basis)); });
             }, py::arg("measure"), R"doc(
            Decode once. ``measure(i, basis)`` is called for each physical qubit the decoder wants.

            It returns the outcome bit (0 for +1) of measuring physical qubit i in 'X', 'Y' or 'Z',
            or None if the qubit is lost. For a decoder of the arbitrary basis, the basis can be
            'arbitrary': return anything but None if the qubit is there, and leave it unmeasured. In the flattened code, qubit i is vertex i + 1.
        )doc")
        .def("success_probability", &Decoder::success_probability,
             "Exact probability that the logical measurement is not lost.")
        .def("fault_probability", &Decoder::fault_probability, R"doc(
            Exact probability that the logical outcome is lost or wrong, for messages='average'.

            With messages='shot' (and more than one layer) estimate it with sample_faults.
        )doc")
        .def("sample_faults", [](const Decoder &d, size_t shots, uint64_t seed, uint64_t first_shot) {
                 const std::vector<uint8_t> faults = d.sample_faults(shots, seed, first_shot);
                 py::array_t<uint8_t> out(faults.size());
                 std::copy(faults.begin(), faults.end(), out.mutable_data());
                 return out;
             }, py::arg("shots"), py::kw_only(), py::arg("seed") = 0, py::arg("first_shot") = 0, R"doc(
            Monte Carlo at the decoder's noise: 0 if the logical outcome is right, 1 lost, 2 wrong.

            Every physical qubit the decoder asks for is simulated. Reproducible from the seed; a run
            split into batches with ``first_shot`` gives the same shots.
        )doc")
        .def("__repr__", [](const Decoder &d) {
            return "graphsim.ConcatenatedDecoder(basis='" + d.basis() + "', n=" + std::to_string(d.code().n()) +
                   ", messages='" + (d.average_messages() ? "average" : "shot") + "')";
        });
}
