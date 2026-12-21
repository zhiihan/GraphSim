// Python bindings for graphsim::Circuit, mirroring stim.Circuit's API.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <optional>
#include <sstream>

#include "circuit/circuit.h"

namespace py = pybind11;
using namespace graphsim;

namespace {

GateTarget to_target(const py::handle &obj) {
    if (py::isinstance<GateTarget>(obj)) return obj.cast<GateTarget>();
    if (py::isinstance<py::str>(obj)) return GateTarget::parse(obj.cast<std::string>());
    if (py::isinstance<py::bool_>(obj)) throw py::type_error("Targets must be ints, strings or GateTargets, not bool.");
    if (py::isinstance<py::int_>(obj)) {
        long long q = obj.cast<long long>();
        if (q < 0) throw py::value_error("Qubit targets must be non-negative.");
        return GateTarget::qubit((uint64_t)q);
    }
    throw py::type_error("Targets must be ints, strings or GateTargets.");
}

// Strings may hold several targets or a product, e.g. "X0*X1 !2".
void add_targets(std::vector<GateTarget> &out, const py::handle &obj) {
    if (py::isinstance<py::str>(obj)) {
        for (const GateTarget &t : GateTarget::parse_all(obj.cast<std::string>())) out.push_back(t);
    } else {
        out.push_back(to_target(obj));
    }
}

std::vector<GateTarget> to_targets(const py::object &obj) {
    std::vector<GateTarget> out;
    if (obj.is_none()) return out;
    if (py::isinstance<py::str>(obj) || py::isinstance<py::int_>(obj) || py::isinstance<GateTarget>(obj)) {
        add_targets(out, obj);
        return out;
    }
    for (const py::handle &h : obj) add_targets(out, h);
    return out;
}

std::vector<double> to_args(const py::object &obj) {
    std::vector<double> out;
    if (obj.is_none()) return out;
    if (py::isinstance<py::float_>(obj) || py::isinstance<py::int_>(obj)) {
        out.push_back(obj.cast<double>());
        return out;
    }
    for (const py::handle &h : obj) out.push_back(h.cast<double>());
    return out;
}

py::array_t<bool> bool_array(const std::vector<uint8_t> &v) {
    py::array_t<bool> arr((py::ssize_t)v.size());
    auto buf = arr.mutable_unchecked<1>();
    for (size_t i = 0; i < v.size(); i++) buf((py::ssize_t)i) = v[i] != 0;
    return arr;
}

py::array_t<bool> bool_matrix(const std::vector<uint8_t> &v, uint64_t rows, uint64_t cols) {
    py::array_t<bool> arr({(py::ssize_t)rows, (py::ssize_t)cols});
    auto buf = arr.mutable_unchecked<2>();
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c = 0; c < cols; c++) buf((py::ssize_t)r, (py::ssize_t)c) = v[r * cols + c] != 0;
    return arr;
}

// Rows of cols bits, packed 8 per byte with the first bit in the lowest bit of
// the first byte: numpy.packbits(bitorder="little"), Stim's bit_packed format.
py::array_t<uint8_t> packed_matrix(const std::vector<uint8_t> &v, uint64_t rows, uint64_t cols) {
    uint64_t bytes = (cols + 7) / 8;
    py::array_t<uint8_t> arr({(py::ssize_t)rows, (py::ssize_t)bytes});
    auto buf = arr.mutable_unchecked<2>();
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < bytes; b++) buf((py::ssize_t)r, (py::ssize_t)b) = 0;
        for (uint64_t c = 0; c < cols; c++) {
            if (v[r * cols + c]) buf((py::ssize_t)r, (py::ssize_t)(c / 8)) |= (uint8_t)(1u << (c % 8));
        }
    }
    return arr;
}

py::object sample_matrix(const std::vector<uint8_t> &v, uint64_t rows, uint64_t cols, bool bit_packed) {
    if (bit_packed) return packed_matrix(v, rows, cols);
    return bool_matrix(v, rows, cols);
}

uint64_t seed_or_random(const std::optional<uint64_t> &seed) { return seed ? *seed : random_seed(); }

std::string target_repr(const GateTarget &t) {
    switch (t.kind) {
    case GateTarget::COMBINER: return "graphsim.target_combiner()";
    case GateTarget::REC: return "graphsim.target_rec(" + std::to_string(t.value) + ")";
    case GateTarget::PAULI:
        return std::string("graphsim.target_") + (char)std::tolower(t.pauli) + "(" + std::to_string(t.value) +
               (t.inverted ? ", invert=True" : "") + ")";
    default:
        return t.inverted ? "graphsim.target_inv(" + std::to_string(t.value) + ")" : "graphsim.GateTarget(" + std::to_string(t.value) + ")";
    }
}

// An instruction or repeat block as handed out to Python.
py::object wrap_instruction(const Instruction &ins);

struct RepeatBlock {
    uint64_t repeat_count;
    Circuit body;
    std::string tag;
};

py::object wrap_instruction(const Instruction &ins) {
    if (ins.is_repeat()) return py::cast(RepeatBlock{ins.repeat_count, *ins.body, ins.tag});
    return py::cast(ins);
}

void append_object(Circuit &c, const py::object &name, const py::object &targets, const py::object &arg,
                   const std::string &tag) {
    if (py::isinstance<Instruction>(name)) {
        const Instruction &ins = name.cast<const Instruction &>();
        c.append(ins.name, ins.targets, ins.args, ins.tag);
    } else if (py::isinstance<RepeatBlock>(name)) {
        const RepeatBlock &b = name.cast<const RepeatBlock &>();
        c.append_repeat(b.repeat_count, b.body, b.tag);
    } else if (py::isinstance<Circuit>(name)) {
        c.append_circuit(name.cast<const Circuit &>());
    } else {
        c.append(name.cast<std::string>(), to_targets(targets), to_args(arg), tag);
    }
}

Circuit repeated(const Circuit &c, uint64_t n) {
    Circuit out;
    if (n == 0 || c.instructions.empty()) return out;
    if (n == 1) return c;
    out.append_repeat(n, c);
    return out;
}

} // namespace

void bind_circuit(py::module_ &m) {
    py::class_<GateTarget>(m, "GateTarget",
                           "A target of a circuit instruction: a qubit, an inverted qubit, a Pauli on a qubit, "
                           "a measurement record lookback such as rec[-1], or the '*' combiner.")
        .def(py::init([](const py::object &obj) { return to_target(obj); }), py::arg("value"),
             "Make a target from a qubit index, a GateTarget, or target text such as '!3', 'X2' or 'rec[-1]'.")
        .def_property_readonly("value", [](const GateTarget &t) { return t.value; },
                               "The qubit index, or the (negative) record lookback.")
        .def_property_readonly("qubit_value",
                               [](const GateTarget &t) -> std::optional<int64_t> {
                                   if (t.kind == GateTarget::QUBIT || t.kind == GateTarget::PAULI) return t.value;
                                   return std::nullopt;
                               })
        .def_property_readonly("is_qubit_target", [](const GateTarget &t) { return t.kind == GateTarget::QUBIT; })
        .def_property_readonly("is_inverted_result_target", [](const GateTarget &t) { return t.inverted; })
        .def_property_readonly("is_measurement_record_target", [](const GateTarget &t) { return t.kind == GateTarget::REC; })
        .def_property_readonly("is_combiner", [](const GateTarget &t) { return t.kind == GateTarget::COMBINER; })
        .def_property_readonly("is_x_target", [](const GateTarget &t) { return t.kind == GateTarget::PAULI && t.pauli == 'X'; })
        .def_property_readonly("is_y_target", [](const GateTarget &t) { return t.kind == GateTarget::PAULI && t.pauli == 'Y'; })
        .def_property_readonly("is_z_target", [](const GateTarget &t) { return t.kind == GateTarget::PAULI && t.pauli == 'Z'; })
        .def_property_readonly("pauli_type", [](const GateTarget &t) { return std::string(1, t.kind == GateTarget::PAULI ? t.pauli : 'I'); })
        .def("__str__", &GateTarget::str)
        .def("__repr__", &target_repr)
        .def("__eq__", [](const GateTarget &a, const py::object &b) {
            return py::isinstance<GateTarget>(b) && a == b.cast<GateTarget>();
        })
        .def("__hash__", [](const GateTarget &t) { return py::hash(py::str(t.str())); });

    m.def("target_rec", &GateTarget::rec, py::arg("lookback_index"), "A measurement record target, e.g. target_rec(-1) for rec[-1].");
    m.def("target_inv", [](const py::object &q) {
            GateTarget t = to_target(q);
            t.inverted = !t.inverted;
            return t;
        }, py::arg("qubit"), "An inverted-result target, e.g. target_inv(3) for !3.");
    m.def("target_x", [](uint64_t q, bool invert) { return GateTarget::pauli_target('X', q, invert); },
          py::arg("qubit"), py::arg("invert") = false, "An X Pauli target, e.g. for MPP or E.");
    m.def("target_y", [](uint64_t q, bool invert) { return GateTarget::pauli_target('Y', q, invert); },
          py::arg("qubit"), py::arg("invert") = false, "A Y Pauli target, e.g. for MPP or E.");
    m.def("target_z", [](uint64_t q, bool invert) { return GateTarget::pauli_target('Z', q, invert); },
          py::arg("qubit"), py::arg("invert") = false, "A Z Pauli target, e.g. for MPP or E.");
    m.def("target_pauli", [](uint64_t q, const std::string &p, bool invert) {
            if (p.size() != 1) throw py::value_error("pauli must be 'X', 'Y' or 'Z'.");
            return GateTarget::pauli_target(p[0], q, invert);
        }, py::arg("qubit_index"), py::arg("pauli"), py::arg("invert") = false, "A Pauli target.");
    m.def("target_combiner", &GateTarget::combiner, "The '*' that joins Paulis into a product in MPP.");
    m.def("supported_gates", &supported_gate_names, "Canonical names of every instruction graphsim.Circuit accepts.");

    py::class_<Instruction>(m, "CircuitInstruction", "One instruction of a circuit.")
        .def(py::init([](const std::string &name, const py::object &targets, const py::object &gate_args,
                         const std::string &tag) {
                 Circuit tmp;
                 tmp.append(name, to_targets(targets), to_args(gate_args), tag);
                 return tmp.instructions[0];
             }),
             py::arg("name"), py::arg("targets") = py::tuple(), py::arg("gate_args") = py::tuple(),
             py::kw_only(), py::arg("tag") = "")
        .def_property_readonly("name", [](const Instruction &i) { return i.name; })
        .def_property_readonly("tag", [](const Instruction &i) { return i.tag; })
        .def("targets_copy", [](const Instruction &i) { return i.targets; })
        .def("gate_args_copy", [](const Instruction &i) { return i.args; })
        .def("__str__", &Instruction::str)
        .def("__repr__", [](const Instruction &i) { return "graphsim.CircuitInstruction('" + i.str() + "')"; })
        .def("__eq__", [](const Instruction &a, const py::object &b) {
            return py::isinstance<Instruction>(b) && a == b.cast<const Instruction &>();
        });

    // Registered before its methods are bound, so signatures that mention
    // Circuit (CircuitRepeatBlock's) name the Python type, not the C++ one.
    py::class_<Circuit> circuit_class(m, "Circuit",
                                      "A circuit in a subset of Stim's circuit language, run on a GraphRegister.\n\n"
                                      "Every circuit GraphSim accepts is also a valid stim.Circuit: stim.Circuit(str(c)) "
                                      "round-trips.");

    py::class_<RepeatBlock>(m, "CircuitRepeatBlock", "A REPEAT block of a circuit.")
        .def(py::init([](uint64_t count, const Circuit &body, const std::string &tag) {
                 if (count == 0) throw py::value_error("REPEAT count must be at least 1.");
                 return RepeatBlock{count, body, tag};
             }),
             py::arg("repeat_count"), py::arg("body"), py::kw_only(), py::arg("tag") = "")
        .def_property_readonly("name", [](const RepeatBlock &) { return std::string("REPEAT"); })
        .def_property_readonly("repeat_count", [](const RepeatBlock &b) { return b.repeat_count; })
        .def_property_readonly("tag", [](const RepeatBlock &b) { return b.tag; })
        .def("body_copy", [](const RepeatBlock &b) { return b.body; });

    py::class_<NoiseEvent>(m, "NoiseEvent", "One noise event that fired in a shot.")
        .def_property_readonly("gate", [](const NoiseEvent &e) { return e.gate; },
                               "The instruction's name, e.g. 'Z_ERROR'.")
        .def_property_readonly("instruction", [](const NoiseEvent &e) { return e.instruction; },
                               "Index of the instruction among those executed, REPEAT blocks unrolled.")
        .def_property_readonly("qubits", [](const NoiseEvent &e) { return e.qubits; },
                               "The qubits it acted on.")
        .def_property_readonly("paulis", [](const NoiseEvent &e) { return e.paulis; },
                               "One Pauli per qubit, e.g. 'XZ'. Empty for a flipped measurement result.")
        .def_property_readonly("measurement",
                               [](const NoiseEvent &e) -> std::optional<int64_t> {
                                   if (e.measurement < 0) return std::nullopt;
                                   return e.measurement;
                               },
                               "The record entry it wrote (a herald bit) or flipped (a noisy measurement), "
                               "or None for Pauli noise.")
        .def("__eq__", [](const NoiseEvent &a, const NoiseEvent &b) {
            return a.gate == b.gate && a.instruction == b.instruction && a.qubits == b.qubits &&
                   a.paulis == b.paulis && a.measurement == b.measurement;
        })
        .def("__repr__", [](const NoiseEvent &e) {
            std::string q;
            for (size_t i = 0; i < e.qubits.size(); i++) q += (i ? ", " : "") + std::to_string(e.qubits[i]);
            return "graphsim.NoiseEvent(gate='" + e.gate + "', instruction=" + std::to_string(e.instruction) +
                   ", qubits=[" + q + "], paulis='" + e.paulis + "', measurement=" +
                   (e.measurement < 0 ? std::string("None") : std::to_string(e.measurement)) + ")";
        });

    py::class_<ShotResult>(m, "ShotResult", "The outcome of Circuit.simulate_shot.")
        .def_property_readonly("measurements", [](const ShotResult &s) { return bool_array(s.measurements); },
                               "The measurement record, herald bits included.")
        .def_property_readonly("detectors", [](const ShotResult &s) { return bool_array(s.detectors); },
                               "Detection events: each detector's parity XOR its noiseless value.")
        .def_property_readonly("observables", [](const ShotResult &s) { return bool_array(s.observables); },
                               "Observable flips: each observable's parity XOR its noiseless value.")
        .def_property_readonly("register", [](const ShotResult &s) { return s.final_register; },
                               "A copy of the GraphRegister after the shot.")
        .def_property_readonly("erased", [](const ShotResult &s) { return bool_array(s.erased); },
                               "One flag per measurement record entry: True where a qubit of that measurement "
                               "was lost (a HERALDED_ERASE fired on it) since it was last reset.")
        .def_property_readonly("errors", [](const ShotResult &s) { return s.errors; },
                               "The noise events that fired, in order, as NoiseEvent objects.")
        .def_property_readonly("flipped", [](const ShotResult &s) { return bool_array(s.flipped); },
                               "One flag per measurement record entry: True where noise flipped the result "
                               "(a measurement flip, or Pauli noise that anticommutes with what was measured).")
        .def_property_readonly("frame", [](const ShotResult &s) { return s.frame; },
                               "The Pauli frame at the end of the shot: one of I, X, Y, Z per qubit, the "
                               "Pauli noise the state carries relative to a noiseless shot.")
        .def_property_readonly("lost", [](const ShotResult &s) { return bool_array(s.lost); },
                               "One flag per qubit: True where the qubit was lost (a HERALDED_ERASE fired on it) "
                               "and has not been reset since. Pass it to LossDecoder.run with the register.");

    py::class_<MeasurementSampler>(m, "CompiledMeasurementSampler", "Samples measurement records from a circuit.")
        .def("sample", [](MeasurementSampler &s, uint64_t shots, bool bit_packed) {
                 return sample_matrix(s.sample(shots), shots, s.num_measurements(), bit_packed);
             }, py::arg("shots"), py::kw_only(), py::arg("bit_packed") = false,
             "Return a bool array of shape (shots, num_measurements). With bit_packed, a uint8 array of "
             "shape (shots, ceil(num_measurements / 8)) instead, 8 results per byte, first in the lowest "
             "bit, as in Stim.");

    py::class_<DetectorSampler>(m, "CompiledDetectorSampler", "Samples detection events and observable flips.")
        .def("sample", [](DetectorSampler &s, uint64_t shots, bool append_observables, bool separate_observables,
                          bool bit_packed) -> py::object {
                 std::vector<uint8_t> det, obs;
                 s.sample(shots, det, obs);
                 uint64_t nd = s.num_detectors(), no = s.num_observables();
                 if (separate_observables && append_observables) {
                     throw py::value_error("Pass at most one of append_observables and separate_observables.");
                 }
                 if (separate_observables) {
                     return py::make_tuple(sample_matrix(det, shots, nd, bit_packed),
                                           sample_matrix(obs, shots, no, bit_packed));
                 }
                 if (append_observables) {
                     std::vector<uint8_t> both;
                     both.reserve(shots * (nd + no));
                     for (uint64_t r = 0; r < shots; r++) {
                         both.insert(both.end(), det.begin() + r * nd, det.begin() + (r + 1) * nd);
                         both.insert(both.end(), obs.begin() + r * no, obs.begin() + (r + 1) * no);
                     }
                     return sample_matrix(both, shots, nd + no, bit_packed);
                 }
                 return sample_matrix(det, shots, nd, bit_packed);
             }, py::arg("shots"), py::kw_only(), py::arg("append_observables") = false,
             py::arg("separate_observables") = false, py::arg("bit_packed") = false,
             "Return detection events of shape (shots, num_detectors), with observables appended or "
             "returned separately if asked. With bit_packed, each row is packed 8 bits per byte, first "
             "in the lowest bit, as in Stim.");

    circuit_class
        .def(py::init([](const std::string &text) { return Circuit(text); }), py::arg("stim_program_text") = "")
        .def("append_from_stim_program_text", &Circuit::append_from_text, py::arg("stim_program_text"))
        .def("append", &append_object, py::arg("name"), py::arg("targets") = py::tuple(), py::arg("arg") = py::none(),
             py::kw_only(), py::arg("tag") = "",
             "Append an instruction by name, targets and parens arguments, or append a "
             "CircuitInstruction, CircuitRepeatBlock or Circuit.")
        .def("copy", [](const Circuit &c) { return c; })
        .def("clear", [](Circuit &c) { c.instructions.clear(); })
        .def_property_readonly("num_qubits", &Circuit::num_qubits)
        .def_property_readonly("num_measurements", &Circuit::num_measurements)
        .def_property_readonly("num_detectors", &Circuit::num_detectors)
        .def_property_readonly("num_observables", &Circuit::num_observables)
        .def("transmission", &Circuit::transmission, R"doc(
            The probability that each qubit is still there at the end of the circuit, one per qubit.

            The product of (1 - p) over the HERALDED_ERASE(p) applied to the qubit since it was last
            reset (R, RX, RY, MR, MRX, MRY), following SWAPs, with REPEAT blocks unrolled. For a code
            prepared by GraphCode.encoder_circuit() followed by erasures, pass the entries of the code
            qubits to LossDecoder as its transmission.
        )doc")
        .def("__len__", [](const Circuit &c) { return c.instructions.size(); })
        .def("__getitem__", [](const Circuit &c, long long i) {
            long long n = (long long)c.instructions.size();
            if (i < 0) i += n;
            if (i < 0 || i >= n) throw py::index_error("Circuit index out of range.");
            return wrap_instruction(c.instructions[(size_t)i]);
        })
        .def("__iter__", [](const Circuit &c) {
            py::list items;
            for (const Instruction &ins : c.instructions) items.append(wrap_instruction(ins));
            return py::iter(items);
        })
        .def("__str__", &Circuit::str)
        .def("__repr__", [](const Circuit &c) {
            return c.instructions.empty() ? std::string("graphsim.Circuit()")
                                          : "graphsim.Circuit('''\n" + c.str() + "\n''')";
        })
        .def("__eq__", [](const Circuit &a, const py::object &b) {
            return py::isinstance<Circuit>(b) && a == b.cast<const Circuit &>();
        })
        .def("__ne__", [](const Circuit &a, const py::object &b) {
            return !(py::isinstance<Circuit>(b) && a == b.cast<const Circuit &>());
        })
        .def("__add__", [](const Circuit &a, const Circuit &b) {
            Circuit out = a;
            out.append_circuit(b);
            return out;
        })
        .def("__iadd__", [](Circuit &a, const Circuit &b) -> Circuit & {
            a.append_circuit(b);
            return a;
        })
        .def("__mul__", &repeated, py::arg("repetitions"))
        .def("__rmul__", &repeated, py::arg("repetitions"))
        .def("compile_sampler", [](const Circuit &c, std::optional<uint64_t> seed) {
                 return MeasurementSampler(c, seed_or_random(seed));
             }, py::kw_only(), py::arg("seed") = py::none(),
             "Return a Pauli-frame sampler of measurement records. It follows the same distribution as "
             "simulate_shot, and a seed gives the same samples on every machine and for any batch size.")
        .def("compile_detector_sampler", [](const Circuit &c, std::optional<uint64_t> seed) {
                 return DetectorSampler(c, seed_or_random(seed));
             }, py::kw_only(), py::arg("seed") = py::none(),
             "Return a Pauli-frame sampler of detection events and observable flips.")
        .def("simulate_shot", [](const Circuit &c, std::optional<uint64_t> seed) {
                 return c.simulate_shot(seed_or_random(seed));
             }, py::arg("seed") = py::none(),
             "Run one noisy shot on a GraphRegister. Returns the measurement record, detection events, "
             "observable flips and the final register. The same seed gives the same shot.");
}
