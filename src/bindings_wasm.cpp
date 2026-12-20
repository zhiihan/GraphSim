// Emscripten (embind) bindings for GraphSim, for use from JavaScript.
//
// Method names match the Python (pybind11) bindings in bindings.cpp, so the
// same calls work in both languages. Differences, because JavaScript has no
// overloading: VOP takes a name such as "YC", and VOP_index an integer 0..23.
// copy(), reduced_form() and canonical_form() return new registers; free
// registers with delete().
//
// Circuit mirrors graphsim.Circuit in Python (a subset of Stim's circuit
// language). Differences: optional arguments are passed positionally
// (simulate_shot(seed), compile_sampler(seed)), ShotResult.register() is a
// method returning a new GraphRegister to delete(), and detector samples take
// an options object {append_observables, separate_observables}.
//
// GraphCode mirrors graphsim.GraphCode: new GraphCode(register, inputs), with
// canonical_logicals() returning [logical_x, logical_z],
// distance(maxWeight) and min_weight_logical(maxWeight) returning null when
// the distance exceeds maxWeight, and encoder_circuit() a new Circuit to
// delete(); n, k, inputs and qubits are methods.
//
// Built by wasm/build.sh. GPL-2.0-or-later, like the rest of GraphSim.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "circuit.h"
#include "graphcode.h"
#include "graphsim.h"
#include "loccliff.h"
#include "stabilizer.h"

using emscripten::val;

namespace {

[[noreturn]] void throw_js(const std::string &msg) {
    val::global("Error").new_(msg).throw_();
    __builtin_unreachable();
}

void check_vertex(const GraphRegister &gr, VertexIndex v) {
    if (v >= gr.vertices.size()) throw_js("Vertex index out of range");
}

LocCliffOp vop_from_name(const std::string &s) {
    if (s.size() != 2) throw_js("VOP name must be 2 characters, e.g. 'IA'");
    const std::string signs = "IXYZ", perms = "ABCDEF";
    auto sign = signs.find(s[0]);
    auto perm = perms.find(s[1]);
    if (sign == std::string::npos) throw_js("First character must be I, X, Y, Z");
    if (perm == std::string::npos) throw_js("Second character must be A-F");
    return LocCliffOp(sign, perm);
}

template <typename T> val to_js_array(const std::vector<T> &v) {
    val arr = val::array();
    for (size_t i = 0; i < v.size(); i++) arr.set(i, v[i]);
    return arr;
}

struct Register {
    GraphRegister gr;

    explicit Register(unsigned n) : gr(n) {}
    Register(unsigned n, double seed) : gr(n) {
        if (!(seed >= 0) || seed != std::floor(seed) || seed > 9007199254740991.0) {
            throw_js("seed must be a non-negative integer");
        }
        gr.seed((uint64_t)seed);
    }
    explicit Register(const GraphRegister &g) : gr(g) {}

    unsigned num_qubits() const { return gr.num_qubits(); }
    Register *copy() const { return new Register(gr); }
    Register *merge(const Register &other) const { return new Register(gr.merge(other.gr)); }

    void H(unsigned v) { gr.hadamard(v); }
    void S(unsigned v) { gr.phaserot(v); }
    void X(unsigned v) { gr.bitflip(v); }
    void Z(unsigned v) { gr.phaseflip(v); }
    void I(unsigned v) { gr.identity(v); }

    void CZ(unsigned a, unsigned b) {
        if (a == b) throw_js("CZ needs two different qubits");
        gr.cphase(a, b);
    }
    bool get_fast_cphase() const { return gr.fast_cphase; }
    void set_fast_cphase(bool on) { gr.fast_cphase = on; }

    void CX(unsigned c, unsigned t) {
        if (c == t) throw_js("CX needs two different qubits");
        gr.cnot(c, t);
    }

    void vop_int(unsigned v, unsigned op) {
        if (op > 23) throw_js("VOP index must be in 0..23");
        gr.local_op(v, LocCliffOp(op));
    }
    void vop_name(unsigned v, const std::string &name) { gr.local_op(v, vop_from_name(name)); }

    int measure(unsigned v, int force, const std::string &basis) {
        check_vertex(gr, v);
        if (force < -1 || force > 1) throw_js("force must be -1, 0 or 1");
        LocCliffOp b = lco_Z;
        if (basis == "X") b = lco_X;
        else if (basis == "Y") b = lco_Y;
        else if (basis != "Z") throw_js("basis must be 'X', 'Y', or 'Z'");
        return gr.measure(v, b, nullptr, force);
    }

    void invert_neighborhood(unsigned v) {
        check_vertex(gr, v);
        gr.invert_neighborhood(v);
    }
    void local_complementation(unsigned v) {
        check_vertex(gr, v);
        gr.local_complementation(v);
    }

    void add_edge(unsigned a, unsigned b) {
        if (a == b) throw_js("Cannot add a self-loop");
        gr.add_edge(a, b);
    }
    void del_edge(unsigned a, unsigned b) {
        if (a == b) return;
        gr.del_edge(a, b);
    }
    void toggle_edge(unsigned a, unsigned b) {
        if (a == b) throw_js("Cannot toggle a self-loop");
        gr.toggle_edge(a, b);
    }

    // Sorted neighbor lists, so output does not depend on hash-set order.
    val adjacency_list() const {
        val out = val::array();
        for (size_t i = 0; i < gr.vertices.size(); i++) {
            std::vector<unsigned> nb(gr.vertices[i].neighbors.begin(),
                                     gr.vertices[i].neighbors.end());
            std::sort(nb.begin(), nb.end());
            out.set(i, to_js_array(nb));
        }
        return out;
    }

    val vop_list() const { return to_js_array(gr.vop_list()); }
    val stabilizer_list() const { return to_js_array(gr.stabilizer_list()); }
    val canonical_stabilizers() const { return to_js_array(gr.canonical_stabilizers()); }

    // Reduced and canonical forms (arXiv:2109.10210, Section III). The state
    // does not change; reduced_form() and canonical_form() return new
    // registers, to delete().
    void reduce() { gr.reduce(); }
    void canonicalize() { gr.canonicalize(); }
    bool is_reduced() const { return gr.is_reduced(); }
    bool is_canonical() const { return gr.is_canonical(); }
    Register *reduced_form() const {
        Register *out = new Register(gr);
        out->gr.reduce();
        return out;
    }
    Register *canonical_form() const {
        Register *out = new Register(gr);
        out->gr.canonicalize();
        return out;
    }
};


// C++ exceptions from the circuit code become JavaScript Errors.
template <typename F> auto js_errors(F f) -> decltype(f()) {
    try {
        return f();
    } catch (const std::exception &e) {
        throw_js(e.what());
    }
}

val bits_to_js(const std::vector<uint8_t> &v, size_t begin, size_t count) {
    val arr = val::array();
    for (size_t i = 0; i < count; i++) arr.set(i, (int)v[begin + i]);
    return arr;
}

val rows_to_js(const std::vector<uint8_t> &v, uint64_t rows, uint64_t cols) {
    val out = val::array();
    for (uint64_t r = 0; r < rows; r++) out.set(r, bits_to_js(v, r * cols, cols));
    return out;
}

uint64_t js_seed(double seed) {
    if (!(seed >= 0) || seed != std::floor(seed) || seed > 9007199254740991.0) {
        throw_js("seed must be a non-negative integer");
    }
    return (uint64_t)seed;
}

// A number is a qubit; a string holds target text such as "!3", "X0*X1" or "rec[-1]".
void js_targets(std::vector<graphsim::GateTarget> &out, const val &t) {
    if (t.isNumber()) {
        double q = t.as<double>();
        if (!(q >= 0) || q != std::floor(q)) throw_js("Qubit targets must be non-negative integers");
        out.push_back(graphsim::GateTarget::qubit((uint64_t)q));
    } else if (t.isString()) {
        auto parsed = js_errors([&] { return graphsim::GateTarget::parse_all(t.as<std::string>()); });
        out.insert(out.end(), parsed.begin(), parsed.end());
    } else {
        throw_js("Targets must be numbers or strings such as '!3', 'X0*X1' or 'rec[-1]'");
    }
}

struct ShotResultJS {
    graphsim::ShotResult shot;
    val measurements() const { return bits_to_js(shot.measurements, 0, shot.measurements.size()); }
    val detectors() const { return bits_to_js(shot.detectors, 0, shot.detectors.size()); }
    val observables() const { return bits_to_js(shot.observables, 0, shot.observables.size()); }
    Register *reg() const { return new Register(shot.final_register); }
    val erased() const { return bits_to_js(shot.erased, 0, shot.erased.size()); }
    val flipped() const { return bits_to_js(shot.flipped, 0, shot.flipped.size()); }
    val lost() const { return bits_to_js(shot.lost, 0, shot.lost.size()); }
    std::string frame() const { return shot.frame; }
    val errors() const {
        val out = val::array();
        for (size_t i = 0; i < shot.errors.size(); i++) {
            const graphsim::NoiseEvent &e = shot.errors[i];
            val ev = val::object();
            ev.set("gate", e.gate);
            ev.set("instruction", (double)e.instruction);
            val qs = val::array();
            for (size_t k = 0; k < e.qubits.size(); k++) qs.set(k, (double)e.qubits[k]);
            ev.set("qubits", qs);
            ev.set("paulis", e.paulis);
            ev.set("measurement", e.measurement < 0 ? val::null() : val((double)e.measurement));
            out.set(i, ev);
        }
        return out;
    }
};

struct MeasurementSamplerJS {
    graphsim::MeasurementSampler sampler;
    val sample(double shots) {
        uint64_t n = js_seed(shots);
        return rows_to_js(sampler.sample(n), n, sampler.num_measurements());
    }
};

struct DetectorSamplerJS {
    graphsim::DetectorSampler sampler;
    val sample_with(double shots, const val &options) {
        uint64_t n = js_seed(shots);
        bool append = false, separate = false;
        if (!options.isUndefined() && !options.isNull()) {
            append = options["append_observables"].isTrue();
            separate = options["separate_observables"].isTrue();
        }
        if (append && separate) throw_js("Pass at most one of append_observables and separate_observables");
        std::vector<uint8_t> det, obs;
        sampler.sample(n, det, obs);
        uint64_t nd = sampler.num_detectors(), no = sampler.num_observables();
        if (separate) {
            val out = val::array();
            out.set(0, rows_to_js(det, n, nd));
            out.set(1, rows_to_js(obs, n, no));
            return out;
        }
        if (append) {
            val out = val::array();
            for (uint64_t r = 0; r < n; r++) {
                val row = bits_to_js(det, r * nd, nd);
                for (uint64_t k = 0; k < no; k++) row.call<void>("push", (int)obs[r * no + k]);
                out.set(r, row);
            }
            return out;
        }
        return rows_to_js(det, n, nd);
    }
    val sample(double shots) { return sample_with(shots, val::undefined()); }
};

struct CircuitJS {
    graphsim::Circuit c;

    CircuitJS() = default;
    explicit CircuitJS(const std::string &text) : c(js_errors([&] { return graphsim::Circuit(text); })) {}

    void append_from_stim_program_text(const std::string &text) {
        js_errors([&] { c.append_from_text(text); });
    }
    void append_with(const std::string &name, const val &targets, const val &args) {
        std::vector<graphsim::GateTarget> ts;
        if (targets.isArray()) {
            unsigned len = targets["length"].as<unsigned>();
            for (unsigned i = 0; i < len; i++) js_targets(ts, targets[i]);
        } else if (!targets.isUndefined()) {
            js_targets(ts, targets);
        }
        std::vector<double> as;
        if (args.isArray()) {
            unsigned len = args["length"].as<unsigned>();
            for (unsigned i = 0; i < len; i++) as.push_back(args[i].as<double>());
        } else if (args.isNumber()) {
            as.push_back(args.as<double>());
        }
        js_errors([&] { c.append(name, ts, as); });
    }
    void append2(const std::string &name, const val &targets) { append_with(name, targets, val::undefined()); }
    CircuitJS *copy() const { return new CircuitJS(*this); }
    bool equals(const CircuitJS &o) const { return c == o.c; }

    std::string str() const { return c.str(); }
    double num_qubits() const { return (double)c.num_qubits(); }
    double num_measurements() const { return (double)c.num_measurements(); }
    double num_detectors() const { return (double)c.num_detectors(); }
    double num_observables() const { return (double)c.num_observables(); }

    ShotResultJS *simulate_shot_seeded(double seed) const {
        uint64_t s = js_seed(seed);
        return js_errors([&] { return new ShotResultJS{c.simulate_shot(s)}; });
    }
    ShotResultJS *simulate_shot() const {
        return js_errors([&] { return new ShotResultJS{c.simulate_shot(graphsim::random_seed())}; });
    }
    MeasurementSamplerJS *compile_sampler_seeded(double seed) const {
        return new MeasurementSamplerJS{graphsim::MeasurementSampler(c, js_seed(seed))};
    }
    MeasurementSamplerJS *compile_sampler() const {
        return new MeasurementSamplerJS{graphsim::MeasurementSampler(c, graphsim::random_seed())};
    }
    DetectorSamplerJS *compile_detector_sampler_seeded(double seed) const {
        uint64_t s = js_seed(seed);
        return js_errors([&] { return new DetectorSamplerJS{graphsim::DetectorSampler(c, s)}; });
    }
    DetectorSamplerJS *compile_detector_sampler() const {
        return js_errors([&] { return new DetectorSamplerJS{graphsim::DetectorSampler(c, graphsim::random_seed())}; });
    }
};

struct GraphCodeJS {
    graphsim::GraphCode code;

    static graphsim::GraphCode make(const Register &reg, const val &inputs) {
        if (!inputs.isArray()) throw_js("inputs must be an array of vertex indices");
        std::vector<VertexIndex> ins;
        unsigned len = inputs["length"].as<unsigned>();
        for (unsigned i = 0; i < len; i++) {
            double v = inputs[i].as<double>();
            if (!(v >= 0) || v != std::floor(v)) throw_js("inputs must be non-negative integers");
            ins.push_back((VertexIndex)v);
        }
        return js_errors([&] { return graphsim::GraphCode(reg.gr, ins); });
    }
    GraphCodeJS(const Register &reg, const val &inputs) : code(make(reg, inputs)) {}

    static std::optional<size_t> max_weight(const val &w) {
        if (w.isUndefined() || w.isNull()) return std::nullopt;
        return (size_t)js_seed(w.as<double>());
    }
    double n() const { return (double)code.n(); }
    double k() const { return (double)code.k(); }
    val inputs() const { return to_js_array(std::vector<double>(code.inputs().begin(), code.inputs().end())); }
    val qubits() const { return to_js_array(std::vector<double>(code.qubits().begin(), code.qubits().end())); }
    val stabilizers() const { return to_js_array(code.stabilizers()); }
    val logical_x() const { return to_js_array(code.logical_x()); }
    val logical_z() const { return to_js_array(code.logical_z()); }
    val distance_with(const val &w) const {
        auto d = code.distance(max_weight(w));
        return d ? val((double)*d) : val::null();
    }
    val distance() const { return distance_with(val::undefined()); }
    val min_weight_logical_with(const val &w) const {
        auto p = code.min_weight_logical(max_weight(w));
        return p ? val(*p) : val::null();
    }
    val canonical_logicals() const {
        auto [x, z] = code.canonical_logicals();
        val out = val::array();
        out.set(0, to_js_array(x));
        out.set(1, to_js_array(z));
        return out;
    }
    val min_weight_logical() const { return min_weight_logical_with(val::undefined()); }
    CircuitJS *encoder_circuit() const {
        CircuitJS *out = new CircuitJS();
        out->c = code.encoder_circuit();
        return out;
    }
    Register *reg() const { return new Register(code.graph_register()); }
};

val supported_gates_js() { return to_js_array(graphsim::supported_gate_names()); }

} // namespace

EMSCRIPTEN_BINDINGS(graphsim) {
    emscripten::class_<Register>("GraphRegister")
        .constructor<unsigned>()
        .constructor<unsigned, double>()
        .function("num_qubits", &Register::num_qubits)
        .function("copy", &Register::copy, emscripten::allow_raw_pointers())
        .function("merge", &Register::merge, emscripten::allow_raw_pointers())
        .function("H", &Register::H)
        .function("S", &Register::S)
        .function("X", &Register::X)
        .function("Z", &Register::Z)
        .function("I", &Register::I)
        .function("CZ", &Register::CZ)
        .function("CX", &Register::CX)
        .property("fast_cphase", &Register::get_fast_cphase, &Register::set_fast_cphase)
        .function("VOP", &Register::vop_name)
        .function("VOP_index", &Register::vop_int)
        .function("measure", &Register::measure)
        .function("invert_neighborhood", &Register::invert_neighborhood)
        .function("local_complementation", &Register::local_complementation)
        .function("add_edge", &Register::add_edge)
        .function("del_edge", &Register::del_edge)
        .function("toggle_edge", &Register::toggle_edge)
        .function("adjacency_list", &Register::adjacency_list)
        .function("vop_list", &Register::vop_list)
        .function("stabilizer_list", &Register::stabilizer_list)
        .function("canonical_stabilizers", &Register::canonical_stabilizers)
        .function("reduce", &Register::reduce)
        .function("canonicalize", &Register::canonicalize)
        .function("is_reduced", &Register::is_reduced)
        .function("is_canonical", &Register::is_canonical)
        .function("reduced_form", &Register::reduced_form, emscripten::allow_raw_pointers())
        .function("canonical_form", &Register::canonical_form, emscripten::allow_raw_pointers());

    emscripten::function("supported_gates", &supported_gates_js);
    emscripten::function("set_default_fast_cphase", &GraphRegister::set_default_fast_cphase);
    emscripten::function("default_fast_cphase", &GraphRegister::default_fast_cphase);

    emscripten::class_<ShotResultJS>("ShotResult")
        .property("measurements", &ShotResultJS::measurements)
        .property("detectors", &ShotResultJS::detectors)
        .property("observables", &ShotResultJS::observables)
        .property("erased", &ShotResultJS::erased)
        .property("errors", &ShotResultJS::errors)
        .property("flipped", &ShotResultJS::flipped)
        .property("lost", &ShotResultJS::lost)
        .property("frame", &ShotResultJS::frame)
        .function("register", &ShotResultJS::reg, emscripten::allow_raw_pointers());

    emscripten::class_<MeasurementSamplerJS>("CompiledMeasurementSampler")
        .function("sample", &MeasurementSamplerJS::sample);

    emscripten::class_<DetectorSamplerJS>("CompiledDetectorSampler")
        .function("sample", &DetectorSamplerJS::sample)
        .function("sample", &DetectorSamplerJS::sample_with);

    emscripten::class_<CircuitJS>("Circuit")
        .constructor<>()
        .constructor<const std::string &>()
        .function("append_from_stim_program_text", &CircuitJS::append_from_stim_program_text)
        .function("append", &CircuitJS::append2)
        .function("append", &CircuitJS::append_with)
        .function("copy", &CircuitJS::copy, emscripten::allow_raw_pointers())
        .function("equals", &CircuitJS::equals)
        .function("str", &CircuitJS::str)
        .function("toString", &CircuitJS::str)
        .function("num_qubits", &CircuitJS::num_qubits)
        .function("num_measurements", &CircuitJS::num_measurements)
        .function("num_detectors", &CircuitJS::num_detectors)
        .function("num_observables", &CircuitJS::num_observables)
        .function("simulate_shot", &CircuitJS::simulate_shot, emscripten::allow_raw_pointers())
        .function("simulate_shot", &CircuitJS::simulate_shot_seeded, emscripten::allow_raw_pointers())
        .function("compile_sampler", &CircuitJS::compile_sampler, emscripten::allow_raw_pointers())
        .function("compile_sampler", &CircuitJS::compile_sampler_seeded, emscripten::allow_raw_pointers())
        .function("compile_detector_sampler", &CircuitJS::compile_detector_sampler, emscripten::allow_raw_pointers())
        .function("compile_detector_sampler", &CircuitJS::compile_detector_sampler_seeded,
                  emscripten::allow_raw_pointers());

    emscripten::class_<GraphCodeJS>("GraphCode")
        .constructor<const Register &, const val &>()
        .function("n", &GraphCodeJS::n)
        .function("k", &GraphCodeJS::k)
        .function("inputs", &GraphCodeJS::inputs)
        .function("qubits", &GraphCodeJS::qubits)
        .function("register", &GraphCodeJS::reg, emscripten::allow_raw_pointers())
        .function("stabilizers", &GraphCodeJS::stabilizers)
        .function("logical_x", &GraphCodeJS::logical_x)
        .function("logical_z", &GraphCodeJS::logical_z)
        .function("canonical_logicals", &GraphCodeJS::canonical_logicals)
        .function("distance", &GraphCodeJS::distance)
        .function("distance", &GraphCodeJS::distance_with)
        .function("min_weight_logical", &GraphCodeJS::min_weight_logical)
        .function("min_weight_logical", &GraphCodeJS::min_weight_logical_with)
        .function("encoder_circuit", &GraphCodeJS::encoder_circuit, emscripten::allow_raw_pointers());
}
