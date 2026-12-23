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
// delete(); n, k, inputs and qubits are methods. GraphCode.from_edges(edges,
// input, numVertices) and GraphCode.from_circuit(circuit, input, seed) build
// [[n, 1, d]] codes, edges given as [[a, b], ...].
//
// GraphRegister.lc_equivalent(other) and lc_operation(other) test local
// Clifford equivalence (labels kept); lc_operation returns one VOP name per
// qubit, to apply with VOP(v, name), or null. lc_sequence(other) returns the
// vertices of local complementations that turn this graph into other's, or null.
//
// SplitDecomposition mirrors graphsim.SplitDecomposition, from
// GraphRegister.split_decomposition(method), the method optional; delete() it.
// num_qubits, nodes, marker_pairs, splits, is_prime and is_distance_hereditary
// are methods, and recompose() returns a new register. A node is a plain object
// {kind, vertices, center, edges}, with center null unless it is a star.
//
// LossDecoder mirrors graphsim.LossDecoder with method "greedy" only (the
// tree-walking methods and calls, enumerate, optimal, success_probability,
// success_polynomial, outcome_counts and break_even_loss, are left out: their
// cost is exponential; so are logical_operators and strategies, which only
// enumerate lists). new LossDecoder(code, basis, logical, transmission),
// the last two optional. decode(outcomes) and sample(...) return plain objects
// {finished, success, next: {qubit, basis} | null, measured: [{qubit, basis}],
// lost, logical_operator, strategy}; sample_shots returns a Uint8Array, and
// sample_shot(transmission, seed, i) replays shot i of it (the 64-bit shot
// seed stays inside, as JavaScript numbers cannot hold it).
//
// Built by wasm/build.sh. GPL-2.0-or-later, like the rest of GraphSim.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "circuit/circuit.h"
#include "adaptive/graphcode.h"
#include "core/graphsim.h"
#include "core/loccliff.h"
#include "core/split_decomposition.h"
#include "adaptive/loss_decoder.h"
#include "core/stabilizer.h"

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

// Pairs of vertices, as [[a, b], ...].
val pairs_to_js(const std::vector<std::pair<VertexIndex, VertexIndex>> &pairs) {
    val arr = val::array();
    for (size_t i = 0; i < pairs.size(); i++) {
        val pair = val::array();
        pair.set(0, unsigned(pairs[i].first));
        pair.set(1, unsigned(pairs[i].second));
        arr.set(i, pair);
    }
    return arr;
}

struct SplitDecompositionJS;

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
    void S_DAG(unsigned v) { gr.phaserot_dag(v); }
    void X(unsigned v) { gr.bitflip(v); }
    void Y(unsigned v) { gr.pauli_y(v); }
    void Z(unsigned v) { gr.phaseflip(v); }
    void SQRT_X(unsigned v) { gr.sqrt_x(v); }
    void SQRT_X_DAG(unsigned v) { gr.sqrt_x_dag(v); }
    void SQRT_Y(unsigned v) { gr.sqrt_y(v); }
    void SQRT_Y_DAG(unsigned v) { gr.sqrt_y_dag(v); }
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

    void lc_rewrite(unsigned v) {
        check_vertex(gr, v);
        gr.lc_rewrite(v);
    }
    void local_complement(unsigned v) {
        check_vertex(gr, v);
        gr.local_complement(v);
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
    bool is_reduced() const { return gr.is_reduced(); }
    bool is_canonical() const { return gr.is_canonical(); }
    Register *reduced_form() const {
        Register *out = new Register(gr.reduced_form());
        return out;
    }
    Register *canonical_form() const {
        Register *out = new Register(gr.canonical_form());
        return out;
    }

    // Local Clifford equivalence (Bouchet / Van den Nest), labels kept.
    bool lc_equivalent(const Register &other) const { return gr.lc_equivalent(other.gr); }
    val lc_operation(const Register &other) const {
        auto ops = gr.lc_operation(other.gr);
        if (!ops) return val::null();
        val out = val::array();
        for (size_t i = 0; i < ops->size(); i++) out.set(i, (*ops)[i].get_name());
        return out;
    }
    val lc_sequence(const Register &other) const {
        auto seq = gr.lc_sequence(other.gr);
        if (!seq) return val::null();
        val out = val::array();
        for (size_t i = 0; i < seq->size(); i++) out.set(i, unsigned((*seq)[i]));
        return out;
    }

    SplitDecompositionJS *split_decomposition() const { return split_decomposition_by("incremental"); }
    SplitDecompositionJS *split_decomposition_by(const std::string &method) const;
};

const char *kind_name(SplitKind kind) {
    switch (kind) {
        case SplitKind::single: return "single";
        case SplitKind::clique: return "clique";
        case SplitKind::star: return "star";
        case SplitKind::prime: break;
    }
    return "prime";
}

struct SplitDecompositionJS {
    SplitDecomposition d;

    unsigned num_qubits() const { return d.num_qubits; }
    val nodes() const {
        val out = val::array();
        for (size_t i = 0; i < d.nodes.size(); i++) {
            const SplitNode &node = d.nodes[i];
            val o = val::object();
            o.set("kind", std::string(kind_name(node.kind)));
            o.set("vertices", to_js_array(std::vector<double>(node.vertices.begin(), node.vertices.end())));
            o.set("center", node.center ? val(unsigned(*node.center)) : val::null());
            o.set("edges", pairs_to_js(node.edges()));
            out.set(i, o);
        }
        return out;
    }
    val marker_pairs() const { return pairs_to_js(d.marker_pairs); }
    val splits() const {
        const auto splits = d.splits();
        val out = val::array();
        for (size_t i = 0; i < splits.size(); i++) {
            out.set(i, to_js_array(std::vector<double>(splits[i].begin(), splits[i].end())));
        }
        return out;
    }
    bool is_prime() const { return d.is_prime(); }
    bool is_distance_hereditary() const { return d.is_distance_hereditary(); }
    Register *recompose() const { return new Register(d.recompose()); }
};

SplitDecompositionJS *Register::split_decomposition_by(const std::string &method) const {
    if (method != "incremental" && method != "edge_tests") {
        throw_js("method must be 'incremental' or 'edge_tests'");
    }
    return new SplitDecompositionJS{
        ::split_decomposition(gr, method == "incremental" ? SplitMethod::incremental : SplitMethod::edge_tests)};
}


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

std::vector<VertexIndex> js_vertices(const val &a, const char *what) {
    if (!a.isArray()) throw_js(std::string(what) + " must be an array of vertex indices");
    std::vector<VertexIndex> out;
    unsigned len = a["length"].as<unsigned>();
    for (unsigned i = 0; i < len; i++) {
        double v = a[i].as<double>();
        if (!(v >= 0) || v != std::floor(v)) throw_js(std::string(what) + " must be non-negative integers");
        out.push_back((VertexIndex)v);
    }
    return out;
}

VertexIndex js_vertex(double v, const char *what) {
    if (!(v >= 0) || v != std::floor(v)) throw_js(std::string(what) + " must be a non-negative integer");
    return (VertexIndex)v;
}

struct GraphCodeJS {
    graphsim::GraphCode code;

    static graphsim::GraphCode make(const Register &reg, const val &inputs) {
        std::vector<VertexIndex> ins = js_vertices(inputs, "inputs");
        return js_errors([&] { return graphsim::GraphCode(reg.gr, ins); });
    }
    GraphCodeJS(const Register &reg, const val &inputs) : code(make(reg, inputs)) {}
    explicit GraphCodeJS(graphsim::GraphCode c) : code(std::move(c)) {}

    static GraphCodeJS *from_edges_with(const val &edges, double input, const val &num_vertices) {
        if (!edges.isArray()) throw_js("edges must be an array of [a, b] pairs");
        std::vector<std::pair<VertexIndex, VertexIndex>> es;
        unsigned len = edges["length"].as<unsigned>();
        for (unsigned i = 0; i < len; i++) {
            std::vector<VertexIndex> e = js_vertices(edges[i], "each edge");
            if (e.size() != 2) throw_js("each edge must be a pair [a, b]");
            es.push_back({e[0], e[1]});
        }
        std::optional<size_t> n;
        if (!num_vertices.isUndefined() && !num_vertices.isNull()) n = (size_t)js_seed(num_vertices.as<double>());
        VertexIndex in = js_vertex(input, "input");
        return js_errors([&] { return new GraphCodeJS(graphsim::GraphCode::from_edges(es, in, n)); });
    }
    static GraphCodeJS *from_edges(const val &edges, double input) {
        return from_edges_with(edges, input, val::undefined());
    }
    static GraphCodeJS *from_circuit_seeded(const CircuitJS &circuit, double input, double seed) {
        VertexIndex in = js_vertex(input, "input");
        uint64_t s = js_seed(seed);
        return js_errors([&] { return new GraphCodeJS(graphsim::GraphCode::from_circuit(circuit.c, in, s)); });
    }
    static GraphCodeJS *from_circuit(const CircuitJS &circuit, double input) {
        return from_circuit_seeded(circuit, input, 0);
    }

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

val action_to_js(const graphsim::LossAction &a) {
    val o = val::object();
    o.set("qubit", (double)a.qubit);
    o.set("basis", a.basis);
    return o;
}

val decoding_to_js(const graphsim::LossDecoder &d, const graphsim::LossDecoder::State &s) {
    const std::optional<graphsim::LossAction> next = d.next_action(s);
    const bool success = s.success();
    val o = val::object();
    o.set("finished", !next);
    o.set("success", next ? val::null() : val(success));
    o.set("next", next ? action_to_js(*next) : val::null());
    val measured = val::array();
    const std::vector<graphsim::LossAction> made = s.measured();
    for (size_t i = 0; i < made.size(); i++) measured.set(i, action_to_js(made[i]));
    o.set("measured", measured);
    const std::vector<VertexIndex> lost = s.lost();
    o.set("lost", to_js_array(std::vector<double>(lost.begin(), lost.end())));
    const std::optional<std::string> op = s.logical_operator();
    o.set("logical_operator", op ? val(*op) : val::null());
    if (const std::optional<graphsim::LossStrategy> strategy = s.strategy()) {
        val st = val::object();
        st.set("target", (double)strategy->target);
        val pattern = val::array();
        for (size_t i = 0; i < strategy->pattern.size(); i++) {
            val q = val::array();
            q.set(0, (double)strategy->pattern[i].first);
            q.set(1, std::string(1, strategy->pattern[i].second));
            pattern.set(i, q);
        }
        st.set("pattern", pattern);
        val checks = val::array();
        checks.set(0, strategy->checks.first);
        checks.set(1, strategy->checks.second);
        st.set("checks", checks);
        o.set("strategy", st);
    } else {
        o.set("strategy", val::null());
    }
    return o;
}

std::vector<bool> js_bools(const val &a, const char *what) {
    std::vector<bool> out;
    if (a.isUndefined() || a.isNull()) return out;
    if (!a.isArray()) throw_js(std::string(what) + " must be an array of booleans");
    unsigned len = a["length"].as<unsigned>();
    for (unsigned i = 0; i < len; i++) out.push_back(a[i].as<bool>());
    return out;
}

// A number (every code qubit) or an array (one per code qubit, in the order of code.qubits()).
std::vector<double> js_transmission(const val &t, size_t n) {
    std::vector<double> out;
    if (t.isNumber()) {
        out.assign(n, t.as<double>());
    } else if (t.isArray()) {
        unsigned len = t["length"].as<unsigned>();
        for (unsigned i = 0; i < len; i++) out.push_back(t[i].as<double>());
    } else {
        throw_js("transmission must be a number or an array with one number per code qubit");
    }
    if (out.size() != n) throw_js("transmission needs one number per code qubit");
    for (double p : out) {
        if (!(p >= 0 && p <= 1)) throw_js("transmission must be in [0, 1]");
    }
    return out;
}

struct LossDecoderJS {
    graphsim::LossDecoder d;

    static graphsim::LossDecoder make(const GraphCodeJS &code, const std::string &basis, const val &logical,
                                      const val &transmission) {
        size_t lg = 0;
        if (!logical.isUndefined() && !logical.isNull()) lg = (size_t)js_seed(logical.as<double>());
        std::vector<double> tr;
        if (!transmission.isUndefined() && !transmission.isNull()) tr = js_transmission(transmission, code.code.n());
        return js_errors([&] { return graphsim::LossDecoder(code.code, basis, lg, tr, "greedy"); });
    }
    LossDecoderJS(const GraphCodeJS &code, const std::string &basis)
        : d(make(code, basis, val::undefined(), val::undefined())) {}
    LossDecoderJS(const GraphCodeJS &code, const std::string &basis, const val &logical)
        : d(make(code, basis, logical, val::undefined())) {}
    LossDecoderJS(const GraphCodeJS &code, const std::string &basis, const val &logical, const val &transmission)
        : d(make(code, basis, logical, transmission)) {}

    std::string basis() const { return d.basis(); }
    double logical() const { return (double)d.logical(); }
    std::string method() const { return d.method(); }
    std::string policy() const { return d.policy(); }
    val transmission() const {
        if (d.transmission().empty()) return val::null();
        return to_js_array(d.transmission());
    }
    val decode(const val &outcomes) const {
        std::vector<bool> o = js_bools(outcomes, "outcomes");
        return js_errors([&] { return decoding_to_js(d, d.decode(o)); });
    }
    val decode_start() const { return decode(val::undefined()); }
    /* Pauli bases, after a successful decoding: the logical value as a bit (0
    for +1), from the decoding's outcomes and the result bit of each successful
    measurement, in order. */
    int logical_outcome(const val &outcomes, const val &results) const {
        std::vector<bool> o = js_bools(outcomes, "outcomes");
        if (!results.isArray()) throw_js("results must be an array of bits");
        std::vector<int> r;
        unsigned len = results["length"].as<unsigned>();
        for (unsigned i = 0; i < len; i++) r.push_back(results[i].as<int>());
        return js_errors([&] {
            const graphsim::LossDecoder::State s = d.decode(o);
            if (!d.is_pauli() || !s.success())
                throw std::invalid_argument("logical_outcome needs a finished, successful Pauli decoding");
            return s.logical_outcome(r);
        });
    }
    val sample(const val &transmission, double seed) const {
        std::vector<double> tr = js_transmission(transmission, d.code().n());
        uint64_t s = js_seed(seed);
        return js_errors([&] { return decoding_to_js(d, d.sample(tr, s)); });
    }
    val sample_shots_from(const val &transmission, double shots, double seed, double first_shot) const {
        std::vector<double> tr = js_transmission(transmission, d.code().n());
        uint64_t n = js_seed(shots), s = js_seed(seed), first = js_seed(first_shot);
        std::vector<uint8_t> out = js_errors([&] { return d.sample_shots(tr, n, s, first); });
        val arr = val::global("Uint8Array").new_(out.size());
        arr.call<void>("set", val(emscripten::typed_memory_view(out.size(), out.data())));
        return arr;
    }
    val sample_shots(const val &transmission, double shots, double seed) const {
        return sample_shots_from(transmission, shots, seed, 0);
    }
    /* Shot `shot` of sample_shots(transmission, ..., seed), replayed as a
    decoding: sample(transmission, shot_seed(seed, shot)). The shot seed is a
    64-bit number that JavaScript cannot hold, so it stays in here. */
    val sample_shot(const val &transmission, double seed, double shot) const {
        std::vector<double> tr = js_transmission(transmission, d.code().n());
        uint64_t s = graphsim::LossDecoder::shot_seed(js_seed(seed), js_seed(shot));
        return js_errors([&] { return decoding_to_js(d, d.sample(tr, s)); });
    }
    val loss_distance_with(const val &max_losses) const {
        std::optional<size_t> m;
        if (!max_losses.isUndefined() && !max_losses.isNull()) m = (size_t)js_seed(max_losses.as<double>());
        auto r = js_errors([&] { return d.loss_distance(m); });
        return r ? val((double)*r) : val::null();
    }
    val loss_distance() const { return loss_distance_with(val::undefined()); }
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
        .function("S_DAG", &Register::S_DAG)
        .function("X", &Register::X)
        .function("Y", &Register::Y)
        .function("Z", &Register::Z)
        .function("SQRT_X", &Register::SQRT_X)
        .function("SQRT_X_DAG", &Register::SQRT_X_DAG)
        .function("SQRT_Y", &Register::SQRT_Y)
        .function("SQRT_Y_DAG", &Register::SQRT_Y_DAG)
        .function("I", &Register::I)
        .function("CZ", &Register::CZ)
        .function("CX", &Register::CX)
        .property("fast_cphase", &Register::get_fast_cphase, &Register::set_fast_cphase)
        .function("VOP", &Register::vop_name)
        .function("VOP_index", &Register::vop_int)
        .function("measure", &Register::measure)
        .function("lc_rewrite", &Register::lc_rewrite)
        .function("local_complement", &Register::local_complement)
        .function("add_edge", &Register::add_edge)
        .function("del_edge", &Register::del_edge)
        .function("toggle_edge", &Register::toggle_edge)
        .function("adjacency_list", &Register::adjacency_list)
        .function("vop_list", &Register::vop_list)
        .function("stabilizer_list", &Register::stabilizer_list)
        .function("canonical_stabilizers", &Register::canonical_stabilizers)
        .function("is_reduced", &Register::is_reduced)
        .function("is_canonical", &Register::is_canonical)
        .function("reduced_form", &Register::reduced_form, emscripten::allow_raw_pointers())
        .function("canonical_form", &Register::canonical_form, emscripten::allow_raw_pointers())
        .function("lc_equivalent", &Register::lc_equivalent)
        .function("lc_operation", &Register::lc_operation)
        .function("lc_sequence", &Register::lc_sequence)
        .function("split_decomposition", &Register::split_decomposition, emscripten::allow_raw_pointers())
        .function("split_decomposition", &Register::split_decomposition_by, emscripten::allow_raw_pointers());

    emscripten::class_<SplitDecompositionJS>("SplitDecomposition")
        .function("num_qubits", &SplitDecompositionJS::num_qubits)
        .function("nodes", &SplitDecompositionJS::nodes)
        .function("marker_pairs", &SplitDecompositionJS::marker_pairs)
        .function("splits", &SplitDecompositionJS::splits)
        .function("is_prime", &SplitDecompositionJS::is_prime)
        .function("is_distance_hereditary", &SplitDecompositionJS::is_distance_hereditary)
        .function("recompose", &SplitDecompositionJS::recompose, emscripten::allow_raw_pointers());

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
        .class_function("from_edges", &GraphCodeJS::from_edges, emscripten::allow_raw_pointers())
        .class_function("from_edges", &GraphCodeJS::from_edges_with, emscripten::allow_raw_pointers())
        .class_function("from_circuit", &GraphCodeJS::from_circuit, emscripten::allow_raw_pointers())
        .class_function("from_circuit", &GraphCodeJS::from_circuit_seeded, emscripten::allow_raw_pointers())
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

    emscripten::class_<LossDecoderJS>("LossDecoder")
        .constructor<const GraphCodeJS &, const std::string &>()
        .constructor<const GraphCodeJS &, const std::string &, const val &>()
        .constructor<const GraphCodeJS &, const std::string &, const val &, const val &>()
        .function("basis", &LossDecoderJS::basis)
        .function("logical", &LossDecoderJS::logical)
        .function("method", &LossDecoderJS::method)
        .function("policy", &LossDecoderJS::policy)
        .function("transmission", &LossDecoderJS::transmission)
        .function("decode", &LossDecoderJS::decode_start)
        .function("decode", &LossDecoderJS::decode)
        .function("logical_outcome", &LossDecoderJS::logical_outcome)
        .function("sample", &LossDecoderJS::sample)
        .function("sample_shot", &LossDecoderJS::sample_shot)
        .function("sample_shots", &LossDecoderJS::sample_shots)
        .function("sample_shots", &LossDecoderJS::sample_shots_from)
        .function("loss_distance", &LossDecoderJS::loss_distance)
        .function("loss_distance", &LossDecoderJS::loss_distance_with);
}
