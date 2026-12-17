// Emscripten (embind) bindings for GraphSim, for use from JavaScript.
//
// Method names match the Python (pybind11) bindings in bindings.cpp, so the
// same calls work in both languages. Differences, because JavaScript has no
// overloading: VOP takes a name such as "YC", and VOP_index an integer 0..23.
// copy() returns an independent register; free registers with delete().
//
// Built by wasm/build.sh. GPL-2.0-or-later, like the rest of GraphSim.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <string>
#include <vector>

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
};

} // namespace

EMSCRIPTEN_BINDINGS(graphsim) {
    emscripten::class_<Register>("GraphRegister")
        .constructor<unsigned>()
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
        .function("stabilizer_list", &Register::stabilizer_list);
}
