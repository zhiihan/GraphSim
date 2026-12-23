#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <atomic>
#include <optional>
#include <sstream>

#include "core/graphsim.h"
#include "core/loccliff.h"
#include "core/split_decomposition.h"
#include "core/stabilizer.h"

namespace py = pybind11;

namespace {

//! A LocCliffOp from its index, checked: the tables hold 24 operators.
LocCliffOp checked_op(unsigned short op) {
    if (op >= num_LocCliffOps) throw py::value_error("A local Clifford index must be in range(24), got " + std::to_string(op) + ".");
    return LocCliffOp(op);
}

//! Throws unless op is a Pauli (I, X, Y or Z).
void require_pauli(const LocCliffOp &op, const char *what) {
    if (op.op > lco_Z.op) {
        throw py::value_error(std::string(what) + " must be a Pauli (I, X, Y or Z), got " + op.get_name() + ".");
    }
}

const char *kind_name(SplitKind kind) {
    switch (kind) {
        case SplitKind::single: return "single";
        case SplitKind::clique: return "clique";
        case SplitKind::star: return "star";
        case SplitKind::prime: break;
    }
    return "prime";
}

SplitMethod split_method(const std::string &name) {
    if (name == "incremental") return SplitMethod::incremental;
    if (name == "edge_tests") return SplitMethod::edge_tests;
    throw py::value_error("method must be 'incremental' or 'edge_tests', got '" + name + "'.");
}

//! What repr(GraphRegister) shows.
enum class ReprMode { vop, stabilizer, zx };
std::atomic<ReprMode> repr_mode(ReprMode::vop);

//! A register's graph and vertex operators, as they were when it was made.
struct VopGraph {
    GraphRegister reg;
};

//! A stabilizer graph read as a ZX diagram.
struct ZxGraph {
    StabilizerGraph graph;
    //! The phase of a spider, in units of pi/2: a loop is 1 and a minus sign 2.
    int phase(size_t v) const { return (graph.negative[v] ? 2 : 0) + (graph.loop[v] ? 1 : 0); }
    const char *spider(size_t v) const { return graph.hollow[v] ? "X" : "Z"; }
};

std::vector<std::unordered_set<unsigned long>> neighbor_sets(const StabilizerGraph &g) {
    std::vector<std::unordered_set<unsigned long>> out;
    for (const auto &nbs : g.neighbors) out.emplace_back(nbs.begin(), nbs.end());
    return out;
}

std::string vop_text(const GraphRegister &gr) {
    std::ostringstream oss;
    oss << "<GraphRegister>" << std::endl;
    oss << "Adjacency List: " << std::endl;
    gr.print_adj_list(oss);
    return oss.str();
}

std::string stabilizer_text(const StabilizerGraph &g) {
    std::ostringstream oss;
    oss << "<GraphRegister>" << std::endl;
    oss << "Stabilizer Graph: " << std::endl;
    g.print(oss);
    return oss.str();
}

std::string zx_text(const ZxGraph &g) {
    // ASCII, so that it prints on every console.
    static const char *phases[] = {"0", "pi/2", "pi", "3pi/2"};
    std::ostringstream oss;
    oss << "<GraphRegister>" << std::endl;
    oss << "ZX Diagram: " << std::endl;
    for (size_t v = 0; v < g.graph.neighbors.size(); v++) {
        oss << "Vertex " << v << ": " << (g.graph.hollow[v] ? "red X" : "green Z") << ", phase " << phases[g.phase(v)] << ", neighbors ";
        for (VertexIndex u : g.graph.neighbors[v]) oss << u << " ";
        oss << std::endl;
    }
    return oss.str();
}

} // namespace

void bind_circuit(py::module_ &m);  // bindings_circuit.cpp
void bind_graphcode(py::module_ &m);  // bindings_graphcode.cpp
void bind_concatenated(py::module_ &m);  // bindings_concatenated.cpp
void bind_fusion(py::module_ &m);  // bindings_fusion.cpp

PYBIND11_MODULE(_core, m) {
    m.doc() = "Pybind11 bindings for GraphSim";

    py::class_<LocCliffOp>(m, "LocCliffOp", "Class representing a Local Clifford Operator.")
        .def(py::init(&checked_op),
            py::arg("op"),
            "Construct by its assigned integer, in range(24).")

        .def(py::init([](unsigned short signsymb, unsigned short permsymb) {
                if (signsymb > 3) throw py::value_error("signsymb must be in range(4).");
                if (permsymb > 5) throw py::value_error("permsymb must be in range(6).");
                return LocCliffOp(signsymb, permsymb);
            }),
            py::arg("signsymb"),
            py::arg("permsymb"),
            R"doc(
            Construct from Pauli and permutation integers.

            Args:
                signsymb (int): A Pauli integer representing "I", "X", "Y" or "Z" in the range [0, 3].
                permsymb (int): A permutation integer in the range [0, 5].
            )doc")

        .def(py::init([](const std::string &s) {
            if (s.size() != 2)
                throw std::runtime_error("Input must be 2 characters");
            
            unsigned short signsymb;
            switch (s[0]) {
                case 'I': signsymb = 0; break;
                case 'X': signsymb = 1; break;
                case 'Y': signsymb = 2; break;
                case 'Z': signsymb = 3; break;
                default:
                    throw std::runtime_error("First character must be I, X, Y, Z");
            }

            unsigned short permsymb;
            switch (s[1]) {
                case 'A': permsymb = 0; break;
                case 'B': permsymb = 1; break;
                case 'C': permsymb = 2; break;
                case 'D': permsymb = 3; break;
                case 'E': permsymb = 4; break;
                case 'F': permsymb = 5; break;
                default:
                    throw std::runtime_error("Second character must be A, B, C, D, E, F");
            }

            return LocCliffOp(signsymb, permsymb);
        }), py::arg("s"), "Construct from string representation (e.g. 'IA').")

        .def("get_name", &LocCliffOp::get_name, "Get the string representation of the operator.")

        .def("conjugate",
            [](const LocCliffOp &self, const LocCliffOp &other) {
                require_pauli(self, "The operator to conjugate");
                LocCliffOp image = self;  // self is left unchanged
                RightPhase rp = image.conjugate(other);
                return py::make_tuple(image, rp.get_name());
            },
            py::arg("other"),
            R"doc(
            Conjugate this Pauli by a local Clifford: ``other * self * other^dagger``.

            Returns ``(image, sign)``: the Pauli it becomes, and ``"+"`` or ``"-"``.
            ``self`` must be a Pauli and is not changed.
            )doc"
        )

        .def("herm_adjoint", &LocCliffOp::herm_adjoint, "Get the Hermitian adjoint of the operator.")

        .def_static("mult_phase",
            [](const LocCliffOp &op1, const LocCliffOp &op2) {
                require_pauli(op1, "op1");
                require_pauli(op2, "op2");
                return LocCliffOp::mult_phase(op1, op2).get_name();
            },
            py::arg("op1"),
            py::arg("op2"),
            R"doc(
            The phase of the product of two Paulis: ``op1 * op2 = phase * (op1 * op2 as a LocCliffOp)``.

            Returns ``"+"``, ``" i"``, ``"-"`` or ``"-i"``. Both operators must be Paulis.
            )doc"
        )

        .def("isXY", &LocCliffOp::isXY, "Check if the operator is X or Y type.")

        .def("is_diagonal", &LocCliffOp::is_diagonal, "Check if the operator is diagonal.")

        .def("get_matrix", [](const LocCliffOp &self) {
            RightMatrix rm = self.get_matrix();

            std::complex<float> scale = rm.sqrt2norm ? 1.0f / std::sqrt(2.0f) : 1.0f;
            py::array_t<std::complex<float>> arr({2,2});

            auto buf = arr.mutable_unchecked<2>();

            // Global phase: e^{-i*pi/4}
            const std::complex<float> global_phase = {1.0f/std::sqrt(2.0f), -1.0f/std::sqrt(2.0f)};

            // Only apply global phase if loc.op == 4 or 7 (See Simon Anders' thesis)
            scale = (self.op == 4 || self.op == 7) ? scale * global_phase : scale;

            for (py::ssize_t i = 0; i < 2; i++) {
                for (py::ssize_t j = 0; j < 2; j++) {
                    float ampl = rm.ampls[i][j] ? 1.0f : 0.0f;
                    std::complex<float> phase_value;

                    switch (rm.phases[i][j].ph & 0x03) {
                        case 0: phase_value = std::complex<float>(1.0f, 0.0f); break;  // 0 -> 1
                        case 1: phase_value = std::complex<float>(0.0f, 1.0f); break;  // 1 -> i
                        case 2: phase_value = std::complex<float>(-1.0f, 0.0f); break; // 2 -> -1
                        case 3: phase_value = std::complex<float>(0.0f, -1.0f); break; // 3 -> -i
                    }

                    buf(i, j) = ampl * phase_value * scale;
                }
            }
            return arr;
        }, "Get the matrix representation of the operator.")

        .def_property("op", [](const LocCliffOp &self) { return self.op; },
            [](LocCliffOp &self, unsigned short op) { self = checked_op(op); },
            "The operator's index, in range(24).")

        .def("__repr__", [](const LocCliffOp &self) {
            return "<LocCliffOp Id: "+ std::to_string(self.op)+" Name: "+ self.get_name() + ">";
        });

    m.attr("lco_X") = py::cast(lco_X);
    m.attr("lco_Y") = py::cast(lco_Y);
    m.attr("lco_Z") = py::cast(lco_Z);
    m.attr("lco_H") = py::cast(lco_H);
    m.attr("lco_S") = py::cast(lco_S);

    m.def("set_default_fast_cphase", &GraphRegister::set_default_fast_cphase, py::arg("on"),
          R"doc(
          Set whether new registers use the :math:`O(d)` CZ rules (GraphRegister.fast_cphase).

          Applies to every GraphRegister created afterwards, including the ones
          Circuit simulates on. Existing registers and copies keep their own
          setting. Default False.
          )doc");
    m.def("default_fast_cphase", &GraphRegister::default_fast_cphase,
          "Whether new registers use the :math:`O(d)` CZ rules. See set_default_fast_cphase.");

    // Declared before GraphRegister, whose split_decomposition returns one, and
    // defined after it.
    py::class_<SplitNode> split_node(m, "SplitNode", R"doc(
        One node of a SplitDecomposition: a clique, a star or a prime graph.

        Its vertices are qubits and markers. For an n-qubit register, a number
        below n is a qubit and one from n up is a marker, which stands for the
        rest of the graph beyond one edge of the tree.
        )doc");
    py::class_<SplitDecomposition> split_decomposition_class(m, "SplitDecomposition", R"doc(
        The split decomposition of a register's graph, from GraphRegister.split_decomposition().

        A tree (one per connected component) whose nodes are small graphs. It is
        unique, and it is numbered in a way that depends only on the graph.
        )doc");

    m.def("set_repr_mode", [](const std::string &mode) {
              if (mode == "vop") repr_mode = ReprMode::vop;
              else if (mode == "stabilizer") repr_mode = ReprMode::stabilizer;
              else if (mode == "zx") repr_mode = ReprMode::zx;
              else throw py::value_error("mode must be 'vop', 'stabilizer' or 'zx', not '" + mode + "'.");
          }, py::arg("mode"),
          R"doc(
          Set what ``repr`` shows for every GraphRegister, existing ones included.

          ``"vop"`` (the default) shows the stored graph and vertex operators, as
          GraphRegister.vop_graph() does. ``"stabilizer"`` shows the stabilizer
          graph, as GraphRegister.stabilizer_graph() does. ``"zx"`` shows that
          graph as a ZX diagram, as GraphRegister.zx_graph() does. Only the text
          changes, not the registers.
          )doc");
    m.def("repr_mode", [] {
              switch (repr_mode) {
                  case ReprMode::stabilizer: return "stabilizer";
                  case ReprMode::zx: return "zx";
                  default: return "vop";
              }
          }, "What ``repr`` shows for a GraphRegister: ``\"vop\"``, ``\"stabilizer\"`` or ``\"zx\"``. See set_repr_mode.");

    py::class_<VopGraph>(m, "VopGraph", R"doc(
        The graph and vertex operators of a register, from GraphRegister.vop_graph().

        Its ``repr`` lists each vertex's operator and neighbors. It does not
        follow later changes to the register.
        )doc")
        .def_property_readonly("vops", [](const VopGraph &g) { return g.reg.vop_list(); },
             "The name of each vertex operator, as in GraphRegister.vop_list().")
        .def_property_readonly("adjacency", [](const VopGraph &g) { return g.reg.adjacency_list(); },
             "The set of neighbors of each vertex.")
        .def("__repr__", [](const VopGraph &g) { return vop_text(g.reg); });

    py::class_<StabilizerGraph>(m, "StabilizerGraph", R"doc(
        A state as a stabilizer graph, from GraphRegister.stabilizer_graph().

        The graph of Elliott, Eastin and Caves (quant-ph/0703278). It stands for
        :math:`|+\rangle` on every qubit, CZ on every edge, then on each qubit Z
        (a minus sign), S (a loop) and H (a hollow node), in that order. Its
        ``repr`` lists each vertex's markings and neighbors. It does not follow
        later changes to the register.
        )doc")
        .def_readonly("hollow", &StabilizerGraph::hollow, "Whether each node is hollow (H) instead of solid.")
        .def_readonly("loop", &StabilizerGraph::loop, "Whether each node has a loop (S).")
        .def_readonly("negative", &StabilizerGraph::negative, "Whether each node has a minus sign (Z).")
        .def_property_readonly("adjacency", &neighbor_sets, "The set of neighbors of each vertex.")
        .def("__repr__", &stabilizer_text);

    py::class_<ZxGraph>(m, "ZxGraph", R"doc(
        A state as a ZX diagram, from GraphRegister.zx_graph().

        The stabilizer graph with each vertex as a spider with one output: a
        solid node is a green Z spider and a hollow node a red X spider, and the
        loop and sign become the phase. An edge between two spiders of the same kind is a
        Hadamard edge, and an edge between a Z and an X spider is a plain wire.
        Its ``repr`` lists each spider's phase and neighbors. It does not follow
        later changes to the register.
        )doc")
        .def_property_readonly("spiders", [](const ZxGraph &g) {
             std::vector<std::string> out;
             for (size_t v = 0; v < g.graph.neighbors.size(); v++) out.emplace_back(g.spider(v));
             return out;
         }, "The kind of each spider, ``\"Z\"`` or ``\"X\"``.")
        .def_property_readonly("phases", [](const ZxGraph &g) {
             std::vector<int> out;
             for (size_t v = 0; v < g.graph.neighbors.size(); v++) out.push_back(g.phase(v));
             return out;
         }, "The phase of each spider in units of :math:`\\pi/2`: 0, 1, 2 or 3.")
        .def_property_readonly("adjacency", [](const ZxGraph &g) { return neighbor_sets(g.graph); },
             "The set of neighbors of each vertex.")
        .def("__repr__", &zx_text);

    py::class_<GraphRegister>(m, "GraphRegister", "A quantum register representing a graph state and local Clifford operators.")
        .def(py::init([](VertexIndex num_qubits, std::optional<uint64_t> seed) {
                auto gr = std::make_unique<GraphRegister>(num_qubits);
                if (seed) gr->seed(*seed);
                return gr;
            }),
            py::arg("num_qubits") = 0,
            py::kw_only(),
            py::arg("seed") = py::none(),
            R"doc(
            Initialize a quantum register with 'num_qubits' qubits, all in :math:`|0\rangle`.

            Args:
                num_qubits (int): The number of qubits.
                seed (int | None): Seed for random measurement outcomes, in range(2**64).
                    The same seed gives the same outcomes on every run and platform.
                    None seeds from the operating system.
            )doc"
        )

        .def("copy", [](const GraphRegister &gr) { return GraphRegister(gr); },
             "Return an independent copy of the register, generator state included.")
        .def("__copy__", [](const GraphRegister &gr) { return GraphRegister(gr); })
        .def("__deepcopy__", [](const GraphRegister &gr, py::dict) { return GraphRegister(gr); }, py::arg("memo"))

        .def_readwrite("fast_cphase", &GraphRegister::fast_cphase,
            R"doc(
            Use the :math:`O(d)` CZ update rules of Hu and Khesin (arXiv:2109.10210).

            If True, CZ (and CX) use the paper's rules whenever one operand's
            vertex operator maps :math:`Z` to :math:`\pm Z`, with :math:`d` the operands' degree. In the
            other cases they use the original algorithm. The state is the same
            either way, but the graph and vertex operators can differ. A new
            register starts with graphsim.default_fast_cphase() (False unless
            changed). Copies and merged registers keep their setting.
            )doc")

        .def("merge", &GraphRegister::merge,
             py::arg("other"),
             "Merge another GraphRegister with this one, returning a new combined register.")

        .def("__add__", &GraphRegister::merge, 
             py::arg("other"),
             "Syntactic sugar for merge: reg1 + reg2.")

        .def("num_qubits", &GraphRegister::num_qubits, 
             "Get the number of qubits in the register.")

        .def("__len__", &GraphRegister::num_qubits, 
             "Return the number of qubits in the register.")

        // Edge operations
        .def("add_edge", [](GraphRegister &gr, VertexIndex a, VertexIndex b) {
            if (a == b) throw py::value_error("Cannot add a self-loop.");
            gr.add_edge(a, b);
        }, py::arg("v1"), py::arg("v2"), "Add an edge between two vertices.")
        .def("del_edge", [](GraphRegister &gr, VertexIndex a, VertexIndex b) {
            if (a != b) gr.del_edge(a, b);
        }, py::arg("v1"), py::arg("v2"), "Delete an edge between two vertices.")
        .def("toggle_edge", [](GraphRegister &gr, VertexIndex a, VertexIndex b) {
            if (a == b) throw py::value_error("Cannot toggle a self-loop.");
            gr.toggle_edge(a, b);
        }, py::arg("v1"), py::arg("v2"), "Toggle an edge between two vertices.")

        // Quantum gates
        .def("H", &GraphRegister::hadamard, "Apply Hadamard gate to a vertex.")
        .def("S", &GraphRegister::phaserot, "Apply Phase rotation (S gate) to a vertex.")
        .def("S_DAG", &GraphRegister::phaserot_dag, "Apply the inverse of S to a vertex.")
        .def("X", &GraphRegister::bitflip, "Apply Bit flip (X gate) to a vertex.")
        .def("Y", &GraphRegister::pauli_y, "Apply a Pauli Y to a vertex.")
        .def("Z", &GraphRegister::phaseflip, "Apply Phase flip (Z gate) to a vertex.")
        .def("SQRT_X", &GraphRegister::sqrt_x, "Apply a square root of X to a vertex, as Stim's SQRT_X.")
        .def("SQRT_X_DAG", &GraphRegister::sqrt_x_dag, "Apply the inverse of SQRT_X to a vertex.")
        .def("SQRT_Y", &GraphRegister::sqrt_y, "Apply a square root of Y to a vertex, as Stim's SQRT_Y.")
        .def("SQRT_Y_DAG", &GraphRegister::sqrt_y_dag, "Apply the inverse of SQRT_Y to a vertex.")
        .def("CZ", [](GraphRegister &gr, VertexIndex a, VertexIndex b) {
            if (a == b) throw py::value_error("CZ needs two different qubits.");
            gr.cphase(a, b);
        }, py::arg("v1"), py::arg("v2"), "Apply Controlled-Phase (CZ) gate between two vertices.")
        .def("CX", [](GraphRegister &gr, VertexIndex c, VertexIndex t) {
            if (c == t) throw py::value_error("CX needs two different qubits.");
            gr.cnot(c, t);
        }, py::arg("control"), py::arg("target"), "Apply Controlled-NOT (CX) gate between control and target vertices.")
        .def("I", &GraphRegister::identity, "Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).")
        .def("Id", &GraphRegister::identity, "Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).")
        .def("identity", &GraphRegister::identity, "Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).")
        .def("VOP", &GraphRegister::local_op, "Apply a local Clifford operation to a vertex.")

        .def(
            "measure",
            [](GraphRegister &gr, VertexIndex v, char basis, std::optional<int> force) {
                if (v >= gr.vertices.size()) throw py::index_error("Vertex index out of range");
                if (force && *force != 0 && *force != 1) throw py::value_error("force must be None, 0 or 1.");
                LocCliffOp lco_basis = lco_Z;

                switch (basis){
                    case 'X':
                        lco_basis = lco_X; break;
                    case 'Y':
                        lco_basis = lco_Y; break;
                    case 'Z':
                        lco_basis = lco_Z; break;
                    default:
                        throw std::invalid_argument("basis must be 'X', 'Y', or 'Z'");
                }
                return gr.measure(v, lco_basis, nullptr, force.value_or(-1));
            },
                py::arg("vertex"),
                py::arg("basis") = "Z",
                py::kw_only(),
                py::arg("force") = py::none(),
                R"doc(
                Measure a qubit in ``basis`` ("X", "Y" or "Z"): 0 for the +1 eigenvalue, 1 for -1.

                ``force`` (0 or 1) picks the outcome when it is random, and is ignored when the
                state determines it.
                )doc")

        // Local complementation
        .def("lc_rewrite", [](GraphRegister &gr, VertexIndex v) {
            if (v >= gr.vertices.size()) throw py::index_error("Vertex index out of range");
            gr.lc_rewrite(v);
        }, R"doc(
            Rewrite the graph by local complementation about v, keeping the state.

            The edges among v's neighbors are toggled and the VOPs of v and its neighbors
            absorb the difference, so the state is the same: as a gate this is equivalent to
            the identity. Only the representation (graph and VOPs) changes. Use it to move
            between graphs of one state; local_complement changes the state.
        )doc")

        .def("local_complement", [](GraphRegister &gr, VertexIndex v) {
            if (v >= gr.vertices.size()) throw py::index_error("Vertex index out of range");
            gr.local_complement(v);
        }, R"doc(
            Local complementation of the graph about v: toggle every edge between v's neighbors.

            The VOPs are left alone, so the state changes (to one LC-equivalent to it). This is
            equivalent to the app's ``LC v`` command. lc_rewrite does the same to the graph but
            keeps the state.
        )doc")

        // Reduced and canonical forms (arXiv:2109.10210, Section III)
        .def("reduced_form", &GraphRegister::reduced_form, R"doc(
            Return a copy of the register in reduced form. The state does not change.

            In reduced form every VOP is :math:`cz`, with :math:`c \in \{I, S, H\}`
            and :math:`z \in \{I, Z\}` (:math:`z` applied first), and no edge joins
            two qubits whose :math:`c` is :math:`H`
            (Definition III.1 of arXiv:2109.10210). A state has many reduced forms.
            )doc")
        .def("canonical_form", &GraphRegister::canonical_form, R"doc(
            Return a copy of the register in canonical form. The state does not change.

            Canonical form is reduced form in which every neighbor of a qubit
            whose :math:`c` is :math:`H` has a higher index (Definition III.2 of arXiv:2109.10210).
            It is unique: two registers hold the same state, up to global phase,
            exactly when their canonical forms have the same edges and VOPs.
            )doc")
        .def("lc_operation", &GraphRegister::lc_operation, py::arg("other"), R"doc(
            Local Cliffords that turn this state into ``other``'s, or None.

            Returns one LocCliffOp per qubit such that applying ``VOP(v, ops[v])``
            to every qubit gives the state of ``other`` (same ``canonical_key``,
            up to global phase). Returns None when no local Clifford does it, or
            when the registers have different sizes. Qubit labels are kept, so
            this does not look for relabellings (graph isomorphism).

            Bouchet's test in the form of Van den Nest, Dehaene and De Moor,
            Phys. Rev. A 70, 034302 (2004): polynomial, O(n^4).
            )doc")
        .def("lc_equivalent", &GraphRegister::lc_equivalent, py::arg("other"),
             "Whether the two states are related by local Cliffords on each qubit (labels kept). See lc_operation.")
        .def("lc_sequence", &GraphRegister::lc_sequence, py::arg("other"), R"doc(
            Local complementations that turn this register's graph into ``other``'s, or None.

            Returns vertices ``v1, v2, ...`` such that ``local_complement``
            about each in turn gives ``other``'s edges. Use ``lc_rewrite``
            instead to keep the state (it updates the VOPs); ``lc_operation``
            then gives the local Cliffords that are left. Only the graphs are
            compared, VOPs are ignored. Returns None when the graphs are not LC
            equivalent or have different sizes. Labels are kept.

            Built from the solution of Bouchet's test (see ``lc_operation``): at
            most 2n local complementations (short, but not always the shortest),
            found in O(n^4).
            )doc")
        .def("split_decomposition", [](const GraphRegister &gr, const std::string &method) {
            return split_decomposition(gr, split_method(method));
        }, py::arg("method") = "incremental", R"doc(
            The split decomposition of the graph: its unique tree of cliques, stars and prime graphs.

            A split is a cut with at least two qubits on each side whose edges join
            every qubit of some subset of one side to every qubit of some subset of
            the other. VOPs are ignored, and the register does not change. Each
            connected component gets its own tree.

            ``method`` picks the algorithm, not the result. ``"incremental"``
            inserts the qubits one by one (Gioan, Paul, Tedder and Corneil,
            arXiv:1104.3283) and is almost linear in qubits plus edges.
            ``"edge_tests"`` looks for a split across one edge at a time, in
            O(n^3/64), and is there to check the other.
            )doc")
        .def("is_reduced", &GraphRegister::is_reduced, "Whether the register is in reduced form.")
        .def("is_canonical", &GraphRegister::is_canonical, "Whether the register is in canonical form.")
        .def("canonical_key", [](const GraphRegister &gr) {
            GraphRegister c = gr.canonical_form();
            py::list vops;
            for (const auto &name : c.vop_list()) vops.append(name);
            py::list edges;
            for (VertexIndex i = 0; i < c.vertices.size(); i++) {
                std::vector<VertexIndex> nb(c.vertices[i].neighbors.begin(), c.vertices[i].neighbors.end());
                std::sort(nb.begin(), nb.end());
                for (VertexIndex j : nb) {
                    if (i < j) edges.append(py::make_tuple(i, j));
                }
            }
            return py::make_tuple(py::tuple(vops), py::tuple(edges));
        }, R"doc(
            A hashable key for the state: (VOP names, sorted edges) of the canonical form.

            Two registers have the same key exactly when they hold the same state,
            up to global phase, so the key can be used to count states, e.g. with
            collections.Counter.
            )doc")

        // Pybindings for exporting the data
        .def("stabilizer_list", &GraphRegister::stabilizer_list, "Get the list of stabilizer generators.")
        .def("canonical_stabilizers", &GraphRegister::canonical_stabilizers, R"doc(
            The stabilizer generators in Stim's canonical form.

            Same format as stabilizer_list(), and the same generators that Stim's
            TableauSimulator.canonical_stabilizers() gives for the same state. The
            list is unique to the state, so it can be compared directly.
            )doc")

        .def("adjacency_matrix", [](const GraphRegister &gr) {
            const size_t n = gr.vertices.size();
            py::array_t<uint8_t> arr({n, n});
            uint8_t *data = arr.mutable_data();
            std::fill_n(data, n * n, uint8_t(0));
            for (size_t i = 0; i < n; i++) {
                for (VertexIndex j : gr.vertices[i].neighbors) data[i * n + j] = 1;
            }
            return arr;
        }, "Get the adjacency matrix of the graph as a NumPy array (entries are 0 or 1).")

        .def("adjacency_list", &GraphRegister::adjacency_list, "Get the adjacency list of the graph.")

        .def("vop_list", &GraphRegister::vop_list, "Get the list of local Clifford operators.")

        .def("vop_graph", [](const GraphRegister &gr) { return VopGraph{gr}; }, R"doc(
            The stored graph and vertex operators, whatever ``repr_mode()`` is.

            Shows the same text as the register's own ``repr`` in ``"vop"`` mode.
            )doc")

        .def("stabilizer_graph", &GraphRegister::stabilizer_graph, R"doc(
            The state as a stabilizer graph, whatever ``repr_mode()`` is.

            Shows the same text as the register's own ``repr`` in ``"stabilizer"``
            mode, and is the graph that ``graphsim.draw(reg, mode="stabilizer")``
            draws. A vertex operator that cannot be written as a loop, a sign and
            a hollow node is removed by local complementations on a copy, so the
            edges can differ from adjacency_list(). The register does not change.
            )doc")

        .def("zx_graph", [](const GraphRegister &gr) { return ZxGraph{gr.stabilizer_graph()}; }, R"doc(
            The state as a ZX diagram, whatever ``repr_mode()`` is.

            The graph of stabilizer_graph() with the loops and signs written as
            phases. Shows the same text as the register's own ``repr`` in ``"zx"``
            mode, and is what ``graphsim.draw(reg, mode="zx")`` draws.
            )doc")

        // Debug
        .def("print_adjacency_list",
             [](const GraphRegister &gr) {
                 std::ostringstream oss;
                 gr.print_adj_list(oss);
                 return oss.str();
             }, "Return the adjacency list as a string.")
        
        .def("__repr__", [](const GraphRegister &gr) {
            switch (repr_mode) {
                case ReprMode::stabilizer: return stabilizer_text(gr.stabilizer_graph());
                case ReprMode::zx: return zx_text(ZxGraph{gr.stabilizer_graph()});
                default: return vop_text(gr);
            }
        }, "The state as text, in the form chosen with graphsim.set_repr_mode.");

    split_node
        .def_property_readonly("kind", [](const SplitNode &s) { return kind_name(s.kind); },
             "``\"clique\"``, ``\"star\"``, ``\"prime\"``, or ``\"single\"`` for an isolated qubit. Two joined qubits are a clique.")
        .def_readonly("vertices", &SplitNode::vertices, "The qubits and markers of the node, ascending.")
        .def_readonly("center", &SplitNode::center, "The center of a star, otherwise None.")
        .def_property_readonly("edges", &SplitNode::edges, "The edges between the node's vertices, as (a, b) with a < b.")
        .def("register", &SplitNode::graph_register,
             "The node's own graph state, with identity VOPs. Qubit i of it stands for ``vertices[i]``.")
        .def("__repr__", [](const SplitNode &s) {
            std::ostringstream oss;
            oss << "<SplitNode " << kind_name(s.kind) << " [";
            for (size_t i = 0; i < s.vertices.size(); i++) oss << (i ? ", " : "") << s.vertices[i];
            oss << "]";
            if (s.center) oss << " center " << *s.center;
            oss << ">";
            return oss.str();
        });
    split_decomposition_class
        .def_readonly("num_qubits", &SplitDecomposition::num_qubits, "The number of qubits of the register.")
        .def_readonly("nodes", &SplitDecomposition::nodes, "The nodes of the tree.")
        .def_readonly("marker_pairs", &SplitDecomposition::marker_pairs,
             "The edges of the tree, as pairs of markers: pair k is (num_qubits + 2k, num_qubits + 2k + 1).")
        .def("splits", &SplitDecomposition::splits, R"doc(
            The strong splits, those that no other split crosses, one per marker pair.

            Each is given by its smaller side within its connected component (the
            side with the smallest qubit when they are equal). Local
            complementation does not change them.
            )doc")
        .def_property_readonly("is_distance_hereditary", &SplitDecomposition::is_distance_hereditary,
             "Whether no node is prime: each component can be built by adding leaves and twins.")
        .def_property_readonly("is_prime", &SplitDecomposition::is_prime,
             "Whether the graph is prime: connected, with 5 or more qubits and no split.")
        .def("recompose", &SplitDecomposition::recompose, "A register with the original graph and identity VOPs.")
        .def("__repr__", [](const SplitDecomposition &d) {
            size_t count[4] = {0, 0, 0, 0};
            for (const SplitNode &s : d.nodes) count[(int)s.kind]++;
            std::ostringstream oss;
            oss << "<SplitDecomposition of " << d.num_qubits << " qubits: ";
            const char *names[4] = {"single", "clique", "star", "prime"};
            for (int k = 1; k < 4; k++) oss << (k > 1 ? ", " : "") << count[k] << " " << names[k];
            if (count[0]) oss << ", " << count[0] << " single";
            oss << ">";
            return oss.str();
        });

    bind_circuit(m);
    bind_graphcode(m);
    bind_concatenated(m);
    bind_fusion(m);
}
