// Python bindings for graphsim::GraphCode.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "adaptive/graphcode.h"
#include "adaptive/loss_decoder.h"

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
        .def_static(
            "from_edges", &GraphCode::from_edges, py::arg("edges"), py::arg("input"),
            py::arg("num_vertices") = py::none(), R"doc(
            The code of the graph state with the given edges ``[(i, j), ...]``.

            ``input`` is the progenitor qubit, a vertex of the graph. Only one
            progenitor qubit is supported for now, so the result is an [[n, 1, d]]
            code on the other n vertices. The graph has ``num_vertices`` vertices
            (default: one more than the largest vertex given), so isolated
            vertices can be included.

            Raises ValueError for a self-loop, a repeated edge, a vertex outside
            ``num_vertices``, or an input that is not maximally entangled with the
            other vertices.
        )doc")
        .def_static(
            "from_circuit", &GraphCode::from_circuit, py::arg("circuit"), py::arg("input"), py::arg("seed") = 0,
            R"doc(
            The code of the state a Circuit prepares from |0...0>.

            ``input`` is the progenitor qubit. Only one progenitor qubit is supported
            for now, so the result is an [[n, 1, d]] code on the other qubits. The
            circuit may use any gate the simulator supports, not only H and CZ.

            The circuit is run once without noise, so noise channels and
            HERALDED_ERASE are ignored. Measurements are allowed (their random
            outcomes come from ``seed``), but the state afterwards must still have
            the input maximally entangled with the other qubits.

            Raises ValueError if the circuit has fewer than 2 qubits or the input
            is out of range or not maximally entangled with the other qubits.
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

    py::class_<LossDecoder, std::shared_ptr<LossDecoder>> decoder(m, "LossDecoder", R"doc(
        Loss-tolerant measurement of a logical qubit of a graph code.

        A qubit may be lost, and is only found out to be lost when measured. The decoder measures
        code qubits one at a time and chooses the next from which earlier attempts succeeded
        (Bell, Pettersson and Paesani, PRX Quantum 4, 020328, Sec. II). Its choices depend only
        on the earlier outcomes, so the decision tree can be walked exactly.

        ``basis`` is 'X', 'Y' or 'Z' to measure that logical Pauli (Algorithm 1), or 'arbitrary'
        for a measurement in an arbitrary basis of a code with one logical qubit, by stabilizer
        pathfinding (Algorithm 2). The default method, 'greedy', needs no enumeration and a
        decoding costs polynomial time. method='enumerate' is the paper's policy: building it
        takes time and memory exponential in the number of code qubits (milliseconds at 7,
        doubling or worse with each qubit added). method='optimal' is the best possible policy
        for small codes. Walking the decision tree is exponential for every method. The hard
        limit is 63 code qubits.

        Once the code is prepared, the decoder only measures its qubits: ``initial_state`` gives
        a State to step through a decoding with any policy, ``decode`` replays the decoder's
        own, and ``run`` performs it on a register, such as the register of a
        Circuit shot whose qubits HERALDED_ERASE may have lost.
    )doc");

    py::class_<LossAttempt>(decoder, "Attempt",
                            "A single-qubit measurement the decoder asks for: a vertex of the register and a basis.")
        .def_readonly("qubit", &LossAttempt::qubit, "The vertex of the register to measure.")
        .def_readonly("basis", &LossAttempt::basis,
                      "'X', 'Y' or 'Z' for a Pauli measurement, 'arbitrary' for the target qubit of an\n"
                      "arbitrary-basis logical measurement.")
        .def("instruction", &LossAttempt::instruction,
             "The measurement as a CircuitInstruction (MX, MY or M), or None for an arbitrary-basis target.")
        .def("__eq__", [](const LossAttempt &a, const LossAttempt &b) { return a == b; })
        .def("__hash__", [](const LossAttempt &p) { return std::hash<std::string>()(p.basis) * 31 + p.qubit; })
        .def("__repr__", [](const LossAttempt &p) {
            return "Attempt(qubit=" + std::to_string(p.qubit) + ", basis='" + p.basis + "')";
        });

    py::class_<LossStrategy>(decoder, "Strategy", R"doc(
        A way to teleport the logical qubit onto ``target`` by Pauli measurements (arbitrary-basis decoding).

        ``pattern`` maps each qubit to measure to 'X', 'Y' or 'Z'; it never includes the target.
        ``checks`` are the two stabilizers (Pauli strings over the code qubits, identity on the
        target) whose union is the pattern.
    )doc")
        .def_readonly("target", &LossStrategy::target)
        .def_property_readonly("pattern", [](const LossStrategy &s) {
            py::dict d;
            for (const auto &[q, c] : s.pattern) d[py::int_(q)] = std::string(1, c);
            return d;
        })
        .def_readonly("checks", &LossStrategy::checks)
        .def_property_readonly("weight", &LossStrategy::weight)
        .def("pauli_string", [](const LossStrategy &s, const std::vector<VertexIndex> &qubits) {
            std::string out;
            for (VertexIndex q : qubits) {
                char c = 'I';
                for (const auto &[pq, pc] : s.pattern) {
                    if (pq == q) c = pc;
                }
                out += c;
            }
            return out;
        }, py::arg("qubits"), "The pattern as a Pauli string over `qubits` (identity at the target).")
        .def("__repr__", [](const LossStrategy &s) {
            std::string pat;
            for (size_t i = 0; i < s.pattern.size(); i++) {
                pat += (i ? ", " : "") + std::to_string(s.pattern[i].first) + ": '" + std::string(1, s.pattern[i].second) + "'";
            }
            return "Strategy(target=" + std::to_string(s.target) + ", pattern={" + pat + "}, checks=('" +
                   s.checks.first + "', '" + s.checks.second + "'))";
        });

    py::class_<LossDecoding>(decoder, "Decoding", "Where a LossDecoder has got to, given the outcomes so far.")
        .def_readonly("finished", &LossDecoding::finished, "Whether decoding has ended.")
        .def_property_readonly("success", [](const LossDecoding &d) -> py::object {
            if (!d.finished) return py::none();
            return py::bool_(d.success);
        }, "None until finished, then whether the logical measurement was achieved.")
        .def_property_readonly("next", [](const LossDecoding &d) { return d.next; },
                               "The Attempt to make next, or None once finished.")
        .def_readonly("measured", &LossDecoding::measured, "The successful attempts, in order.")
        .def_readonly("lost", &LossDecoding::lost, "The qubits found lost, in order.")
        .def_property_readonly("strategy", [](const LossDecoding &d) { return d.strategy; },
                               "Arbitrary basis, on success: the strategy that was completed.")
        .def_property_readonly("logical_operator", [](const LossDecoding &d) -> py::object {
            if (d.logical_operator.empty()) return py::none();
            return py::str(d.logical_operator);
        }, "Pauli bases, on success: the logical operator read out, as a signed Pauli string over the code qubits.")
        .def("logical_outcome", &LossDecoding::logical_outcome, py::arg("results"),
             "Pauli bases, after success: the value of the logical Pauli as a bit (0 for +1), from the outcome\n"
             "bit of each successful measurement in `measured`, in order.")
        .def("__repr__", [](const LossDecoding &d) {
            std::string s = std::string("Decoding(finished=") + (d.finished ? "True" : "False");
            if (d.finished) s += std::string(", success=") + (d.success ? "True" : "False");
            if (d.next) s += ", next=(" + std::to_string(d.next->qubit) + ", '" + d.next->basis + "')";
            return s + ")";
        });

    py::class_<LossRun>(decoder, "Run", R"doc(
        A decoding performed on a register by LossDecoder.run.

        Pass it back to run as ``resume`` to carry on from where it stopped. ``state`` is the
        decoding as a LossDecoder.State.
    )doc")
        .def_readonly("decoding", &LossRun::decoding, "Where the decoding has got to.")
        .def_readonly("state", &LossRun::state, "The decoding as a State, to step on from with any policy.")
        .def_property_readonly("finished", [](const LossRun &r) { return r.decoding.finished; })
        .def_property_readonly("success", [](const LossRun &r) -> py::object {
            if (!r.decoding.finished) return py::none();
            return py::bool_(r.decoding.success);
        }, "None until finished, then whether the logical measurement was achieved.")
        .def_property_readonly("next", [](const LossRun &r) { return r.decoding.next; },
                               "The Attempt the next step makes, or None once finished.")
        .def_readonly("outcomes", &LossRun::outcomes, "One per attempt: True if its qubit was there.")
        .def_readonly("results", &LossRun::results,
                      "One per successful attempt: the measurement result (0 for +1), or -1 for an\n"
                      "arbitrary-basis target, which is left unmeasured.")
        .def_readonly("circuit", &LossRun::circuit, "The measurements performed, in order, as a Circuit.")
        .def_property_readonly("logical_outcome", [](const LossRun &r) { return r.logical_outcome; },
                               "Pauli bases, on success: the logical measurement as a bit (0 for +1); else None.")
        .def("__repr__", [](const LossRun &r) {
            std::string s = std::string("Run(finished=") + (r.decoding.finished ? "True" : "False");
            if (r.decoding.finished) s += std::string(", success=") + (r.decoding.success ? "True" : "False");
            if (r.logical_outcome) s += ", logical_outcome=" + std::to_string(*r.logical_outcome);
            if (r.decoding.next) s += ", next=(" + std::to_string(r.decoding.next->qubit) + ", '" + r.decoding.next->basis + "')";
            return s + ")";
        });

    using LossState = LossDecoder::State;
    // A step_round entry: (Attempt, arrived) or (qubit, basis, arrived).
    auto batch_entry = [](const py::handle &h) -> std::pair<LossAttempt, bool> {
        const py::tuple t = py::reinterpret_borrow<py::object>(h).cast<py::tuple>();
        if (t.size() == 2) return {t[0].cast<LossAttempt>(), t[1].cast<bool>()};
        if (t.size() == 3) return {LossAttempt{t[0].cast<VertexIndex>(), t[1].cast<std::string>()}, t[2].cast<bool>()};
        throw py::value_error("Each entry of a round is (Attempt, arrived) or (qubit, basis, arrived).");
    };
    auto mask_array = [](const LossState &s) {
        const std::vector<uint8_t> mask = s.action_mask();
        py::array_t<bool> out({py::ssize_t(mask.size() / 4), py::ssize_t(4)});
        bool *p = out.mutable_data();
        for (size_t i = 0; i < mask.size(); i++) p[i] = mask[i];
        return out;
    };
    auto status_array = [](const LossState &s) {
        const std::vector<uint8_t> st = s.status();
        py::array_t<uint8_t> out{py::ssize_t(st.size())};
        std::copy(st.begin(), st.end(), out.mutable_data());
        return out;
    };

    py::class_<LossState>(decoder, "State", R"doc(
        Where a loss decoding has got to: which code qubits are lost, and which are measured in which basis.

        A value: measure, apply and step_round return a new State, so a decoding can be
        copied and branched from any point. Get the first from LossDecoder.initial_state().
        The caller chooses every attempt, from actions() or with a built-in policy
        (policy_action), and says whether its qubit arrived.

        A round is a batch of attempts decided together from the outcomes before it:
        measure and apply are one attempt each, a round of their own; step_round makes
        several at once. Loss does not depend on the round yet.

        Code qubits are vertices of the register; masks and arrays are indexed by position
        in code.qubits.
    )doc")
        .def("success", &LossState::success, R"doc(
            The measurements so far determine the logical measurement.

            For a Pauli, a logical operator is fully measured (logical_operator() names one); for
            the arbitrary basis, the logical qubit is teleported onto a target measured in the
            arbitrary basis (strategy() gives one).
        )doc")
        .def("possible", &LossState::possible, R"doc(
            Whether some way to finish could still succeed.

            Exact for a Pauli. For the arbitrary basis it is a linear relaxation: False means no
            strategy is left, True that one may be.
        )doc")
        .def("terminal", &LossState::terminal, "success(), or not possible(), or every code qubit attempted.")
        .def_property_readonly("round", &LossState::round, "The number of rounds so far.")
        .def("measure", &LossState::measure, py::arg("qubit"), py::arg("basis"), py::kw_only(),
             py::arg("arrived") = true, R"doc(
            The state after attempting code qubit ``qubit`` (a vertex) in ``basis``, one round.

            ``basis`` is 'X', 'Y' or 'Z', or 'arbitrary' (an arbitrary-basis decoder's target).
            ``arrived`` False means the qubit was found lost. Raises ValueError for a vertex that
            is not a code qubit or was attempted already.
        )doc")
        .def("apply", &LossState::apply, py::arg("action"), py::arg("arrived"),
             "The state after an Attempt (from actions() or policy_action()), one round; arrived says whether\n"
             "its qubit was there.")
        .def("step_round", [batch_entry](const LossState &s, const py::iterable &batch) {
            std::vector<std::pair<LossAttempt, bool>> b;
            for (const py::handle &h : batch) b.push_back(batch_entry(h));
            return s.step_round(b);
        }, py::arg("attempts"), R"doc(
            Several attempts on different qubits, decided together: one round.

            Each entry is (Attempt, arrived) or (qubit, basis, arrived).
        )doc")
        .def("actions", &LossState::actions, R"doc(
            The attempts worth making: each untouched code qubit in each basis after which,
            if the qubit arrives, decoding is still possible(). Empty once terminal().
        )doc")
        .def("action_mask", mask_array, R"doc(
            actions() as a boolean array of shape (n, 4): row q is code.qubits[q], columns
            X, Y, Z and arbitrary (always False for a Pauli decoder).
        )doc")
        .def("status", status_array, R"doc(
            Per code qubit (uint8 array, in the order of code.qubits): 0 not attempted, 1 lost,
            2 X, 3 Y, 4 Z, 5 arbitrary.
        )doc")
        .def("observation", [mask_array, status_array](const LossState &s) {
            const GraphCode &code = s.decoder().code();
            const std::vector<VertexIndex> &qs = code.qubits();
            const size_t n = qs.size();
            const auto adj = code.graph_register().adjacency_list();
            py::array_t<uint8_t> a({py::ssize_t(n), py::ssize_t(n)});
            py::array_t<uint8_t> in{py::ssize_t(n)};
            uint8_t *pa = a.mutable_data(), *pi = in.mutable_data();
            std::fill(pa, pa + n * n, 0);
            std::fill(pi, pi + n, 0);
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < n; j++) pa[i * n + j] = adj[qs[i]].count(qs[j]) ? 1 : 0;
                for (VertexIndex v : code.inputs()) pi[i] |= adj[qs[i]].count(v) ? 1 : 0;
            }
            py::dict out;
            out["status"] = status_array(s);
            out["action_mask"] = mask_array(s);
            out["adjacency"] = a;
            out["input_adjacency"] = in;
            out["round"] = s.round();
            return out;
        }, R"doc(
            The state as numpy arrays, for a learning agent: ``status`` (n,), ``action_mask``
            (n, 4), ``adjacency`` (n, n), the code's graph on its qubits (the register's graph,
            without VOPs), ``input_adjacency`` (n,), which code qubits neighbor an input, and
            ``round``.
        )doc")
        .def("policy_action", &LossState::policy_action, py::arg("method") = "", R"doc(
            What a built-in policy attempts next, or None once it has finished.

            ``method`` is '' (the decoder's own), 'enumerate' (only for a decoder built with it),
            'greedy', or 'optimal' (needs the decoder's transmission and at most 8 code qubits). A
            policy remembers the operator or strategy it is working on: it carries on with it
            when the next step applies the Attempt this returned, and otherwise starts again
            from the state. Following it from initial_state() is exactly what decode() replays.
        )doc")
        .def_property_readonly("history", [](const LossState &s) {
            py::list out;
            for (const LossState::Event &e : s.history()) out.append(py::make_tuple(e.attempt, e.arrived, e.round));
            return out;
        }, "The attempts so far, as (Attempt, arrived, round).")
        .def_property_readonly("lost", &LossState::lost, "The code qubits found lost, in order.")
        .def("key", [](const LossState &s) {
            const auto k = s.key();
            return py::make_tuple(k[0], k[1], k[2], k[3]);
        }, R"doc(
            The state as a hashable tuple of four bit masks over code positions: lost,
            arbitrary, and the X and Z parts of the Pauli measurements (Y sets both). Equal
            keys mean equal states, whatever the order of the attempts. For memo tables.
        )doc")
        .def("logical_operator", &LossState::logical_operator,
             "Pauli, on success: a logical operator that is read out, as a signed Pauli string over the code\n"
             "qubits; else None.")
        .def("strategy", &LossState::strategy, "Arbitrary basis, on success: a complete Strategy; else None.")
        .def("circuit", &LossState::circuit, R"doc(
            The measurements so far as a Circuit: MX, MY or M for each Pauli attempt whose qubit
            arrived, in order, on the code qubits' vertices. Lost qubits and arbitrary-basis
            attempts are not in it. Valid Stim.
        )doc")
        .def("logical_outcome", &LossState::logical_outcome, py::arg("results"), R"doc(
            Pauli, on success: the value of the logical measurement as a bit (0 for +1), from
            the result bits of circuit()'s measurements, in order.
        )doc")
        .def("__copy__", [](const LossState &s) { return s; })
        .def("__deepcopy__", [](const LossState &s, const py::dict &) { return s; }, py::arg("memo"))
        .def("__repr__", &LossState::str);

    /* A transmission given as one float (the same for every code qubit) or one per code qubit.
    None: the decoder's own, or 1 (no loss) if it was built without one, as in FusionDecoder. */
    auto transmissions = [](const LossDecoder &d, const py::object &t) -> std::vector<double> {
        if (t.is_none()) {
            if (!d.transmission().empty()) return d.transmission();
            return std::vector<double>(d.code().n(), 1.0);
        }
        if (py::isinstance<py::float_>(t) || py::isinstance<py::int_>(t)) {
            return std::vector<double>(d.code().n(), t.cast<double>());
        }
        return t.cast<std::vector<double>>();
    };
    auto lost_flags = [](const py::object &lost) {
        std::vector<uint8_t> out;
        for (const py::handle &h : lost) out.push_back(PyObject_IsTrue(h.ptr()) == 1 ? 1 : 0);
        return out;
    };

    decoder
        .def(py::init([](const GraphCode &code, const std::string &basis, size_t logical, const py::object &t,
                         const std::string &method) {
                 std::vector<double> tr;
                 if (!t.is_none()) {
                     if (py::isinstance<py::float_>(t) || py::isinstance<py::int_>(t)) {
                         tr.assign(code.n(), t.cast<double>());
                     } else {
                         tr = t.cast<std::vector<double>>();
                     }
                 }
                 // Exponential method: warn before a build that may take minutes or run out of memory.
                 if (method == "enumerate" && code.n() > 9 && code.n() <= LossDecoder::kMaxCodeQubits) {
                     const std::string msg = "LossDecoder(method='enumerate') costs 2^n in time and memory, and this code has " +
                                             std::to_string(code.n()) +
                                             " code qubits. Building it may be slow or run out of memory; "
                                             "method='greedy' scales polynomially.";
                     if (PyErr_WarnEx(PyExc_RuntimeWarning, msg.c_str(), 1) != 0) throw py::error_already_set();
                 }
                 return LossDecoder(code, basis, logical, tr, method);
             }),
             py::arg("code"), py::arg("basis"), py::arg("logical") = 0, py::kw_only(), py::arg("transmission") = py::none(),
             py::arg("method") = "greedy",
             R"doc(
            A decoder for a logical measurement of logical qubit `logical` of the code, in `basis`.

            `transmission`, a float or one probability per code qubit (in the order of
            code.qubits), lets the decoder rank its choices by it: prefer the operator (or
            strategy) whose remaining qubits are most likely all there, and for a Pauli,
            optionally try the least reliable qubit first. These rankings are greedy and
            not always better, so the decoder keeps whichever policy, the paper's included,
            succeeds most often at this transmission (see ``policy``); a uniform transmission
            keeps the paper's. Circuit.transmission() gives the transmission of a circuit.

            `method` chooses how the decoder decides:

            - 'greedy' (the default) lists nothing. Whether decoding has succeeded, and for a Pauli
              whether it still can, are linear systems over GF(2) in the stabilizer
              generators, solved in polynomial time; the operator to try next comes from a
              seeded heuristic search. It is for codes too large to enumerate (up to 63
              code qubits). In the arbitrary basis it gives up when its search finds no
              strategy, which can happen while one is left.
            - 'enumerate' lists every logical operator or strategy and ranks them as the
              paper does (Bell et al.'s policy, for reproducing their numbers). Building it
              costs 2^n, so it warns (RuntimeWarning) for codes of more than 9 code qubits.
            - 'optimal' is the best adaptive policy at `transmission` (required), by
              dynamic programming over the measured and lost qubits. Its cost grows as 5^n
              (6^n for the arbitrary basis), so it takes at most 8 code qubits. It is the
              reference to measure the other two against.
        )doc")
        .def("initial_state", [](const std::shared_ptr<LossDecoder> &d) {
            LossDecoder::State s = d->initial_state();
            s.owner = d;
            return s;
        }, "The State before any attempt: nothing measured, nothing lost, round 0.")
        .def("next_action", &LossDecoder::next_action, py::arg("state"),
             "What this decoder's own policy attempts next from ``state`` (state.policy_action()), or None\n"
             "once it has finished.")
        .def_property_readonly("method", &LossDecoder::method, "'enumerate', 'greedy' or 'optimal'.")
        .def_property_readonly("basis", &LossDecoder::basis)
        .def_property_readonly("logical", &LossDecoder::logical)
        .def_property_readonly("code", &LossDecoder::code)
        .def_property_readonly("transmission", [](const LossDecoder &d) -> py::object {
            if (d.transmission().empty()) return py::none();
            return py::cast(d.transmission());
        }, "The per-qubit transmission the decoder was built for, or None.")
        .def_property_readonly("policy", &LossDecoder::policy,
                               "How the decoder chooses: 'paper', 'ranked' or 'ranked, least reliable first' for\n"
                               "method 'enumerate', else the method.")
        .def("logical_operators", &LossDecoder::logical_operators,
             "Pauli bases: the logical operators that measure the Pauli, it times each stabilizer, as signed Pauli strings.")
        .def("strategies", &LossDecoder::strategies,
             "Arbitrary basis: every strategy of the code, by target and then by weight.")
        .def("decode", &LossDecoder::decode, py::arg("outcomes") = std::vector<bool>{}, R"doc(
            Replay a decoding from the outcomes of its attempts so far.

            outcomes[i] says whether the i-th measurement the decoder asked for succeeded (True)
            or its qubit was lost (False). The result says what to measure next, or that decoding
            has ended. Call it again with one more outcome after each attempt.
        )doc")
        .def("sample", [transmissions](const LossDecoder &d, const py::object &t, uint64_t seed) {
                 return d.sample(transmissions(d, t), seed);
             }, py::arg("transmission") = py::none(), py::kw_only(), py::arg("seed") = 0,
             "Decode once, each attempt succeeding with probability `transmission` (a float or one per\n"
             "code qubit; None: the decoder's own, or 1). Reproducible from the seed.")
        .def("sample_shots", [transmissions](const LossDecoder &d, const py::object &t, size_t shots, uint64_t seed,
                                             uint64_t first_shot) {
                 const std::vector<uint8_t> ok = d.sample_shots(transmissions(d, t), shots, seed, first_shot);
                 py::array_t<bool> out(ok.size());
                 bool *p = out.mutable_data();
                 for (size_t i = 0; i < ok.size(); i++) p[i] = ok[i];
                 return out;
             }, py::arg("transmission"), py::arg("shots"), py::kw_only(), py::arg("seed") = 0, py::arg("first_shot") = 0,
             R"doc(
            Monte Carlo: decode ``shots`` independent shots and return which succeeded, as a bool array.

            Each shot costs one decoding, polynomial in the number of code qubits for
            method='greedy', so this estimates the success probability of a code whose
            decision tree is too large to walk. The standard error is sqrt(p (1 - p) / shots).

            Shot i is ``sample(transmission, seed=LossDecoder.shot_seed(seed, first_shot + i))``,
            so splitting a run into batches with ``first_shot`` gives exactly the same shots, on
            every machine.
        )doc")
        .def_static("shot_seed", &LossDecoder::shot_seed, py::arg("seed"), py::arg("shot"),
                    "The seed that sample_shots(..., seed=seed) uses for shot number `shot`.")
        .def("run", [lost_flags](const std::shared_ptr<LossDecoder> &d, GraphRegister &reg, const py::object &lost,
                                 const LossRun *resume, std::optional<size_t> max_attempts) {
                 LossRun r = d->run(reg, lost_flags(lost), resume, max_attempts ? *max_attempts : SIZE_MAX);
                 r.state.owner = d;
                 return r;
             }, py::arg("register"), py::arg("lost"), py::kw_only(), py::arg("resume") = nullptr,
             py::arg("max_attempts") = py::none(), R"doc(
            Perform the decoding on a register by measuring its code qubits, and return a Run.

            ``lost[v]`` says whether vertex v was lost, as ``ShotResult.lost`` reports it; a lost
            qubit is not measured. The register is changed: the qubits the decoder measures are
            measured. With ``resume``, a Run returned earlier for the same register, it carries on
            from there; with ``max_attempts``, it stops after that many more attempts. An
            arbitrary-basis target is not measured: it succeeds when it is not lost, and is left
            for you to measure in the arbitrary basis.

            Typically: ``shot = circuit.simulate_shot(seed)`` for a circuit of the encoder and
            HERALDED_ERASE, then ``decoder.run(shot.register, shot.lost)``. ``max_attempts=1``
            makes one attempt at a time. The Run's ``state`` is a State to step on from with
            any policy.
        )doc")
        .def("outcome_counts", &LossDecoder::outcome_counts,
             "The successful leaves of the decision tree: {(successes, losses): number of leaves}.")
        .def("success_leaves", &LossDecoder::success_leaves,
             "The successful leaves of the decision tree, as (succeeded, lost) lists of code-qubit vertices.")
        .def("success_polynomial", [](const LossDecoder &d) {
            py::dict out;
            for (const auto &[mono, c] : d.success_polynomial()) out[py::tuple(py::cast(mono))] = c;
            return out;
        }, R"doc(
            The probability of success as a multilinear polynomial in the per-qubit transmissions.

            Returns {monomial: coefficient}, where a monomial is a tuple of the code-qubit vertices
            whose transmissions it multiplies (the empty tuple is the constant term). Setting every
            transmission to eta gives success_probability(eta).
        )doc")
        .def("success_probability", [transmissions](const LossDecoder &d, const py::object &t) {
                 if (py::isinstance<py::float_>(t) || py::isinstance<py::int_>(t)) {
                     return d.success_probability(t.cast<double>());
                 }
                 return d.success_probability(transmissions(d, t));
             }, py::arg("transmission") = py::none(), R"doc(
            Exact probability of a successful logical measurement.

            `transmission` is the probability that a qubit is there: a float for every code
            qubit, or one per code qubit (in the order of code.qubits). Default: the decoder's own,
            or 1 (no loss) if it was built without one.
        )doc")
        .def("loss_distance", &LossDecoder::loss_distance, py::arg("max_losses") = py::none(), R"doc(
            The loss distance of this decoder: the fewest lost qubits that can make it fail.

            Any ``loss_distance() - 1`` losses are always tolerated, whichever qubits they hit.
            It belongs to the decoder, so to its basis and its policy (its method), not to the
            code. It is not GraphCode.distance, the least weight of a logical operator (the d
            of [[n, k, d]]). A code can tolerate more losses when measuring one logical Pauli
            than its distance suggests, and a different number for X, Y, Z and the arbitrary
            basis.

            With max_losses, returns None as soon as it knows the decoder survives every
            pattern of that many losses. It searches the decision tree with at most t losses
            for t = 0, 1, ..., about n^t decodings, so it is cheap when the answer is small.
        )doc")
        .def("break_even_loss", &LossDecoder::break_even_loss,
             "The physical loss rate below which the logical loss rate is lower, or None if there is none.")
        .def("__repr__", [](const LossDecoder &d) {
            std::string s = "graphsim.LossDecoder(basis='" + d.basis() + "', logical=" + std::to_string(d.logical());
            if (d.method() != "greedy") s += ", method='" + d.method() + "'";
            return s + ")";
        });
}
