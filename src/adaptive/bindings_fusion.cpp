// Python bindings for graphsim::FusionDecoder.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "adaptive/fusion_decoder.h"

namespace py = pybind11;
using namespace graphsim;

namespace {

FusionOutcome parse_outcome(const std::string &s) {
    if (s == "success") return FusionOutcome::Success;
    if (s == "fail") return FusionOutcome::Fail;
    if (s == "erased") return FusionOutcome::Erased;
    if (s == "lost") return FusionOutcome::Lost;
    throw py::value_error("An outcome is 'success', 'fail', 'erased' or 'lost', got '" + s + "'.");
}

std::string outcome_str(FusionOutcome o) {
    switch (o) {
    case FusionOutcome::Success: return "success";
    case FusionOutcome::Fail: return "fail";
    case FusionOutcome::Erased: return "erased";
    case FusionOutcome::Lost: return "lost";
    }
    return "?";
}

FusionBasis to_basis(const py::object &b) {
    if (py::isinstance<FusionBasis>(b)) return b.cast<FusionBasis>();
    return FusionBasis::parse(b.cast<std::string>());
}

// 'P' or 'Q', or the two Paulis a failure reads, such as "ZZ".
char to_failure(const FusionBasis &basis, const std::string &f) {
    if (f == "P" || f == std::string{basis.pa, basis.pb}) return 'P';
    if (f == "Q" || f == std::string{basis.qa, basis.qb}) return 'Q';
    // One letter, for a basis that reads the same Pauli on both qubits: "Z" for ZZ.
    if (f.size() == 1 && f[0] == basis.pa && f[0] == basis.pb) return 'P';
    if (f.size() == 1 && f[0] == basis.qa && f[0] == basis.qb) return 'Q';
    throw py::value_error("The failure basis of " + basis.name() + " is 'P' (" + std::string{basis.pa, basis.pb} +
                          ") or 'Q' (" + std::string{basis.qa, basis.qb} + "), got '" + f + "'.");
}

int to_block(const py::object &b) {
    if (py::isinstance<py::str>(b)) {
        const std::string s = b.cast<std::string>();
        if (s == "A" || s == "a") return 0;
        if (s == "B" || s == "b") return 1;
        throw py::value_error("The block is 'A' or 'B' (or 0 or 1), got '" + s + "'.");
    }
    return b.cast<int>();
}

char to_pauli(const std::string &p) {
    if (p.size() != 1) throw py::value_error("A Pauli is 'X', 'Y' or 'Z', got '" + p + "'.");
    return p[0];
}

// A number, or one per boost level.
template <class T>
using PerLevel = std::variant<T, std::vector<T>>;

std::vector<FusionLevel> to_levels(const PerLevel<int> &boost, const std::optional<PerLevel<double>> &p_fail,
                                   const PerLevel<double> &p_flip) {
    const std::vector<int> ks =
        std::holds_alternative<int>(boost) ? std::vector<int>{std::get<int>(boost)} : std::get<std::vector<int>>(boost);
    auto rates = [&](const PerLevel<double> &p, const char *name) {
        if (std::holds_alternative<double>(p)) return std::vector<double>(ks.size(), std::get<double>(p));
        const std::vector<double> &v = std::get<std::vector<double>>(p);
        if (v.size() != ks.size()) {
            throw py::value_error(std::string(name) + " needs one value per boost level (" + std::to_string(ks.size()) +
                                  "), got " + std::to_string(v.size()) + ".");
        }
        return v;
    };
    if (p_fail && std::holds_alternative<double>(*p_fail) && ks.size() > 1) {
        throw py::value_error("With several boost levels, p_fail needs one value per level.");
    }
    std::vector<double> fail;
    if (p_fail) {
        fail = rates(*p_fail, "p_fail");
    } else {
        // An impossible level is refused by the constructor.
        for (int k : ks) fail.push_back(std::ldexp(1.0, -1 - std::max(k, 0)));
    }
    const std::vector<double> flip = rates(p_flip, "p_flip");
    std::vector<FusionLevel> out;
    for (size_t i = 0; i < ks.size(); i++) out.push_back({ks[i], fail[i], flip[i]});
    return out;
}

template <class T>
py::object per_level(const FusionDecoder &d, T FusionLevel::*field) {
    const std::vector<FusionLevel> &ls = d.levels();
    if (ls.size() == 1) return py::cast(ls[0].*field);
    py::tuple out(ls.size());
    for (size_t i = 0; i < ls.size(); i++) out[i] = ls[i].*field;
    return out;
}

} // namespace

void bind_fusion(py::module_ &m) {
    py::class_<FusionBasis>(m, "FusionBasis", R"doc(
        A rotated Bell basis for a physical fusion: it measures P_a P_b and Q_a Q_b.

        Named "PaPb/QaQb": "XX/ZZ" is the usual type-II fusion, "XZ/ZX" measures
        X_a Z_b and Z_a X_b. A local Clifford before the fusion on each side turns one
        basis into another, so there are 6 x 6 = 36. Bases with the same pairing of
        Paulis (P_a with P_b, Q_a with Q_b, the third with the third) read the same
        parities; they differ in what a failure reads and which parity can flip.
    )doc")
        .def(py::init(&FusionBasis::parse), py::arg("name"))
        .def_static("all", [] {
            std::vector<std::string> out;
            for (const FusionBasis &b : FusionBasis::all()) out.push_back(b.name());
            return out;
        }, "The names of the 36 bases, starting with 'XX/ZZ'.")
        .def_property_readonly("name", &FusionBasis::name)
        .def_property_readonly("pa", [](const FusionBasis &b) { return std::string(1, b.pa); })
        .def_property_readonly("qa", [](const FusionBasis &b) { return std::string(1, b.qa); })
        .def_property_readonly("pb", [](const FusionBasis &b) { return std::string(1, b.pb); })
        .def_property_readonly("qb", [](const FusionBasis &b) { return std::string(1, b.qb); })
        .def("partner", [](const FusionBasis &b, const std::string &p) { return std::string(1, b.partner(to_pauli(p))); },
             py::arg("pauli"), "The Pauli on b that this basis pairs with `pauli` on a.")
        .def(py::self == py::self)
        .def("__hash__", [](const FusionBasis &b) { return py::hash(py::str(b.name())); })
        .def("__repr__", [](const FusionBasis &b) { return "graphsim.FusionBasis('" + b.name() + "')"; })
        .def("__str__", &FusionBasis::name);

    py::class_<FusionDecoder> decoder(m, "FusionDecoder", R"doc(
        Loss-tolerant logical fusion of two graph codes: a logical Bell measurement.

        The goal is both logical parities X_a X_b and Z_a Z_b of the logical qubits of
        code_a and code_b, from physical fusions between their code qubits and
        single-qubit measurements, as in Bell, Pettersson and Paesani, PRX Quantum 4,
        020328 (2023), Sec. V. A physical fusion of a (in A) with b (in B) in a
        FusionBasis "PaPb/QaQb" can

        - succeed: both parities P_a P_b and Q_a Q_b are read;
        - fail (p_fail): the failure basis, chosen before the attempt, is read on each
          qubit: P_a and P_b (failure 'P') or Q_a and Q_b ('Q');
        - be erased (p_erase, or an ancilla photon of a boosted fusion lost), or lose a photon
          on either side (1 - eta_a eta_b): both qubits are gone;
        - flip (p_flip): both parities are read but the one the failure basis does not
          read is wrong (failure in Z leaves only XX exposed).

        A parity is known once the parity times a stabilizer of the two codes is a
        product of what was measured: a GF(2) solve in the stabilizer generators,
        polynomial in the number of qubits. Flips are errors, not losses: they do not
        change which parities are known. A stabilizer of the two codes that was measured
        is a check on them, and the readout corrects the most likely flips given the
        checks. ``flip_weight`` makes the policy look for checks and reject doubtful results.

        Qubits are named by block and vertex: fusions take a vertex of code_a and one of
        code_b, measurements a block ('A' or 'B') and a vertex. Transmissions are one per
        code qubit, code_a's (in the order of code_a.qubits) then code_b's, or one float.
    )doc");

    py::class_<FusionAction>(decoder, "Action", "A fusion of two code qubits, or a single-qubit measurement.")
        .def_static("fuse", [](VertexIndex a, VertexIndex b, const py::object &basis, const std::string &failure,
                              int boost) {
            const FusionBasis fb = to_basis(basis);
            return FusionAction::fuse(a, b, fb, to_failure(fb, failure), boost);
        }, py::arg("a"), py::arg("b"), py::arg("basis") = "XX/ZZ", py::arg("failure") = "P", py::arg("boost") = 0)
        .def_static("measure", [](const py::object &block, VertexIndex qubit, const std::string &pauli) {
            return FusionAction::measure(to_block(block), qubit, to_pauli(pauli));
        }, py::arg("block"), py::arg("qubit"), py::arg("pauli"))
        .def_readonly("is_fusion", &FusionAction::is_fusion)
        .def_property_readonly("a", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.a) : py::none();
        }, "Fusion: the vertex of code A.")
        .def_property_readonly("b", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.b) : py::none();
        }, "Fusion: the vertex of code B.")
        .def_property_readonly("basis", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.basis) : py::none();
        }, "Fusion: the FusionBasis.")
        .def_property_readonly("failure", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.failure_paulis()) : py::none();
        }, "Fusion: the Paulis a failure reads on a and b, e.g. 'ZZ'.")
        .def_property_readonly("boost", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.boost) : py::none();
        }, "Fusion: the boost level, 0 for no ancilla photons.")
        .def_property_readonly("flippable", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::cast(x.flippable_parity()) : py::none();
        }, "Fusion: the parity a flip makes wrong (the one a failure does not read), e.g. 'XX'.")
        .def_property_readonly("block", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::none() : py::cast(std::string(x.block ? "B" : "A"));
        }, "Measurement: 'A' or 'B'.")
        .def_property_readonly("qubit", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::none() : py::cast(x.qubit);
        }, "Measurement: the vertex.")
        .def_property_readonly("pauli", [](const FusionAction &x) -> py::object {
            return x.is_fusion ? py::none() : py::cast(std::string(1, x.pauli));
        }, "Measurement: 'X', 'Y' or 'Z'.")
        .def(py::self == py::self)
        .def("__hash__", [](const FusionAction &x) { return py::hash(py::str(x.str())); })
        .def("__repr__", &FusionAction::str);

    py::class_<FusionState>(decoder, "State", R"doc(
        Where a fusion decoding has got to: which code qubits are lost, measured or fused.

        A value: fuse, measure and apply return a new State. Get the first from
        FusionDecoder.initial_state().
    )doc")
        .def_property_readonly("success", &FusionState::success, "Both X_a X_b and Z_a Z_b are known: the logical fusion succeeded.")
        .def_property_readonly("xx_recovered", &FusionState::xx_recovered, "X_a X_b is known.")
        .def_property_readonly("zz_recovered", &FusionState::zz_recovered, "Z_a Z_b is known.")
        .def_property_readonly("possible", &FusionState::possible,
             "Whether some way to finish could still succeed. False means no policy can succeed from here.")
        .def_property_readonly("terminal", &FusionState::terminal, "success, or not possible: nothing is left to decide. With a flip_weight (and p_flip > 0), a\n"
             "success is terminal only once every qubit is used, as more fusions can add checks.")
        .def("key", [](const FusionState &s) {
            const FusionState::Key k = s.key();
            py::tuple pairs(k.pairs.size());
            for (size_t i = 0; i < k.pairs.size(); i++) {
                const auto &p = k.pairs[i];
                pairs[i] = py::make_tuple(p[0], p[1], p[2], p[3], bool(p[4]), p[5]);
            }
            return py::make_tuple(k.lost, k.x, k.z, pairs);
        }, R"doc(
            The state as a hashable tuple: bit masks over the code qubits of A then B (lost, and
            the X and Z parts of the single-qubit measurements), then the fused pairs, each with
            the pairing of its basis, the Pauli a failure would have read on a (0, 1, 2 for X, Y,
            Z), whether it flipped, and its boost level (0 if fusions never flip, as the level then
            makes no difference). Equal keys mean equal states, whatever the order of the actions. For memo tables.
        )doc")
        .def("fuse", [](const FusionState &s, VertexIndex a, VertexIndex b, const py::object &basis,
                        const std::string &failure, const std::string &outcome, bool flipped,
                        std::optional<int> boost) {
            const FusionBasis fb = to_basis(basis);
            return s.fuse(a, b, fb, to_failure(fb, failure), parse_outcome(outcome), flipped, boost);
        }, py::arg("a"), py::arg("b"), py::arg("basis") = "XX/ZZ", py::arg("failure") = "P", py::kw_only(),
             py::arg("outcome") = "success", py::arg("flipped") = false, py::arg("boost") = py::none(), R"doc(
            The state after fusing vertex a of code A with vertex b of code B.

            ``failure`` is 'P' or 'Q', or the Paulis it reads ('ZZ', or 'Z' when both are Z); ``outcome`` is
            'success', 'fail', 'erased' or 'lost'; ``flipped`` marks a successful fusion
            whose flippable parity was read wrong; ``boost`` is one of the decoder's boost
            levels (default: its lowest).
        )doc")
        .def("measure", [](const FusionState &s, const py::object &block, VertexIndex qubit,
                           const std::string &pauli, bool arrived) {
            return s.measure(to_block(block), qubit, to_pauli(pauli), arrived);
        }, py::arg("block"), py::arg("qubit"), py::arg("pauli"), py::kw_only(), py::arg("arrived") = true,
             "The state after measuring a code qubit ('A' or 'B', vertex) in a Pauli, or finding it lost.")
        .def("apply", [](const FusionState &s, const FusionAction &a, const py::object &outcome, bool flipped) {
            FusionOutcome o;
            if (py::isinstance<py::bool_>(outcome)) {
                o = outcome.cast<bool>() ? FusionOutcome::Success : FusionOutcome::Lost;
            } else {
                o = parse_outcome(outcome.cast<std::string>());
            }
            return s.apply(a, o, flipped);
        }, py::arg("action"), py::arg("outcome"), py::kw_only(), py::arg("flipped") = false,
             "The state after an Action: outcome 'success', 'fail', 'erased' or 'lost' (or True/False for a\n"
             "measurement).")
        .def("actions", &FusionState::actions, R"doc(
            Every action allowed here: each untouched qubit in X, Y and Z, and each pair of
            untouched qubits (a in A, b in B) in each of the decoder's bases and failure bases
            (one per distinct pairing and failure), at each of its boost levels. Empty once terminal.
        )doc")
        .def_property_readonly("history", [](const FusionState &s) {
            py::list out;
            for (const FusionEvent &e : s.history()) out.append(py::make_tuple(e.action, outcome_str(e.outcome), e.flipped));
            return out;
        }, "The actions so far, as (Action, outcome, flipped).")
        .def_property_readonly("lost", [](const FusionState &s) {
            py::list out;
            for (const auto &[block, v] : s.lost()) out.append(py::make_tuple(block ? "B" : "A", v));
            return out;
        }, "The code qubits found lost or erased, as ('A' or 'B', vertex).")
        .def_property_readonly("num_fusions", &FusionState::num_fusions, "The number of successful fusions.")
        .def("circuit", &FusionState::circuit, py::arg("offset_b") = py::none(), R"doc(
            The decoding's measurements as a Circuit (valid Stim).

            Each successful fusion is one MPP of P_a P_b then Q_a Q_b, each failed fusion and
            each measurement an MX, MY or M; lost qubits are not measured. Vertex v of code A is
            qubit v and vertex v of code B is qubit offset_b + v (default: the number of vertices
            of code A's register). Noiseless: flips are not in it.
        )doc")
        .def("logical_outcomes", &FusionState::logical_outcomes, py::arg("results"), R"doc(
            After success: the logical parities (X_a X_b, Z_a Z_b) as bits (0 for +1).

            ``results`` are the result bits of circuit()'s measurements, in record order. The
            most likely flips given the checks are corrected.
        )doc")
        .def("logical_operators", &FusionState::logical_operators,
             "After success: the operators read for X_a X_b and Z_a Z_b, each the parity times a stabilizer,\n"
             "over the code qubits of A then B.")
        .def("checks", &FusionState::checks, R"doc(
            After success: the checks on flips, as signed Pauli strings over the code qubits of A then B.

            Each is a stabilizer of the two codes that was measured and that some flip could
            change, so it must read +1. They are independent; at most 12 are used.
        )doc")
        .def("confidence", [](const FusionState &s, const std::optional<std::vector<int>> &results) {
            return results ? s.confidence(*results) : s.confidence();
        }, py::arg("results") = py::none(), R"doc(
            After success: the probability that the corrected parities are right, given the checks.

            The checks' values come from ``results``, the result bits of circuit()'s
            measurements, or without them from the flips marked in this state.
        )doc")
        .def_property_readonly("accepted", &FusionState::accepted,
             "success, and confidence() is at least w / (1 + w) for the decoder's flip_weight w.")
        .def_property_readonly("logical_error", &FusionState::logical_error,
             "After success: whether the corrected parities are still wrong, given the flips marked in this state.")
        .def("__repr__", &FusionState::str);

    auto transmissions = [](const FusionDecoder &d, const py::object &t) -> std::vector<double> {
        const size_t N = d.code_a().n() + d.code_b().n();
        if (t.is_none()) {
            if (!d.transmission().empty()) return d.transmission();
            return std::vector<double>(N, 1.0);
        }
        if (py::isinstance<py::float_>(t) || py::isinstance<py::int_>(t)) return std::vector<double>(N, t.cast<double>());
        return t.cast<std::vector<double>>();
    };

    decoder
        .def(py::init([](const GraphCode &a, const std::optional<GraphCode> &b, const std::optional<PerLevel<double>> &p_fail, double p_erase,
                         const PerLevel<double> &p_flip, const py::object &t, const std::string &method,
                         const std::optional<std::vector<std::string>> &bases,
                         const std::optional<std::vector<std::pair<VertexIndex, VertexIndex>>> &pairs, double flip_weight,
                         const PerLevel<int> &boost, std::optional<double> ancilla) {
                 const GraphCode &cb = b ? *b : a;
                 std::vector<double> tr;
                 if (!t.is_none()) {
                     if (py::isinstance<py::float_>(t) || py::isinstance<py::int_>(t)) {
                         tr.assign(a.n() + cb.n(), t.cast<double>());
                     } else {
                         tr = t.cast<std::vector<double>>();
                     }
                 }
                 return FusionDecoder(a, cb, to_levels(boost, p_fail, p_flip), p_erase, tr, method, bases ? *bases : std::vector<std::string>{},
                                      pairs ? *pairs : std::vector<std::pair<VertexIndex, VertexIndex>>{}, flip_weight,
                                      ancilla);
             }),
             py::arg("code_a"), py::arg("code_b") = py::none(), py::kw_only(), py::arg("p_fail") = py::none(),
             py::arg("p_erase") = 0.0, py::arg("p_flip") = 0.0, py::arg("transmission") = py::none(),
             py::arg("method") = "greedy", py::arg("bases") = py::none(), py::arg("pairs") = py::none(),
             py::arg("flip_weight") = 0.0, py::arg("boost") = 0, py::arg("ancilla_transmission") = py::none(),
             R"doc(
            A decoder for the logical fusion of code_a with code_b (default: a copy of code_a).

            p_fail, p_erase and p_flip are the probabilities that an attempt whose photons
            all arrive fails, is erased or flips. ``transmission`` is what the decoder plans
            for (greedy ranks by it; transversal and optimal are optimized at it; default 1).

            ``boost`` is the boost level k of every fusion, or a list of levels, such as [0, 1], from
            which the policy chooses for each fusion. With a list, ``p_fail`` and ``p_flip`` can be
            lists too, one per level. At k > 0 a fusion takes 2^(k+1) - 2 ancilla photons, and is
            erased if any of them is lost. ``p_fail`` defaults to the ideal
            2^-(k+1): 0.5 without boosting, 0.25 at level 1 (two ancillas), 0.125 at level 2 (six).
            ``ancilla_transmission`` is the transmission of each ancilla photon. By default it
            follows the two photons being fused (their geometric mean), at whatever transmission a
            method is called with.

            ``method``:

            - 'greedy' (default): look for the most likely way to finish, one more fusion
              of any pair in any allowed basis plus single-qubit measurements; fuse first,
              then measure, and plan again after every loss or failure. The failure basis
              of each fusion is the one whose failure leaves the best plan.
            - 'bell_fixed_pair': Bell et al.'s adaptive fusion. Only the pairs in ``pairs``
              (default: the i-th code qubit of A with the i-th of B) are fused, in XX/ZZ,
              and a failure leaves X, Y or Z on both; a plan's cost is the number of qubits
              left to measure, a new fusion counting one.
            - 'transversal': Bell et al.'s non-adaptive fusion: fuse every pair, with the
              failure basis of each chosen in advance (exhaustive search) to maximize the
              success probability at ``transmission``.
            - 'optimal': the best adaptive policy at ``transmission``, by dynamic
              programming. Exponential: at most 8 code qubits in the two codes together.

            ``bases`` restricts the fusion bases, by name (default: all 36 for greedy and
            optimal, ['XX/ZZ', 'YY/XX'] for bell_fixed_pair and transversal, which lets a
            failure read X, Y or Z on both qubits).

            ``flip_weight`` is how many correct logical fusions one wrong one costs. At 0
            (default) the policy plans for losses alone. At w > 0 it plans for
            P(correct) - w P(wrong): it spends spare qubits on checks and rejects a result whose
            confidence is below w / (1 + w). 'transversal' and 'optimal' maximize that exactly;
            'greedy' and 'bell_fixed_pair' look one step ahead.
        )doc")
        .def_property_readonly("code_a", &FusionDecoder::code_a)
        .def_property_readonly("code_b", &FusionDecoder::code_b)
        .def_property_readonly("p_fail", [](const FusionDecoder &d) { return per_level(d, &FusionLevel::p_fail); },
                               "A float, or with several boost levels a tuple with one per level.")
        .def_property_readonly("p_erase", &FusionDecoder::p_erase)
        .def_property_readonly("p_flip", [](const FusionDecoder &d) { return per_level(d, &FusionLevel::p_flip); },
                               "A float, or with several boost levels a tuple with one per level.")
        .def_property_readonly("flip_weight", &FusionDecoder::flip_weight)
        .def_property_readonly("boost", [](const FusionDecoder &d) { return per_level(d, &FusionLevel::boost); },
                               "The boost level of every fusion, or a tuple of the levels the policy chooses from.")
        .def_property_readonly("ancilla_transmission", &FusionDecoder::ancilla_transmission,
                               "The transmission of each ancilla photon, or None if it follows the fused photons.")
        .def_property_readonly("method", &FusionDecoder::method)
        .def_property_readonly("bases", &FusionDecoder::bases, "The allowed fusion bases, by name.")
        .def_property_readonly("pairs", &FusionDecoder::pairs,
                               "The pairs bell_fixed_pair and transversal fuse, as (vertex of A, vertex of B).")
        .def_property_readonly("transmission", [](const FusionDecoder &d) -> py::object {
            if (d.transmission().empty()) return py::none();
            return py::cast(d.transmission());
        }, "The transmission the decoder was built for, or None.")
        .def("transversal_fusions", &FusionDecoder::transversal_fusions,
             "Transversal: the fusion of each pair, with the failure basis the search chose.")
        .def("initial_state", &FusionDecoder::initial_state, "The state before any attempt.")
        .def("next_action", &FusionDecoder::next_action, py::arg("state"),
             "What the policy does next from `state`, or None when the decoding has ended.")
        .def("branches", [transmissions](const FusionDecoder &d, const FusionState &s, const FusionAction &a,
                                         const py::object &t) { return d.branches(s, a, transmissions(d, t)); },
             py::arg("state"), py::arg("action"), py::arg("transmission") = py::none(), R"doc(
            What can come of ``action`` from ``state``: a list of (probability, State).

            The probabilities sum to 1; an outcome of probability 0 is left out. A fusion
            succeeds, flips, fails, is erased (also by a lost ancilla) or loses a photon, at the
            decoder's p_fail, p_erase and p_flip; a measurement finds its qubit or not. ``transmission`` is a float or one
            per code qubit, A's then B's (default: the decoder's own, or 1).
        )doc")
        .def("sample", [transmissions](const FusionDecoder &d, const py::object &t, uint64_t seed) {
                 return d.sample(transmissions(d, t), seed);
             }, py::arg("transmission") = py::none(), py::kw_only(), py::arg("seed") = 0,
             "Decode once with random outcomes, and return the final State. Reproducible from the seed.")
        .def("sample_shots", [transmissions](const FusionDecoder &d, const py::object &t, size_t shots, uint64_t seed,
                                             uint64_t first_shot) {
                 const std::vector<uint8_t> r = d.sample_shots(transmissions(d, t), shots, seed, first_shot);
                 py::array_t<uint8_t> out(r.size());
                 std::copy(r.begin(), r.end(), out.mutable_data());
                 return out;
             }, py::arg("transmission"), py::arg("shots"), py::kw_only(), py::arg("seed") = 0, py::arg("first_shot") = 0,
             R"doc(
            Monte Carlo: per shot 0 (failed), 1 (succeeded), 2 (succeeded, but a parity is
            wrong even after correction) or 3 (rejected: see State.accepted), as a uint8 array.

            Shot i is ``sample(transmission, seed=FusionDecoder.shot_seed(seed, first_shot + i))``,
            so batches split with ``first_shot`` give the same shots, on every machine.
        )doc")
        .def_static("shot_seed", &FusionDecoder::shot_seed, py::arg("seed"), py::arg("shot"))
        .def("probabilities", [transmissions](const FusionDecoder &d, const py::object &t) {
                 const FusionDecoder::Probabilities p = d.probabilities(transmissions(d, t));
                 py::dict out;
                 out["success"] = p.success;
                 out["correct"] = p.correct;
                 out["wrong"] = p.wrong;
                 out["xx"] = p.xx;
                 out["zz"] = p.zz;
                 return out;
             }, py::arg("transmission") = py::none(), R"doc(
            Exact probabilities, by walking the policy's decision tree.

            Returns {'success': both parities known, 'correct': accepted with the right parities,
            'wrong': accepted with a wrong one, 'xx': X_a X_b known at the end, 'zz': Z_a Z_b
            known at the end}; success - correct - wrong is rejected. The cost grows
            exponentially with the number of qubits; use sample_shots for large codes.
        )doc")
        .def("success_probability", [transmissions](const FusionDecoder &d, const py::object &t) {
                 return d.probabilities(transmissions(d, t)).success;
             }, py::arg("transmission") = py::none(), "probabilities(transmission)['success'].")
        .def("__repr__", [](const FusionDecoder &d) {
            auto show = [](const py::object &x) { return py::repr(x).cast<std::string>(); };
            return "graphsim.FusionDecoder(method='" + d.method() + "', p_fail=" + show(per_level(d, &FusionLevel::p_fail)) +
                   ", p_erase=" + show(py::float_(d.p_erase())) +
                   ", p_flip=" + show(per_level(d, &FusionLevel::p_flip)) +
                   (d.levels().size() > 1 || d.levels()[0].boost ? ", boost=" + show(per_level(d, &FusionLevel::boost))
                                                                 : "") + ")";
        });
}
