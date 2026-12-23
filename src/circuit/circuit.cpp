// circuit.cpp
//
// Parsing, printing and execution of Stim-compatible circuits on a
// GraphRegister. See circuit.h.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "circuit/circuit.h"
#include "core/neighborset.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace graphsim {

namespace {

enum class Kind {
    UNITARY1,       // single-qubit Clifford
    UNITARY2,       // two-qubit Clifford on pairs of targets
    MEASURE,        // M, MX, MY
    RESET,          // R, RX, RY
    MEASURE_RESET,  // MR, MRX, MRY
    PAIR_MEASURE,   // MXX, MYY, MZZ
    MPP,            // Pauli product measurement
    PAULI_NOISE1,   // X_ERROR, Y_ERROR, Z_ERROR, DEPOLARIZE1, PAULI_CHANNEL_1
    PAULI_NOISE2,   // DEPOLARIZE2, PAULI_CHANNEL_2
    CORRELATED,     // E / CORRELATED_ERROR
    ELSE_CORRELATED,
    HERALDED_ERASE,
    HERALDED_PAULI1,
    DETECTOR,
    OBSERVABLE,
    QUBIT_COORDS,
    SHIFT_COORDS,
    TICK,
    REPEAT,
};

constexpr int ANY = -1;

struct GateInfo {
    const char *name;
    Kind kind;
    char basis;       // measurement / reset / error basis, or 0
    int min_args;
    int max_args;     // ANY for unbounded
    bool fusable;     // Stim merges consecutive copies into one instruction
    const char *word; // UNITARY1: the gate as a sequence of H and S, in time order
};

// Each single-qubit Clifford is written as H and S gates applied left to
// right, equal to Stim's gate up to global phase. Found by search with
// stim.Tableau; checked by tests/test_circuit.py.
const GateInfo GATES[] = {
    {"I", Kind::UNITARY1, 0, 0, 0, true, ""},
    {"X", Kind::UNITARY1, 'X', 0, 0, true, "HSSH"},
    {"Y", Kind::UNITARY1, 'Y', 0, 0, true, "HSSHSS"},
    {"Z", Kind::UNITARY1, 'Z', 0, 0, true, "SS"},
    {"H", Kind::UNITARY1, 0, 0, 0, true, "H"},
    {"H_XY", Kind::UNITARY1, 0, 0, 0, true, "HSSHS"},
    {"H_YZ", Kind::UNITARY1, 0, 0, 0, true, "HSHSS"},
    {"H_NXY", Kind::UNITARY1, 0, 0, 0, true, "SHSSH"},
    {"H_NXZ", Kind::UNITARY1, 0, 0, 0, true, "SSHSS"},
    {"H_NYZ", Kind::UNITARY1, 0, 0, 0, true, "SHSSS"},
    {"S", Kind::UNITARY1, 0, 0, 0, true, "S"},
    {"S_DAG", Kind::UNITARY1, 0, 0, 0, true, "SSS"},
    {"SQRT_X", Kind::UNITARY1, 0, 0, 0, true, "HSH"},
    {"SQRT_X_DAG", Kind::UNITARY1, 0, 0, 0, true, "SHS"},
    {"SQRT_Y", Kind::UNITARY1, 0, 0, 0, true, "SSH"},
    {"SQRT_Y_DAG", Kind::UNITARY1, 0, 0, 0, true, "HSS"},
    {"C_XYZ", Kind::UNITARY1, 0, 0, 0, true, "HSHS"},
    {"C_ZYX", Kind::UNITARY1, 0, 0, 0, true, "HS"},
    {"C_NXYZ", Kind::UNITARY1, 0, 0, 0, true, "HSHSSS"},
    {"C_XNYZ", Kind::UNITARY1, 0, 0, 0, true, "SH"},
    {"C_XYNZ", Kind::UNITARY1, 0, 0, 0, true, "SHSS"},
    {"C_NZYX", Kind::UNITARY1, 0, 0, 0, true, "HSHSSH"},
    {"C_ZNYX", Kind::UNITARY1, 0, 0, 0, true, "HSSS"},
    {"C_ZYNX", Kind::UNITARY1, 0, 0, 0, true, "SSHS"},

    {"CX", Kind::UNITARY2, 'X', 0, 0, true, nullptr},
    {"CY", Kind::UNITARY2, 'Y', 0, 0, true, nullptr},
    {"CZ", Kind::UNITARY2, 'Z', 0, 0, true, nullptr},
    {"SWAP", Kind::UNITARY2, 'S', 0, 0, true, nullptr},

    {"M", Kind::MEASURE, 'Z', 0, 1, true, nullptr},
    {"MX", Kind::MEASURE, 'X', 0, 1, true, nullptr},
    {"MY", Kind::MEASURE, 'Y', 0, 1, true, nullptr},
    {"R", Kind::RESET, 'Z', 0, 0, true, nullptr},
    {"RX", Kind::RESET, 'X', 0, 0, true, nullptr},
    {"RY", Kind::RESET, 'Y', 0, 0, true, nullptr},
    {"MR", Kind::MEASURE_RESET, 'Z', 0, 1, true, nullptr},
    {"MRX", Kind::MEASURE_RESET, 'X', 0, 1, true, nullptr},
    {"MRY", Kind::MEASURE_RESET, 'Y', 0, 1, true, nullptr},
    {"MXX", Kind::PAIR_MEASURE, 'X', 0, 1, true, nullptr},
    {"MYY", Kind::PAIR_MEASURE, 'Y', 0, 1, true, nullptr},
    {"MZZ", Kind::PAIR_MEASURE, 'Z', 0, 1, true, nullptr},
    {"MPP", Kind::MPP, 0, 0, 1, true, nullptr},

    {"X_ERROR", Kind::PAULI_NOISE1, 'X', 1, 1, true, nullptr},
    {"Y_ERROR", Kind::PAULI_NOISE1, 'Y', 1, 1, true, nullptr},
    {"Z_ERROR", Kind::PAULI_NOISE1, 'Z', 1, 1, true, nullptr},
    {"DEPOLARIZE1", Kind::PAULI_NOISE1, 'D', 1, 1, true, nullptr},
    {"PAULI_CHANNEL_1", Kind::PAULI_NOISE1, 'P', 3, 3, true, nullptr},
    {"DEPOLARIZE2", Kind::PAULI_NOISE2, 'D', 1, 1, true, nullptr},
    {"PAULI_CHANNEL_2", Kind::PAULI_NOISE2, 'P', 15, 15, true, nullptr},
    {"E", Kind::CORRELATED, 0, 1, 1, false, nullptr},
    {"ELSE_CORRELATED_ERROR", Kind::ELSE_CORRELATED, 0, 1, 1, false, nullptr},
    {"HERALDED_ERASE", Kind::HERALDED_ERASE, 0, 1, 1, true, nullptr},
    {"HERALDED_PAULI_CHANNEL_1", Kind::HERALDED_PAULI1, 0, 4, 4, true, nullptr},

    {"DETECTOR", Kind::DETECTOR, 0, 0, ANY, false, nullptr},
    {"OBSERVABLE_INCLUDE", Kind::OBSERVABLE, 0, 1, 1, false, nullptr},
    {"QUBIT_COORDS", Kind::QUBIT_COORDS, 0, 0, ANY, false, nullptr},
    {"SHIFT_COORDS", Kind::SHIFT_COORDS, 0, 0, ANY, false, nullptr},
    {"TICK", Kind::TICK, 0, 0, 0, false, nullptr},
    {"REPEAT", Kind::REPEAT, 0, 0, 0, false, nullptr},
};

const std::map<std::string, std::string> ALIASES = {
    {"CNOT", "CX"},   {"ZCX", "CX"},        {"ZCY", "CY"},
    {"ZCZ", "CZ"},    {"MZ", "M"},          {"RZ", "R"},
    {"MRZ", "MR"},    {"H_XZ", "H"},        {"SQRT_Z", "S"},
    {"SQRT_Z_DAG", "S_DAG"},                {"CORRELATED_ERROR", "E"},
};

const GateInfo *find_gate(const std::string &canonical) {
    for (const GateInfo &g : GATES) {
        if (canonical == g.name) return &g;
    }
    return nullptr;
}

const GateInfo &gate_info(const std::string &name) {
    // Instructions hold canonical names, so this finds nearly every lookup.
    static const auto by_name = [] {
        std::unordered_map<std::string, const GateInfo *> m;
        for (const GateInfo &g : GATES) m.emplace(g.name, &g);
        return m;
    }();
    auto it = by_name.find(name);
    return it != by_name.end() ? *it->second : *find_gate(canonical_gate_name(name));
}

std::string upper(std::string s) {
    for (char &c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}

std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r");
    return s.substr(a, b - a + 1);
}

// Shortest text that parses back to the same double, e.g. "0.1" or "1e-05",
// matching Stim's output. (std::to_chars for doubles needs macOS 13.3.)
std::string format_double(double x) {
    char buf[64];
    for (int precision = 1; precision <= 17; precision++) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, x);
        if (std::strtod(buf, nullptr) == x) break;
    }
    return buf;
}

double parse_double(const std::string &s) {
    std::string t = trim(s);
    if (t.empty()) throw std::invalid_argument("Empty argument in parentheses.");
    char *end = nullptr;
    double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || std::isnan(v)) {
        throw std::invalid_argument("Not a number: '" + t + "'.");
    }
    return v;
}

uint64_t parse_uint(const std::string &s, const std::string &what) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](char c) { return std::isdigit((unsigned char)c); })) {
        throw std::invalid_argument("Expected a non-negative integer for " + what + ", got '" + s + "'.");
    }
    uint64_t v = 0;
    for (char c : s) {
        uint64_t digit = (uint64_t)(c - '0');
        if (v > (UINT64_MAX - digit) / 10) {
            throw std::invalid_argument("Integer out of range for " + what + ": '" + s + "'.");
        }
        v = v * 10 + digit;
    }
    return v;
}

bool is_probability(double p) { return p >= 0 && p <= 1; }

void check_probabilities(const std::string &name, const std::vector<double> &args) {
    double total = 0;
    for (double p : args) {
        if (!is_probability(p)) {
            throw std::invalid_argument(name + " takes probabilities in [0, 1], got " + format_double(p) + ".");
        }
        total += p;
    }
    if (total > 1 + 1e-12) {
        throw std::invalid_argument(name + " probabilities add up to more than 1.");
    }
}

[[noreturn]] void bad_target(const std::string &name, const GateTarget &t) {
    throw std::invalid_argument("Target " + t.str() + " is not valid for " + name + ".");
}

void validate(const Instruction &ins) {
    const GateInfo &g = gate_info(ins.name);
    const std::string &name = ins.name;
    int n_args = (int)ins.args.size();
    if (n_args < g.min_args || (g.max_args != ANY && n_args > g.max_args)) {
        std::string want = g.min_args == g.max_args ? std::to_string(g.min_args)
                           : g.max_args == ANY      ? "at least " + std::to_string(g.min_args)
                                                    : std::to_string(g.min_args) + " to " + std::to_string(g.max_args);
        throw std::invalid_argument(name + " takes " + want + " parens arguments, got " + std::to_string(n_args) + ".");
    }

    auto qubits_only = [&](bool allow_inverted) {
        for (const GateTarget &t : ins.targets) {
            if (t.kind != GateTarget::QUBIT || (t.inverted && !allow_inverted)) bad_target(name, t);
        }
    };
    auto pairs = [&]() {
        if (ins.targets.size() % 2 != 0) {
            throw std::invalid_argument(name + " needs an even number of targets (it acts on pairs).");
        }
        for (size_t i = 0; i < ins.targets.size(); i += 2) {
            if (ins.targets[i].value == ins.targets[i + 1].value) {
                throw std::invalid_argument(name + " needs two different qubits in each pair, got " +
                                            std::to_string(ins.targets[i].value) + " twice.");
            }
        }
    };

    switch (g.kind) {
    case Kind::UNITARY1:
    case Kind::RESET:
    case Kind::QUBIT_COORDS:
        qubits_only(false);
        break;
    case Kind::UNITARY2:
        if (g.basis == 'S') {
            qubits_only(false);
        } else {
            // Classical feedback, as in Stim: a measurement record target can
            // be the control of CX or CY, or either side of CZ.
            for (size_t i = 0; i < ins.targets.size(); i++) {
                const GateTarget &t = ins.targets[i];
                bool rec_ok = i % 2 == 0 || g.basis == 'Z';
                if (t.inverted || !(t.kind == GateTarget::QUBIT || (t.kind == GateTarget::REC && rec_ok))) {
                    bad_target(name, t);
                }
                if (i % 2 == 1 && t.kind == GateTarget::REC && ins.targets[i - 1].kind == GateTarget::REC) {
                    throw std::invalid_argument(name + " needs a qubit in each pair, got " +
                                                ins.targets[i - 1].str() + " and " + t.str() + ".");
                }
            }
        }
        pairs();
        break;
    case Kind::MEASURE:
    case Kind::MEASURE_RESET:
        qubits_only(true);
        if (n_args) check_probabilities(name, ins.args);
        break;
    case Kind::PAIR_MEASURE:
        qubits_only(true);
        pairs();
        if (n_args) check_probabilities(name, ins.args);
        break;
    case Kind::MPP: {
        if (n_args) check_probabilities(name, ins.args);
        bool expect_pauli = true;
        std::set<int64_t> seen;
        for (const GateTarget &t : ins.targets) {
            if (t.kind == GateTarget::COMBINER) {
                if (expect_pauli) throw std::invalid_argument("MPP has a misplaced '*'.");
                expect_pauli = true;
            } else if (t.kind == GateTarget::PAULI) {
                if (!expect_pauli) seen.clear();  // a new product starts
                if (!seen.insert(t.value).second) {
                    throw std::invalid_argument("MPP products with a repeated qubit (" + std::to_string(t.value) +
                                                ") are not supported by GraphSim.");
                }
                expect_pauli = false;
            } else {
                bad_target(name, t);
            }
        }
        if (!ins.targets.empty() && expect_pauli) throw std::invalid_argument("MPP ends with '*'.");
        break;
    }
    case Kind::PAULI_NOISE1:
        qubits_only(false);
        check_probabilities(name, ins.args);
        if (g.basis == 'D' && ins.args[0] > 0.75) {
            throw std::invalid_argument("DEPOLARIZE1 probability must be at most 3/4.");
        }
        break;
    case Kind::PAULI_NOISE2:
        qubits_only(false);
        pairs();
        check_probabilities(name, ins.args);
        if (g.basis == 'D' && ins.args[0] > 15.0 / 16.0) {
            throw std::invalid_argument("DEPOLARIZE2 probability must be at most 15/16.");
        }
        break;
    case Kind::CORRELATED:
    case Kind::ELSE_CORRELATED:
        check_probabilities(name, ins.args);
        for (const GateTarget &t : ins.targets) {
            if (t.kind != GateTarget::PAULI || t.inverted) bad_target(name, t);
        }
        break;
    case Kind::HERALDED_ERASE:
    case Kind::HERALDED_PAULI1:
        qubits_only(false);
        check_probabilities(name, ins.args);
        break;
    case Kind::DETECTOR:
    case Kind::OBSERVABLE:
        for (const GateTarget &t : ins.targets) {
            if (t.kind != GateTarget::REC) bad_target(name, t);
        }
        if (g.kind == Kind::OBSERVABLE) {
            double k = ins.args[0];
            if (k < 0 || k != std::floor(k) || k > 1e9) {
                throw std::invalid_argument("OBSERVABLE_INCLUDE takes a non-negative integer index.");
            }
        }
        break;
    case Kind::SHIFT_COORDS:
    case Kind::TICK:
        if (!ins.targets.empty()) throw std::invalid_argument(name + " takes no targets.");
        break;
    case Kind::REPEAT:
        break;
    }
}

LocCliffOp basis_op(char basis) {
    switch (basis) {
    case 'X': return lco_X;
    case 'Y': return lco_Y;
    default: return lco_Z;
    }
}

// Executes instructions on a GraphRegister.
struct Runner {
    GraphRegister gr;
    std::mt19937_64 &rng;
    bool noiseless;
    std::vector<uint8_t> rec, det, obs, erased;
    std::vector<NoiseEvent> errors;
    // lost[q]: a HERALDED_ERASE fired on q since it was last reset. Measuring
    // doesn't clear it: a lost photon stays lost until a new one is prepared.
    std::vector<uint8_t> lost;
    // The Pauli frame: the product of the Pauli noise so far, carried through
    // the gates, as X and Z bits per qubit. A measurement whose observable
    // anticommutes with it is flipped by noise, as in Stim's frame simulator.
    std::vector<uint8_t> fx, fz;
    std::vector<uint8_t> flipped;
    uint64_t instruction = 0;  // index of the instruction being executed
    bool chain_fired = false;
    // Take every random measurement outcome as 0 instead of drawing it. The
    // frame sampler's reference shot uses this.
    bool zero_outcomes = false;

    Runner(uint64_t n, std::mt19937_64 &r, bool nl)
        : gr(n), rng(r), noiseless(nl), lost(n, 0), fx(n, 0), fz(n, 0) {}

    void record(uint8_t bit, uint8_t erased_bit = 0, uint8_t flipped_bit = 0) {
        rec.push_back(bit);
        erased.push_back(erased_bit);
        flipped.push_back(flipped_bit);
    }

    // Gates that also carry the frame through.
    void hadamard(VertexIndex q) {
        gr.hadamard(q);
        std::swap(fx[q], fz[q]);
    }
    void phaserot(VertexIndex q) {  // S: X -> Y, Z -> Z
        gr.phaserot(q);
        fz[q] ^= fx[q];
    }
    void cnot(VertexIndex c, VertexIndex t) {
        gr.cnot(c, t);
        fx[t] ^= fx[c];
        fz[c] ^= fz[t];
    }
    void cphase(VertexIndex a, VertexIndex b) {
        gr.cphase(a, b);
        fz[a] ^= fx[b];
        fz[b] ^= fx[a];
    }

    // Apply a Pauli as noise: to the state and to the frame.
    void noise_pauli(VertexIndex q, char p) {
        pauli(q, p);
        if (p == 'X' || p == 'Y') fx[q] ^= 1;
        if (p == 'Z' || p == 'Y') fz[q] ^= 1;
    }
    void clear_frame(VertexIndex q) { fx[q] = fz[q] = 0; }

    // Whether the frame anticommutes with a single-qubit measurement, and
    // drop the part of the frame that the measured eigenstate absorbs.
    uint8_t frame_flips(VertexIndex q, char basis) {
        uint8_t f;
        switch (basis) {
        case 'X':
            f = fz[q];
            fx[q] = 0;
            break;
        case 'Y':
            f = fx[q] ^ fz[q];
            fx[q] = 0;
            fz[q] = f;
            break;
        default:
            f = fx[q];
            fz[q] = 0;
            break;
        }
        return f;
    }

    // Whether any of the qubits was lost.
    uint8_t any_lost(std::initializer_list<VertexIndex> qs) {
        uint8_t any = 0;
        for (VertexIndex q : qs) any |= lost[q];
        return any;
    }

    void event(const Instruction &ins, std::vector<uint64_t> qubits, std::string paulis, int64_t m = -1) {
        errors.push_back(NoiseEvent{ins.name, instruction, std::move(qubits), std::move(paulis), m});
    }

    // Record a measurement result, applying the instruction's flip
    // probability. frame_flip says whether Pauli noise flipped it.
    void record_result(const Instruction &ins, int outcome, uint8_t erased_bit, uint8_t frame_flip,
                       std::vector<uint64_t> qubits) {
        bool flipped_here = flip(ins);
        if (flipped_here) event(ins, std::move(qubits), "", (int64_t)rec.size());
        record((uint8_t)(outcome ^ flipped_here), erased_bit, (uint8_t)(frame_flip ^ flipped_here));
    }

    double uniform() { return (double)(rng() >> 11) * 0x1.0p-53; }
    int coin() { return zero_outcomes ? 0 : (int)(rng() & 1); }

    void pauli(VertexIndex q, char p) {
        switch (p) {
        case 'X': gr.bitflip(q); break;
        case 'Y': gr.local_op(q, lco_Y); break;
        case 'Z': gr.phaseflip(q); break;
        default: break;
        }
    }

    void word(VertexIndex q, const char *w) {
        for (; *w; w++) {
            if (*w == 'H') hadamard(q);
            else phaserot(q);
        }
    }

    // A random outcome is drawn from rng; a determined one is returned as is.
    int measure(VertexIndex q, char basis) { return gr.measure(q, basis_op(basis), nullptr, coin()); }

    // Return the qubit to the +1 eigenstate of the basis after an outcome.
    void reset_after(VertexIndex q, char basis, int outcome) {
        if (outcome) pauli(q, basis == 'X' ? 'Z' : 'X');
    }

    bool flip(const Instruction &ins) { return !noiseless && !ins.args.empty() && uniform() < ins.args[0]; }

    // Measure a product of Paulis on distinct qubits: rotate each factor to
    // Z, gather the parity onto the first qubit with CNOTs, measure it, and
    // undo the rotations. The rotations map the product to +Z on that qubit,
    // so the outcome is the product's eigenvalue.
    // frame_flip is set to whether the Pauli frame flips the result.
    int measure_product(const std::vector<std::pair<char, VertexIndex>> &factors, uint8_t &frame_flip) {
        for (auto &f : factors) {
            if (f.first == 'X') hadamard(f.second);
            else if (f.first == 'Y') word(f.second, "SSSH");  // S_DAG then H: Y -> X -> Z
        }
        VertexIndex q0 = factors[0].second;
        for (size_t i = 1; i < factors.size(); i++) cnot(factors[i].second, q0);
        int outcome = measure(q0, 'Z');
        frame_flip = frame_flips(q0, 'Z');
        for (size_t i = factors.size() - 1; i >= 1; i--) cnot(factors[i].second, q0);
        for (auto &f : factors) {
            if (f.first == 'X') hadamard(f.second);
            else if (f.first == 'Y') word(f.second, "HS");
        }
        return outcome;
    }

    uint8_t lookup(const GateTarget &t) {
        int64_t i = (int64_t)rec.size() + t.value;
        if (i < 0) {
            throw std::out_of_range("Measurement record lookback " + t.str() + " goes back further than the " +
                                    std::to_string(rec.size()) + " measurements made so far.");
        }
        return rec[(size_t)i];
    }

    void apply_pauli_index(VertexIndex q, int k) { pauli(q, " XYZ"[k]); }

    void exec(const Circuit &c) {
        for (const Instruction &ins : c.instructions) exec(ins);
    }

    void exec(const Instruction &ins) {
        if (ins.is_repeat()) {
            for (uint64_t r = 0; r < ins.repeat_count; r++) exec(*ins.body);
            return;
        }
        const GateInfo &g = gate_info(ins.name);
        const auto &ts = ins.targets;
        exec_one(ins, g, ts);
        instruction++;
    }

    void exec_one(const Instruction &ins, const GateInfo &g, const std::vector<GateTarget> &ts) {
        switch (g.kind) {
        case Kind::UNITARY1:
            for (const GateTarget &t : ts) {
                if (g.basis) pauli(t.value, g.basis);
                else word(t.value, g.word);
            }
            break;
        case Kind::UNITARY2:
            for (size_t i = 0; i < ts.size(); i += 2) {
                if (ts[i].kind == GateTarget::REC || ts[i + 1].kind == GateTarget::REC) {
                    // Classical feedback: the Pauli acts when the recorded
                    // result is 1.
                    bool first = ts[i].kind == GateTarget::REC;
                    const GateTarget &control = first ? ts[i] : ts[i + 1];
                    VertexIndex target = first ? ts[i + 1].value : ts[i].value;
                    if (lookup(control)) pauli(target, g.basis);
                    continue;
                }
                VertexIndex a = ts[i].value, b = ts[i + 1].value;
                switch (g.basis) {
                case 'X': cnot(a, b); break;
                case 'Z': cphase(a, b); break;
                case 'Y':  // CY = S_b CX S_b^dagger
                    word(b, "SSS");
                    cnot(a, b);
                    phaserot(b);
                    break;
                case 'S':
                    cnot(a, b);
                    cnot(b, a);
                    cnot(a, b);
                    std::swap(lost[a], lost[b]);  // a lost photon moves with its state
                    break;
                }
            }
            break;
        case Kind::MEASURE:
        case Kind::MEASURE_RESET:
            for (const GateTarget &t : ts) {
                int outcome = measure(t.value, g.basis);
                uint8_t ff = frame_flips(t.value, g.basis);
                record_result(ins, outcome ^ t.inverted, any_lost({(VertexIndex)t.value}), ff, {(uint64_t)t.value});
                if (g.kind == Kind::MEASURE_RESET) {
                    reset_after(t.value, g.basis, outcome);
                    lost[t.value] = 0;
                    clear_frame(t.value);
                }
            }
            break;
        case Kind::RESET:
            for (const GateTarget &t : ts) {
                reset_after(t.value, g.basis, measure(t.value, g.basis));
                lost[t.value] = 0;
                clear_frame(t.value);
            }
            break;
        case Kind::PAIR_MEASURE:
            for (size_t i = 0; i < ts.size(); i += 2) {
                VertexIndex a = ts[i].value, b = ts[i + 1].value;
                uint8_t ff = 0;
                int outcome = measure_product({{g.basis, a}, {g.basis, b}}, ff);
                record_result(ins, outcome ^ ts[i].inverted ^ ts[i + 1].inverted, any_lost({a, b}), ff,
                              {(uint64_t)a, (uint64_t)b});
            }
            break;
        case Kind::MPP: {
            size_t i = 0;
            while (i < ts.size()) {
                std::vector<std::pair<char, VertexIndex>> factors;
                bool inv = false;
                factors.push_back({ts[i].pauli(), (VertexIndex)ts[i].value});
                inv ^= ts[i].inverted;
                i++;
                while (i < ts.size() && ts[i].kind == GateTarget::COMBINER) {
                    factors.push_back({ts[i + 1].pauli(), (VertexIndex)ts[i + 1].value});
                    inv ^= ts[i + 1].inverted;
                    i += 2;
                }
                uint8_t ff = 0;
                int outcome = measure_product(factors, ff);
                uint8_t was_lost = 0;
                std::vector<uint64_t> qubits;
                for (auto &f : factors) {
                    was_lost |= any_lost({f.second});
                    qubits.push_back(f.second);
                }
                record_result(ins, outcome ^ inv, was_lost, ff, std::move(qubits));
            }
            break;
        }
        case Kind::PAULI_NOISE1: {
            if (noiseless) break;
            double px = 0, py = 0, pz = 0;
            switch (g.basis) {
            case 'X': px = ins.args[0]; break;
            case 'Y': py = ins.args[0]; break;
            case 'Z': pz = ins.args[0]; break;
            case 'D': px = py = pz = ins.args[0] / 3; break;
            case 'P': px = ins.args[0]; py = ins.args[1]; pz = ins.args[2]; break;
            }
            for (const GateTarget &t : ts) {
                double u = uniform();
                char p = u < px ? 'X' : u < px + py ? 'Y' : u < px + py + pz ? 'Z' : 0;
                if (p) {
                    noise_pauli(t.value, p);
                    event(ins, {(uint64_t)t.value}, std::string(1, p));
                }
            }
            break;
        }
        case Kind::PAULI_NOISE2: {
            if (noiseless) break;
            // Index k = 1..15 is the Pauli pair (k / 4, k % 4) with 0=I, 1=X,
            // 2=Y, 3=Z: Stim's PAULI_CHANNEL_2 argument order IX, IY, ..., ZZ.
            double p[16] = {0};
            for (int k = 1; k < 16; k++) p[k] = g.basis == 'D' ? ins.args[0] / 15 : ins.args[k - 1];
            for (size_t i = 0; i < ts.size(); i += 2) {
                double u = uniform(), acc = 0;
                for (int k = 1; k < 16; k++) {
                    acc += p[k];
                    if (u < acc) {
                        noise_pauli(ts[i].value, " XYZ"[k / 4]);
                        noise_pauli(ts[i + 1].value, " XYZ"[k % 4]);
                        event(ins, {(uint64_t)ts[i].value, (uint64_t)ts[i + 1].value},
                              std::string{"IXYZ"[k / 4], "IXYZ"[k % 4]});
                        break;
                    }
                }
            }
            break;
        }
        case Kind::CORRELATED:
        case Kind::ELSE_CORRELATED: {
            if (g.kind == Kind::CORRELATED) chain_fired = false;
            if (noiseless || chain_fired) break;
            if (uniform() < ins.args[0]) {
                chain_fired = true;
                std::vector<uint64_t> qubits;
                std::string paulis;
                for (const GateTarget &t : ts) {
                    noise_pauli(t.value, t.pauli());
                    qubits.push_back(t.value);
                    paulis += t.pauli();
                }
                event(ins, std::move(qubits), std::move(paulis));
            }
            break;
        }
        case Kind::HERALDED_ERASE:
            // A lost photon: the qubit is traced out. Measuring it in Z with
            // the result discarded cuts its vertex out of the graph (the
            // partial trace on its neighbours), and a random Pauli then makes
            // it fully mixed. Together that is the same channel as Stim's
            // random Pauli, so the statistics match Stim. One random draw
            // gives both the Pauli (bits 0-1) and the Z outcome (bit 2).
            for (const GateTarget &t : ts) {
                bool herald = !noiseless && uniform() < ins.args[0];
                if (herald) {
                    uint64_t r = rng();
                    gr.measure(t.value, lco_Z, nullptr, (int)((r >> 2) & 1));
                    apply_pauli_index(t.value, (int)(r & 3));
                    lost[t.value] = 1;
                    clear_frame(t.value);  // a lost qubit is covered by its erasure, not the frame
                    event(ins, {(uint64_t)t.value}, std::string(1, "IXYZ"[r & 3]), (int64_t)rec.size());
                }
                record(herald);
            }
            break;
        case Kind::HERALDED_PAULI1:
            for (const GateTarget &t : ts) {
                bool herald = false;
                if (!noiseless) {
                    double u = uniform(), acc = 0;
                    for (int k = 0; k < 4; k++) {
                        acc += ins.args[k];
                        if (u < acc) {
                            herald = true;
                            noise_pauli(t.value, " XYZ"[k]);
                            event(ins, {(uint64_t)t.value}, std::string(1, "IXYZ"[k]), (int64_t)rec.size());
                            break;
                        }
                    }
                }
                record(herald);
            }
            break;
        case Kind::DETECTOR: {
            uint8_t parity = 0;
            for (const GateTarget &t : ts) parity ^= lookup(t);
            det.push_back(parity);
            break;
        }
        case Kind::OBSERVABLE: {
            size_t k = (size_t)ins.args[0];
            if (obs.size() <= k) obs.resize(k + 1, 0);
            for (const GateTarget &t : ts) obs[k] ^= lookup(t);
            break;
        }
        case Kind::QUBIT_COORDS:
        case Kind::SHIFT_COORDS:
        case Kind::TICK:
        case Kind::REPEAT:
            break;
        }
    }
};

// Count measurement record entries, detectors and observables, walking REPEAT blocks.
struct Counts {
    uint64_t qubits = 0, measurements = 0, detectors = 0, observables = 0;
};

void count(const Circuit &c, Counts &out, uint64_t multiplier) {
    for (const Instruction &ins : c.instructions) {
        for (const GateTarget &t : ins.targets) {
            if (t.kind == GateTarget::QUBIT || t.kind == GateTarget::PAULI) {
                out.qubits = std::max(out.qubits, (uint64_t)t.value + 1);
            }
        }
        if (ins.is_repeat()) {
            count(*ins.body, out, multiplier * ins.repeat_count);
            continue;
        }
        const GateInfo &g = gate_info(ins.name);
        uint64_t per = 0;
        switch (g.kind) {
        case Kind::MEASURE:
        case Kind::MEASURE_RESET:
        case Kind::HERALDED_ERASE:
        case Kind::HERALDED_PAULI1:
            per = ins.targets.size();
            break;
        case Kind::PAIR_MEASURE:
            per = ins.targets.size() / 2;
            break;
        case Kind::MPP:
            for (const GateTarget &t : ins.targets) per += t.kind == GateTarget::PAULI;
            for (const GateTarget &t : ins.targets) per -= t.kind == GateTarget::COMBINER;
            break;
        case Kind::DETECTOR:
            out.detectors += multiplier;
            break;
        case Kind::OBSERVABLE:
            out.observables = std::max(out.observables, (uint64_t)ins.args[0] + 1);
            break;
        default:
            break;
        }
        out.measurements += per * multiplier;
    }
}

Counts counts(const Circuit &c) {
    Counts out;
    count(c, out, 1);
    return out;
}

// Split a target field into tokens, separating '*' combiners.
std::vector<std::string> target_tokens(const std::string &s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    std::string word;
    while (in >> word) {
        std::string cur;
        for (char c : word) {
            if (c == '*') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
                out.push_back("*");
            } else {
                cur += c;
            }
        }
        if (!cur.empty()) out.push_back(cur);
    }
    return out;
}

} // namespace

std::string canonical_gate_name(const std::string &name) {
    std::string u = upper(name);
    auto alias = ALIASES.find(u);
    if (alias != ALIASES.end()) u = alias->second;
    if (!find_gate(u)) {
        throw std::invalid_argument("Gate not supported by GraphSim: '" + name + "'.");
    }
    return u;
}

std::vector<std::string> supported_gate_names() {
    std::vector<std::string> out;
    for (const GateInfo &g : GATES) out.push_back(g.name);
    return out;
}

// ---- GateTarget ----

static int32_t checked_qubit(uint64_t q) {
    if (q > (uint64_t)GateTarget::MAX_VALUE) {
        throw std::invalid_argument("Qubit index " + std::to_string(q) + " is too large: GraphSim circuits allow at most " +
                                    std::to_string(GateTarget::MAX_VALUE) + ".");
    }
    return (int32_t)q;
}

GateTarget GateTarget::qubit(uint64_t q, bool inverted) {
    GateTarget t;
    t.kind = QUBIT;
    t.value = checked_qubit(q);
    t.inverted = inverted;
    return t;
}

GateTarget GateTarget::pauli_target(char p, uint64_t q, bool inverted) {
    p = (char)std::toupper((unsigned char)p);
    if (p != 'X' && p != 'Y' && p != 'Z') throw std::invalid_argument("Pauli must be X, Y or Z.");
    GateTarget t;
    t.kind = PAULI;
    t.pauli_code = (uint32_t)(p - 'X' + 1);
    t.value = checked_qubit(q);
    t.inverted = inverted;
    return t;
}

GateTarget GateTarget::rec(int64_t lookback) {
    if (lookback >= 0) throw std::invalid_argument("Record lookbacks must be negative, e.g. rec[-1].");
    if (lookback < -(int64_t)MAX_VALUE) {
        throw std::invalid_argument("Record lookback " + std::to_string(lookback) +
                                    " goes back too far: GraphSim circuits allow at most " + std::to_string(MAX_VALUE) + ".");
    }
    GateTarget t;
    t.kind = REC;
    t.value = (int32_t)lookback;
    return t;
}

GateTarget GateTarget::combiner() {
    GateTarget t;
    t.kind = COMBINER;
    return t;
}

GateTarget GateTarget::parse(const std::string &token) {
    std::string s = token;
    if (s == "*") return combiner();
    if (s.rfind("rec[", 0) == 0 && s.back() == ']') {
        std::string inner = s.substr(4, s.size() - 5);
        if (inner.size() < 2 || inner[0] != '-') throw std::invalid_argument("Bad record target '" + token + "'.");
        uint64_t back = parse_uint(inner.substr(1), "a record lookback");
        return rec(-(int64_t)std::min<uint64_t>(back, INT64_MAX));
    }
    if (s.rfind("sweep[", 0) == 0) throw std::invalid_argument("Sweep targets are not supported by GraphSim.");
    bool inv = false;
    if (!s.empty() && s[0] == '!') {
        inv = true;
        s = s.substr(1);
    }
    if (!s.empty() && std::isalpha((unsigned char)s[0])) {
        char p = (char)std::toupper((unsigned char)s[0]);
        if (p != 'X' && p != 'Y' && p != 'Z') throw std::invalid_argument("Bad target '" + token + "'.");
        return pauli_target(p, parse_uint(s.substr(1), "a qubit"), inv);
    }
    return qubit(parse_uint(s, "a qubit target"), inv);
}

std::vector<GateTarget> GateTarget::parse_all(const std::string &text) {
    std::vector<GateTarget> out;
    for (const std::string &tok : target_tokens(text)) out.push_back(parse(tok));
    return out;
}

std::string GateTarget::str() const {
    switch (kind) {
    case COMBINER: return "*";
    case REC: return "rec[" + std::to_string(value) + "]";
    case PAULI: return std::string(inverted ? "!" : "") + pauli() + std::to_string(value);
    default: return std::string(inverted ? "!" : "") + std::to_string(value);
    }
}

bool GateTarget::operator==(const GateTarget &o) const {
    return kind == o.kind && pauli_code == o.pauli_code && inverted == o.inverted && value == o.value;
}

// ---- Instruction ----

std::string Instruction::str() const {
    std::string out = name;
    if (!tag.empty()) out += "[" + tag + "]";
    if (is_repeat()) {
        out += " " + std::to_string(repeat_count) + " {\n";
        std::string inner = body->str();
        std::istringstream lines(inner);
        std::string line;
        while (std::getline(lines, line)) out += "    " + line + "\n";
        return out + "}";
    }
    if (!args.empty()) {
        out += "(";
        for (size_t i = 0; i < args.size(); i++) out += (i ? ", " : "") + format_double(args[i]);
        out += ")";
    }
    for (size_t i = 0; i < targets.size(); i++) {
        bool glued = targets[i].kind == GateTarget::COMBINER || (i && targets[i - 1].kind == GateTarget::COMBINER);
        out += (glued ? "" : " ") + targets[i].str();
    }
    return out;
}

bool Instruction::operator==(const Instruction &o) const {
    if (name != o.name || args != o.args || targets != o.targets || tag != o.tag) return false;
    if (!is_repeat()) return true;
    return repeat_count == o.repeat_count && *body == *o.body;
}

// ---- Circuit ----

Circuit::Circuit(std::string_view text) { append_from_text(text); }

void Circuit::append(const std::string &name, const std::vector<GateTarget> &targets,
                     const std::vector<double> &args, const std::string &tag) {
    Instruction ins;
    ins.name = canonical_gate_name(name);
    if (ins.name == "REPEAT") throw std::invalid_argument("Use append_repeat (or program text) for REPEAT blocks.");
    ins.targets = targets;
    ins.args = args;
    ins.tag = tag;
    validate(ins);
    const GateInfo &g = gate_info(ins.name);
    if (g.kind == Kind::ELSE_CORRELATED &&
        (instructions.empty() || (instructions.back().name != "E" && instructions.back().name != ins.name))) {
        throw std::invalid_argument("ELSE_CORRELATED_ERROR must follow E or another ELSE_CORRELATED_ERROR.");
    }
    if (g.fusable && !instructions.empty()) {
        Instruction &last = instructions.back();
        if (last.name == ins.name && last.args == ins.args && last.tag == ins.tag) {
            last.targets.insert(last.targets.end(), ins.targets.begin(), ins.targets.end());
            return;
        }
    }
    instructions.push_back(std::move(ins));
}

void Circuit::append_repeat(uint64_t count, const Circuit &body, const std::string &tag) {
    if (count == 0) throw std::invalid_argument("REPEAT count must be at least 1.");
    Instruction ins;
    ins.name = "REPEAT";
    ins.repeat_count = count;
    ins.body = std::make_shared<Circuit>(body);
    ins.tag = tag;
    instructions.push_back(std::move(ins));
}

void Circuit::append_circuit(const Circuit &other) {
    for (const Instruction &ins : other.instructions) {
        if (ins.is_repeat()) append_repeat(ins.repeat_count, *ins.body, ins.tag);
        else append(ins.name, ins.targets, ins.args, ins.tag);
    }
}

void Circuit::append_from_text(std::string_view text) {
    size_t pos = 0;
    append_text_into(text, pos, 0);
}

void Circuit::append_text_into(std::string_view text, size_t &pos, int depth) {
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) end = text.size();
        std::string line(text.substr(pos, end - pos));
        pos = end + (end < text.size() ? 1 : 0);

        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        if (line == "}") {
            if (depth == 0) throw std::invalid_argument("Unmatched '}'.");
            return;
        }

        size_t i = 0;
        while (i < line.size() && (std::isalnum((unsigned char)line[i]) || line[i] == '_')) i++;
        std::string name = line.substr(0, i);
        if (name.empty()) throw std::invalid_argument("Expected an instruction name in line '" + line + "'.");
        std::string tag;
        if (i < line.size() && line[i] == '[') {
            size_t close = line.find(']', i);
            if (close == std::string::npos) throw std::invalid_argument("Unclosed tag in line '" + line + "'.");
            tag = line.substr(i + 1, close - i - 1);
            i = close + 1;
        }
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
        std::vector<double> args;
        if (i < line.size() && line[i] == '(') {
            size_t close = line.find(')', i);
            if (close == std::string::npos) throw std::invalid_argument("Unclosed '(' in line '" + line + "'.");
            std::string inner = line.substr(i + 1, close - i - 1);
            if (!trim(inner).empty()) {
                std::istringstream parts(inner);
                std::string part;
                while (std::getline(parts, part, ',')) args.push_back(parse_double(part));
            }
            i = close + 1;
        }
        std::string rest = trim(line.substr(i));

        if (upper(name) == "REPEAT") {
            if (rest.empty() || rest.back() != '{') throw std::invalid_argument("REPEAT must end with '{'.");
            std::string count_text = trim(rest.substr(0, rest.size() - 1));
            uint64_t count = parse_uint(count_text, "a REPEAT count");
            Circuit body;
            body.append_text_into(text, pos, depth + 1);
            append_repeat(count, body, tag);
            continue;
        }

        append(name, GateTarget::parse_all(rest), args, tag);
    }
    if (depth > 0) throw std::invalid_argument("REPEAT block is missing its closing '}'.");
}

std::string Circuit::str() const {
    std::string out;
    for (size_t i = 0; i < instructions.size(); i++) {
        if (i) out += "\n";
        out += instructions[i].str();
    }
    return out;
}

uint64_t Circuit::num_qubits() const { return counts(*this).qubits; }
uint64_t Circuit::num_measurements() const { return counts(*this).measurements; }
uint64_t Circuit::num_detectors() const { return counts(*this).detectors; }
uint64_t Circuit::num_observables() const { return counts(*this).observables; }

ShotResult Circuit::run(std::mt19937_64 &rng, bool noiseless) const {
    Counts c = counts(*this);
    Runner r(c.qubits, rng, noiseless);
    r.exec(*this);
    r.obs.resize(c.observables, 0);
    std::string frame(c.qubits, 'I');
    for (uint64_t q = 0; q < c.qubits; q++) frame[q] = "IXZY"[r.fx[q] | (r.fz[q] << 1)];
    return ShotResult{std::move(r.rec),     std::move(r.det),     std::move(r.obs),
                      std::move(r.gr),      std::move(r.erased),  std::move(r.errors),
                      std::move(r.flipped), std::move(frame),     std::move(r.lost)};
}

namespace {
void transmission_into(const Circuit &c, std::vector<double> &t) {
    for (const Instruction &ins : c.instructions) {
        if (ins.is_repeat()) {
            for (uint64_t i = 0; i < ins.repeat_count; i++) transmission_into(*ins.body, t);
            continue;
        }
        const GateInfo &g = gate_info(ins.name);
        switch (g.kind) {
        case Kind::RESET:
        case Kind::MEASURE_RESET:
            for (const GateTarget &tg : ins.targets) t[tg.value] = 1.0;
            break;
        case Kind::HERALDED_ERASE:
            for (const GateTarget &tg : ins.targets) t[tg.value] *= 1.0 - ins.args[0];
            break;
        case Kind::UNITARY2:
            if (g.basis == 'S') {
                for (size_t i = 0; i + 1 < ins.targets.size(); i += 2) {
                    std::swap(t[ins.targets[i].value], t[ins.targets[i + 1].value]);
                }
            }
            break;
        default:
            break;
        }
    }
}
} // namespace

std::vector<double> Circuit::transmission() const {
    std::vector<double> t(num_qubits(), 1.0);
    transmission_into(*this, t);
    return t;
}

void Circuit::reference_parities(std::vector<uint8_t> &detectors, std::vector<uint8_t> &observables) const {
    std::mt19937_64 rng(0);
    ShotResult ref = run(rng, true);
    detectors = std::move(ref.detectors);
    observables = std::move(ref.observables);
}

namespace {
void xor_into(std::vector<uint8_t> &v, const std::vector<uint8_t> &ref) {
    for (size_t i = 0; i < v.size(); i++) v[i] ^= ref[i];
}
} // namespace

ShotResult Circuit::simulate_shot(uint64_t seed) const {
    std::vector<uint8_t> ref_det, ref_obs;
    // The reference shot only matters to detectors and observables.
    Counts n = counts(*this);
    if (n.detectors || n.observables) reference_parities(ref_det, ref_obs);
    std::mt19937_64 rng(seed);
    ShotResult shot = run(rng, false);
    xor_into(shot.detectors, ref_det);
    xor_into(shot.observables, ref_obs);
    return shot;
}

// ---- Pauli-frame samplers ----
//
// See MeasurementSampler in circuit.h for the method. A batch of shots keeps,
// for each qubit, a row of W words of X bits and one of Z bits; bit s of word
// w is shot 64 w + s. The record is kept the same way, one row per entry,
// holding how each shot's result differs from the reference record.
//
// Reproducibility: each block of 64 shots (one word) draws all of its random
// numbers from its own generator, xoshiro256** seeded from the sampler's seed
// and the block's index. A block only ever reads its own generator, in an
// order fixed by the circuit, so a seed gives the same records whatever the
// batch size, SIMD width or machine. Random numbers become probabilities only
// through IEEE-exact operations (no log or exp), so floating point gives the
// same comparisons everywhere.

namespace detail {

// A Bernoulli rate, set up for sampling which of a word's 64 shots it hits.
struct Rate {
    double p = 0;
    bool sparse = false;
    double any = 0;      // P(at least one of 64 shots hit) = 1 - (1-p)^64
    double digit[6] = {};  // P(bit j of the first hit's position is 1)

    Rate() = default;
    explicit Rate(double prob) : p(prob) {
        // Below 0.1, find the first hit directly. Its position G is
        // geometric, and the binary digits of a geometric variable are
        // independent: with q = 1-p, digit j is 1 with probability
        // q^(2^j) / (1 + q^(2^j)). The position mod 64 is independent of
        // whether it falls in this word, so it needs only digits 0-5.
        sparse = p > 0 && p < 0.1;
        double t = 1 - p;  // q^(2^j), by repeated squaring
        for (int j = 0; j < 6; j++) {
            digit[j] = t / (1 + t);
            t = t * t;
        }
        any = 1 - t;
    }
};

struct FrameOp {
    enum Code : uint8_t {
        CLIFF1,     // single-qubit Clifford: cliff gives the images of X and Z
        CX, CY, CZ, SWAP,  // on qubit pairs; CX, CY, CZ may have rec[] controls
        MEASURE,    // M, MX, MY, and MR* when reset is set
        RESET,
        PAIR_MEASURE,
        MPP,
        NOISE1,     // probs: P(X), P(Y), P(Z)
        NOISE2,     // probs: the 15 Pauli pairs IX, IY, ..., ZZ
        CORRELATED,
        ELSE_CORRELATED,
        HERALDED_ERASE,
        HERALDED_PAULI1,  // probs: P(I), P(X), P(Y), P(Z)
        DETECTOR,
        OBSERVABLE,
        REPEAT,
    };
    Code code;
    char basis = 'Z';
    bool reset = false;
    // CLIFF1: the images of X and Z under the gate, up to sign, as (x, z)
    // bits: X -> (cliff[0], cliff[1]), Z -> (cliff[2], cliff[3]).
    uint8_t cliff[4] = {1, 0, 0, 1};
    std::vector<double> probs;
    Rate rate;  // measurement flips, or a noise channel firing at all
    uint64_t index = 0;  // OBSERVABLE: which observable
    std::vector<GateTarget> targets;
    uint64_t repeat = 0;
    std::vector<FrameOp> body;
};

struct FrameProgram {
    uint64_t num_qubits = 0, num_measurements = 0, num_detectors = 0, num_observables = 0;
    std::vector<uint8_t> reference;  // the reference record
    std::vector<FrameOp> ops;
};

} // namespace detail

namespace {

using detail::FrameOp;
using detail::Rate;

uint64_t mix64(uint64_t z) {  // SplitMix64's finalizer, a bijection
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// xoshiro256** (Blackman and Vigna), seeded by SplitMix64 from (seed, block).
struct BlockRng {
    uint64_t s[4];
    BlockRng(uint64_t seed, uint64_t block) {
        uint64_t x = mix64(mix64(seed) ^ block);
        for (uint64_t &w : s) {
            x += 0x9E3779B97F4A7C15ULL;
            w = mix64(x);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t operator()() {
        uint64_t result = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    double uniform() { return (double)((*this)() >> 11) * 0x1.0p-53; }

    // Call f(b) for each shot b < 64 of the word that the rate hits.
    template <class F> void hits(const Rate &r, F f) {
        if (r.p <= 0) return;
        if (r.p >= 1) {
            for (unsigned b = 0; b < 64; b++) f(b);
            return;
        }
        if (r.sparse) {
            if (uniform() < r.any) hits_after_first_draw(r, f);
            return;
        }
        for (unsigned b = 0; b < 64; b++) {
            if (uniform() < r.p) f(b);
        }
    }
    // The rest of hits() for a sparse rate, once a draw below r.any has shown
    // that the word has a hit.
    template <class F> void hits_after_first_draw(const Rate &r, F f) {
        unsigned first = 0;
        for (unsigned j = 0; j < 6; j++) {
            if (uniform() < r.digit[j]) first |= 1u << j;
        }
        f(first);
        for (unsigned b = first + 1; b < 64; b++) {
            if (uniform() < r.p) f(b);
        }
    }
};

using detail::FrameProgram;

void compile_ops(const Circuit &c, std::vector<FrameOp> &out) {
    for (const Instruction &ins : c.instructions) {
        FrameOp op;
        if (ins.is_repeat()) {
            op.code = FrameOp::REPEAT;
            op.repeat = ins.repeat_count;
            compile_ops(*ins.body, op.body);
            out.push_back(std::move(op));
            continue;
        }
        const GateInfo &g = gate_info(ins.name);
        op.basis = g.basis;
        op.targets = ins.targets;
        switch (g.kind) {
        case Kind::UNITARY1: {
            // Pauli gates and I leave every frame as it is (up to sign).
            if (g.basis || !*g.word) continue;
            op.code = FrameOp::CLIFF1;
            for (int k = 0; k < 2; k++) {
                uint8_t x = k == 0, z = k == 1;
                for (const char *w = g.word; *w; w++) {
                    if (*w == 'H') std::swap(x, z);
                    else z ^= x;
                }
                op.cliff[2 * k] = x;
                op.cliff[2 * k + 1] = z;
            }
            break;
        }
        case Kind::UNITARY2:
            op.code = g.basis == 'X' ? FrameOp::CX : g.basis == 'Y' ? FrameOp::CY
                      : g.basis == 'Z' ? FrameOp::CZ : FrameOp::SWAP;
            break;
        case Kind::MEASURE:
        case Kind::MEASURE_RESET:
            op.code = FrameOp::MEASURE;
            op.reset = g.kind == Kind::MEASURE_RESET;
            if (!ins.args.empty()) op.rate = Rate(ins.args[0]);
            break;
        case Kind::RESET:
            op.code = FrameOp::RESET;
            break;
        case Kind::PAIR_MEASURE:
        case Kind::MPP:
            op.code = g.kind == Kind::MPP ? FrameOp::MPP : FrameOp::PAIR_MEASURE;
            if (!ins.args.empty()) op.rate = Rate(ins.args[0]);
            break;
        case Kind::PAULI_NOISE1:
            op.code = FrameOp::NOISE1;
            switch (g.basis) {
            case 'X': op.probs = {ins.args[0], 0, 0}; break;
            case 'Y': op.probs = {0, ins.args[0], 0}; break;
            case 'Z': op.probs = {0, 0, ins.args[0]}; break;
            case 'D': op.probs = {ins.args[0] / 3, ins.args[0] / 3, ins.args[0] / 3}; break;
            default: op.probs = ins.args; break;
            }
            break;
        case Kind::PAULI_NOISE2:
            op.code = FrameOp::NOISE2;
            op.probs = g.basis == 'D' ? std::vector<double>(15, ins.args[0] / 15) : ins.args;
            break;
        case Kind::CORRELATED:
        case Kind::ELSE_CORRELATED:
            op.code = g.kind == Kind::CORRELATED ? FrameOp::CORRELATED : FrameOp::ELSE_CORRELATED;
            op.probs = ins.args;
            break;
        case Kind::HERALDED_ERASE:
            op.code = FrameOp::HERALDED_ERASE;
            op.probs = ins.args;
            break;
        case Kind::HERALDED_PAULI1:
            op.code = FrameOp::HERALDED_PAULI1;
            op.probs = ins.args;
            break;
        case Kind::DETECTOR:
            op.code = FrameOp::DETECTOR;
            break;
        case Kind::OBSERVABLE:
            op.code = FrameOp::OBSERVABLE;
            op.index = (uint64_t)ins.args[0];
            break;
        case Kind::QUBIT_COORDS:
        case Kind::SHIFT_COORDS:
        case Kind::TICK:
        case Kind::REPEAT:
            continue;
        }
        if (!op.probs.empty()) {
            double total = 0;
            for (double q : op.probs) total += q;
            op.rate = Rate(total);
        }
        out.push_back(std::move(op));
    }
}

std::shared_ptr<const FrameProgram> compile_frame_program(const Circuit &c) {
    auto p = std::make_shared<FrameProgram>();
    Counts n = counts(c);
    p->num_qubits = n.qubits;
    p->num_measurements = n.measurements;
    p->num_detectors = n.detectors;
    p->num_observables = n.observables;
    // The reference shot: noiseless, with every random outcome taken as 0.
    // Any noiseless shot would do; this one needs no random numbers.
    std::mt19937_64 unused(0);
    Runner ref(n.qubits, unused, true);
    ref.zero_outcomes = true;
    ref.exec(c);
    p->reference = std::move(ref.rec);
    compile_ops(c, p->ops);
    return p;
}

// Most words (blocks of 64 shots) in a batch.
const size_t MAX_WORDS = 16;

// One BlockRng per word, stored by state word so that all of them step at once
// in a loop the compiler turns into SIMD. Each block draws exactly the numbers
// its own BlockRng would.
struct RngBank {
    size_t W;
    std::vector<uint64_t> s;  // s[k * W + w] is state word k of block w

    RngBank(uint64_t seed, uint64_t first_block, size_t words) : W(words), s(4 * words) {
        for (size_t w = 0; w < W; w++) put(w, BlockRng(seed, first_block + w));
    }
    BlockRng get(size_t w) const {
        BlockRng r(0, 0);
        for (size_t k = 0; k < 4; k++) r.s[k] = s[k * W + w];
        return r;
    }
    void put(size_t w, const BlockRng &r) {
        for (size_t k = 0; k < 4; k++) s[k * W + w] = r.s[k];
    }

    // The next number of every block, as BlockRng::operator() gives it.
    void next(uint64_t *out) {
        // A fixed length lets the compiler unroll the usual case fully.
        if (W == MAX_WORDS) step(out, MAX_WORDS);
        else step(out, W);
    }

    // Call f(w, b, rng) for each shot b of each block w that the rate hits.
    // f may draw from rng. Same draws as BlockRng::hits on each block.
    template <class F> void hits(const Rate &r, F f) {
        if (r.p <= 0) return;
        if (!r.sparse || r.p >= 1) {
            for (size_t w = 0; w < W; w++) {
                BlockRng rng = get(w);
                rng.hits(r, [&](unsigned b) { f(w, b, rng); });
                put(w, rng);
            }
            return;
        }
        // Most blocks have no hit, so make the first draw of all of them
        // together. For an integer k, k * 2^-53 < any exactly when
        // k < ceil(any * 2^53), and both sides are below 2^63.
        uint64_t draws[MAX_WORDS];
        next(draws);
        const uint64_t limit = (uint64_t)std::ceil(r.any * 0x1.0p53);
        uint64_t hit = 0;
        for (size_t w = 0; w < W; w++) hit |= (((draws[w] >> 11) - limit) >> 63) << w;
        for (; hit; hit &= hit - 1) {
            size_t w = bits::lowest_bit(hit);
            BlockRng rng = get(w);
            rng.hits_after_first_draw(r, [&](unsigned b) { f(w, b, rng); });
            put(w, rng);
        }
    }

  private:
    inline void step(uint64_t *out, size_t n) {
        uint64_t *a = &s[0], *b = &s[n], *c = &s[2 * n], *d = &s[3 * n];
        for (size_t i = 0; i < n; i++) {
            // Shifts and adds for * 5 and * 9: SSE2 and AVX2 have no 64-bit
            // multiply.
            uint64_t x = BlockRng::rotl((b[i] << 2) + b[i], 7), t = b[i] << 17;
            out[i] = (x << 3) + x;
            c[i] ^= a[i];
            d[i] ^= b[i];
            b[i] ^= c[i];
            a[i] ^= d[i];
            c[i] ^= t;
            d[i] = BlockRng::rotl(d[i], 45);
        }
    }
};

// Runs a frame program on one batch of 64 W shots. Word w holds block
// first_block + w and draws only from its own generator in rngs.
struct FrameBatch {
    const FrameProgram &p;
    size_t W;
    RngBank rngs;
    std::vector<uint64_t> xs, zs, rec, det, obs, chain, fired;
    uint64_t m = 0, d = 0;  // record entries and detectors written so far

    FrameBatch(const FrameProgram &prog, uint64_t seed, uint64_t first_block, size_t words, bool detectors)
        : p(prog), W(words), rngs(seed, first_block, words), xs(prog.num_qubits * words), zs(prog.num_qubits * words),
          rec(prog.num_measurements * words), chain(words), fired(words) {
        if (detectors) {
            det.resize(prog.num_detectors * words);
            obs.resize(prog.num_observables * words);
        }
    }

    uint64_t *X(uint64_t q) { return &xs[q * W]; }
    uint64_t *Z(uint64_t q) { return &zs[q * W]; }
    uint64_t *R(uint64_t entry) { return &rec[entry * W]; }

    // XOR a Pauli ('X', 'Y', 'Z') into the frames of the shots in mask.
    void toggle_rows(uint64_t q, char pauli, const uint64_t *mask) {
        uint64_t *x = X(q), *z = Z(q);
        if (pauli == 'X' || pauli == 'Y') for (size_t w = 0; w < W; w++) x[w] ^= mask[w];
        if (pauli == 'Z' || pauli == 'Y') for (size_t w = 0; w < W; w++) z[w] ^= mask[w];
    }
    // XOR a Pauli into the frame of shot b of word w.
    void toggle(uint64_t q, char pauli, size_t w, unsigned b) {
        uint64_t bit = (uint64_t)1 << b;
        if (pauli == 'X' || pauli == 'Y') X(q)[w] ^= bit;
        if (pauli == 'Z' || pauli == 'Y') Z(q)[w] ^= bit;
    }
    // XOR into out whether each shot's frame anticommutes with a Pauli.
    void anticommutes(uint64_t q, char pauli, uint64_t *out) {
        const uint64_t *x = X(q), *z = Z(q);
        switch (pauli) {
        case 'X': for (size_t w = 0; w < W; w++) out[w] ^= z[w]; break;
        case 'Y': for (size_t w = 0; w < W; w++) out[w] ^= x[w] ^ z[w]; break;
        default: for (size_t w = 0; w < W; w++) out[w] ^= x[w]; break;
        }
    }
    // One random word per block, into fired.
    void random_words() {
        rngs.next(fired.data());
    }
    // XOR a Pauli into a random half of the frames. After a measurement or a
    // reset the measured Pauli stabilizes the state, so this changes no
    // shot's state, but it makes later anticommuting measurements random.
    void randomize(uint64_t q, char pauli) {
        random_words();
        toggle_rows(q, pauli, fired.data());
    }
    void reset(uint64_t q, char basis) {
        std::fill_n(X(q), W, 0);
        std::fill_n(Z(q), W, 0);
        randomize(q, basis);
    }
    // Start a new record entry whose row holds the flips.
    uint64_t *new_entry() {
        uint64_t *row = R(m++);
        std::fill_n(row, W, 0);
        return row;
    }
    // Set the bits of row hit by the rate.
    void bernoulli(uint64_t *row, const Rate &r) {
        rngs.hits(r, [&](size_t w, unsigned b, BlockRng &) { row[w] ^= (uint64_t)1 << b; });
    }
    const uint64_t *lookup(const GateTarget &t) { return R((uint64_t)((int64_t)m + t.value)); }

    void run(const std::vector<FrameOp> &ops) {
        for (const FrameOp &op : ops) {
            if (op.code == FrameOp::REPEAT) {
                for (uint64_t r = 0; r < op.repeat; r++) run(op.body);
            } else {
                exec(op);
            }
        }
    }

    void exec(const FrameOp &op) {
        const auto &ts = op.targets;
        switch (op.code) {
        case FrameOp::CLIFF1: {
            uint64_t ax = -(uint64_t)op.cliff[0], az = -(uint64_t)op.cliff[1];
            uint64_t bx = -(uint64_t)op.cliff[2], bz = -(uint64_t)op.cliff[3];
            for (const GateTarget &t : ts) {
                uint64_t *x = X(t.value), *z = Z(t.value);
                for (size_t w = 0; w < W; w++) {
                    uint64_t x0 = x[w], z0 = z[w];
                    x[w] = (x0 & ax) ^ (z0 & bx);
                    z[w] = (x0 & az) ^ (z0 & bz);
                }
            }
            break;
        }
        case FrameOp::CX:
        case FrameOp::CY:
        case FrameOp::CZ:
        case FrameOp::SWAP:
            for (size_t i = 0; i < ts.size(); i += 2) {
                if (ts[i].kind == GateTarget::REC || ts[i + 1].kind == GateTarget::REC) {
                    // Classical feedback: the Pauli acts where the result
                    // differs from the reference, relative to it.
                    bool first = ts[i].kind == GateTarget::REC;
                    toggle_rows(first ? ts[i + 1].value : ts[i].value, op.basis, lookup(first ? ts[i] : ts[i + 1]));
                    continue;
                }
                uint64_t *xa = X(ts[i].value), *za = Z(ts[i].value);
                uint64_t *xb = X(ts[i + 1].value), *zb = Z(ts[i + 1].value);
                switch (op.code) {
                case FrameOp::CX:
                    for (size_t w = 0; w < W; w++) {
                        xb[w] ^= xa[w];
                        za[w] ^= zb[w];
                    }
                    break;
                case FrameOp::CZ:
                    for (size_t w = 0; w < W; w++) {
                        za[w] ^= xb[w];
                        zb[w] ^= xa[w];
                    }
                    break;
                case FrameOp::CY:  // X_a -> X_a Y_b, Z_a -> Z_a, X_b -> Z_a X_b, Z_b -> Z_a Z_b
                    for (size_t w = 0; w < W; w++) {
                        za[w] ^= xb[w] ^ zb[w];
                        xb[w] ^= xa[w];
                        zb[w] ^= xa[w];
                    }
                    break;
                default:
                    for (size_t w = 0; w < W; w++) {
                        std::swap(xa[w], xb[w]);
                        std::swap(za[w], zb[w]);
                    }
                    break;
                }
            }
            break;
        case FrameOp::MEASURE:
            for (const GateTarget &t : ts) {
                uint64_t *row = new_entry();
                anticommutes(t.value, op.basis, row);
                bernoulli(row, op.rate);
                if (op.reset) reset(t.value, op.basis);
                else randomize(t.value, op.basis);
            }
            break;
        case FrameOp::RESET:
            for (const GateTarget &t : ts) reset(t.value, op.basis);
            break;
        case FrameOp::PAIR_MEASURE:
        case FrameOp::MPP: {
            size_t i = 0;
            while (i < ts.size()) {
                // One product: its factors, as (Pauli, qubit).
                std::vector<std::pair<char, uint64_t>> factors;
                if (op.code == FrameOp::PAIR_MEASURE) {
                    factors = {{op.basis, (uint64_t)ts[i].value}, {op.basis, (uint64_t)ts[i + 1].value}};
                    i += 2;
                } else {
                    factors.push_back({ts[i].pauli(), (uint64_t)ts[i].value});
                    i++;
                    while (i < ts.size() && ts[i].kind == GateTarget::COMBINER) {
                        factors.push_back({ts[i + 1].pauli(), (uint64_t)ts[i + 1].value});
                        i += 2;
                    }
                }
                uint64_t *row = new_entry();
                for (auto &f : factors) anticommutes(f.second, f.first, row);
                bernoulli(row, op.rate);
                // The product now stabilizes the state: randomize by it.
                random_words();
                for (auto &f : factors) toggle_rows(f.second, f.first, fired.data());
            }
            break;
        }
        case FrameOp::NOISE1: {
            double px = op.probs[0], pxy = px + op.probs[1];
            for (const GateTarget &t : ts) {
                rngs.hits(op.rate, [&](size_t w, unsigned b, BlockRng &rng) {
                    double u = rng.uniform() * op.rate.p;
                    toggle(t.value, u < px ? 'X' : u < pxy ? 'Y' : 'Z', w, b);
                });
            }
            break;
        }
        case FrameOp::NOISE2:
            for (size_t i = 0; i < ts.size(); i += 2) {
                rngs.hits(op.rate, [&](size_t w, unsigned b, BlockRng &rng) {
                    double u = rng.uniform() * op.rate.p, acc = 0;
                    int k = 15;  // the last pair, ZZ, if rounding leaves u past the sum
                    for (int j = 1; j < 15; j++) {
                        acc += op.probs[j - 1];
                        if (u < acc) {
                            k = j;
                            break;
                        }
                    }
                    toggle(ts[i].value, " XYZ"[k / 4], w, b);
                    toggle(ts[i + 1].value, " XYZ"[k % 4], w, b);
                });
            }
            break;
        case FrameOp::CORRELATED:
        case FrameOp::ELSE_CORRELATED: {
            std::fill(fired.begin(), fired.end(), 0);
            bernoulli(fired.data(), op.rate);
            if (op.code == FrameOp::CORRELATED) {
                chain = fired;
            } else {
                for (size_t w = 0; w < W; w++) {
                    fired[w] &= ~chain[w];
                    chain[w] |= fired[w];
                }
            }
            for (const GateTarget &t : ts) toggle_rows(t.value, t.pauli(), fired.data());
            break;
        }
        case FrameOp::HERALDED_ERASE:
            // The loss model (a Z measurement with the result discarded, then
            // a random Pauli) is the fully depolarizing channel, which in
            // the frame is a uniformly random Pauli.
            for (const GateTarget &t : ts) {
                uint64_t *row = new_entry();
                bernoulli(row, op.rate);
                uint64_t *x = X(t.value), *z = Z(t.value);
                for (size_t w = 0; w < W; w++) {
                    if (!row[w]) continue;
                    BlockRng rng = rngs.get(w);
                    x[w] ^= row[w] & rng();
                    z[w] ^= row[w] & rng();
                    rngs.put(w, rng);
                }
            }
            break;
        case FrameOp::HERALDED_PAULI1:
            for (const GateTarget &t : ts) {
                uint64_t *row = new_entry();
                rngs.hits(op.rate, [&](size_t w, unsigned b, BlockRng &rng) {
                    row[w] ^= (uint64_t)1 << b;
                    double u = rng.uniform() * op.rate.p, acc = op.probs[0];
                    if (u < acc) return;  // heralded, but no Pauli
                    for (int k = 1; k < 4; k++) {
                        acc += op.probs[k];
                        if (u < acc || k == 3) {
                            toggle(t.value, " XYZ"[k], w, b);
                            return;
                        }
                    }
                });
            }
            break;
        case FrameOp::DETECTOR: {
            uint64_t row_index = d++;
            if (det.empty()) break;
            uint64_t *row = &det[row_index * W];
            for (const GateTarget &t : ts) {
                const uint64_t *r = lookup(t);
                for (size_t w = 0; w < W; w++) row[w] ^= r[w];
            }
            break;
        }
        case FrameOp::OBSERVABLE: {
            if (obs.empty()) break;
            uint64_t *row = &obs[op.index * W];
            for (const GateTarget &t : ts) {
                const uint64_t *r = lookup(t);
                for (size_t w = 0; w < W; w++) row[w] ^= r[w];
            }
            break;
        }
        case FrameOp::REPEAT:
            break;
        }
    }

    // Start every frame with a random Z: qubits start in |0>, which Z
    // stabilizes.
    void start() {
        for (uint64_t q = 0; q < p.num_qubits; q++) randomize(q, 'Z');
        run(p.ops);
    }
};

// Transpose a 64 x 64 bit matrix: bit j of a[i] moves to bit i of a[j].
void transpose64(uint64_t a[64]) {
    uint64_t mask = 0x00000000FFFFFFFFULL;
    for (unsigned j = 32; j != 0; j >>= 1, mask ^= mask << j) {
        for (unsigned k = 0; k < 64; k = ((k | j) + 1) & ~j) {
            uint64_t t = ((a[k] >> j) ^ a[k | j]) & mask;
            a[k] ^= t << j;
            a[k | j] ^= t;
        }
    }
}

// Byte k of the result is bit k of the lowest byte of v.
uint64_t spread_bits(uint64_t v) {
    // Copy the byte 8 times and keep bit k of copy k. Adding 0x7F then sets
    // the top bit of each byte that isn't 0, without carrying into the next.
    uint64_t x = ((v & 0xFF) * 0x0101010101010101ULL) & 0x8040201008040201ULL;
    return ((x + 0x7F7F7F7F7F7F7F7FULL) >> 7) & 0x0101010101010101ULL;
}

// Write v lowest byte first. Compilers turn this into one store.
void store_bytes(uint64_t v, uint8_t *o) {
    o[0] = (uint8_t)v;
    o[1] = (uint8_t)(v >> 8);
    o[2] = (uint8_t)(v >> 16);
    o[3] = (uint8_t)(v >> 24);
    o[4] = (uint8_t)(v >> 32);
    o[5] = (uint8_t)(v >> 40);
    o[6] = (uint8_t)(v >> 48);
    o[7] = (uint8_t)(v >> 56);
}

// Bytes in one shot's row of the output.
uint64_t row_bytes(uint64_t bits, bool bit_packed) { return bit_packed ? (bits + 7) / 8 : bits; }

// Write rows x shots bit rows (W words each) as one row per shot, XORed with
// ref (if given), into out: a byte per bit, or 8 bits per byte.
void write_shots(const std::vector<uint64_t> &bits, uint64_t rows, size_t W, uint64_t shots,
                 const std::vector<uint8_t> *ref, bool bit_packed, uint8_t *out) {
    const uint64_t stride = row_bytes(rows, bit_packed);
    uint64_t block[64];
    for (uint64_t r0 = 0; r0 < rows; r0 += 64) {
        uint64_t n = std::min<uint64_t>(64, rows - r0), ref_word = 0;
        if (ref) {
            for (uint64_t i = 0; i < n; i++) ref_word |= (uint64_t)((*ref)[r0 + i] & 1) << i;
        }
        for (size_t w = 0; w < W && 64 * w < shots; w++) {
            uint64_t in_word = std::min<uint64_t>(64, shots - 64 * w);
            for (uint64_t i = 0; i < 64; i++) block[i] = i < n ? bits[(r0 + i) * W + w] : 0;
            transpose64(block);
            for (uint64_t s = 0; s < in_word; s++) {
                uint8_t *o = out + (64 * w + s) * stride + (bit_packed ? r0 / 8 : r0);
                uint64_t v = block[s] ^ ref_word;
                if (bit_packed) {
                    if (n == 64) store_bytes(v, o);
                    else for (uint64_t i = 0; i < n; i += 8) o[i / 8] = (uint8_t)(v >> i);
                    continue;
                }
                uint64_t i = 0;
                for (; i + 8 <= n; i += 8) store_bytes(spread_bits(v >> i), o + i);
                for (; i < n; i++) o[i] = (uint8_t)((v >> i) & 1);
            }
        }
    }
}

// Words per batch: up to 1024 shots, fewer if the batch's bit rows would
// pass about 64 MB.
size_t batch_words(const FrameProgram &p, uint64_t shots) {
    uint64_t rows = 2 * p.num_qubits + p.num_measurements + p.num_detectors + p.num_observables;
    size_t w = std::min<uint64_t>(bits::words_for(shots), MAX_WORDS);
    while (w > 1 && rows * w * 8 > (64u << 20)) w /= 2;
    return std::max<size_t>(w, 1);
}

} // namespace

MeasurementSampler::MeasurementSampler(const Circuit &circuit, uint64_t seed)
    : program_(compile_frame_program(circuit)), seed_(seed) {}

uint64_t MeasurementSampler::num_measurements() const { return program_->num_measurements; }

std::vector<uint8_t> MeasurementSampler::sample(uint64_t shots) {
    std::vector<uint8_t> out(shots * num_measurements());
    sample_into(shots, false, out.data());
    return out;
}

void MeasurementSampler::sample_into(uint64_t shots, bool bit_packed, uint8_t *out) {
    if (shots == 0) return;
    const FrameProgram &p = *program_;
    const uint64_t stride = row_bytes(p.num_measurements, bit_packed);
    size_t W = batch_words(p, shots);
    for (uint64_t done = 0; done < shots; done += 64 * W) {
        size_t words = std::min<uint64_t>(W, bits::words_for(shots - done));
        FrameBatch b(p, seed_, next_block_, words, false);
        next_block_ += words;
        b.start();
        write_shots(b.rec, p.num_measurements, words, std::min<uint64_t>(64 * W, shots - done), &p.reference,
                    bit_packed, out + done * stride);
    }
}

DetectorSampler::DetectorSampler(const Circuit &circuit, uint64_t seed)
    : program_(compile_frame_program(circuit)), seed_(seed) {}

uint64_t DetectorSampler::num_detectors() const { return program_->num_detectors; }
uint64_t DetectorSampler::num_observables() const { return program_->num_observables; }

void DetectorSampler::sample(uint64_t shots, std::vector<uint8_t> &detectors, std::vector<uint8_t> &observables) {
    detectors.resize(shots * num_detectors());
    observables.resize(shots * num_observables());
    sample_into(shots, false, false, detectors.data(), observables.data());
}

void DetectorSampler::sample_into(uint64_t shots, bool bit_packed, bool append_observables, uint8_t *out,
                                  uint8_t *observables) {
    if (shots == 0) return;
    const FrameProgram &p = *program_;
    const uint64_t out_rows = p.num_detectors + (append_observables ? p.num_observables : 0);
    const uint64_t stride = row_bytes(out_rows, bit_packed), obs_stride = row_bytes(p.num_observables, bit_packed);
    size_t W = batch_words(p, shots);
    for (uint64_t done = 0; done < shots; done += 64 * W) {
        size_t words = std::min<uint64_t>(W, bits::words_for(shots - done));
        FrameBatch b(p, seed_, next_block_, words, true);
        next_block_ += words;
        b.start();
        uint64_t n = std::min<uint64_t>(64 * W, shots - done);
        // Detection events are flips relative to the reference, which is
        // what the frame gives directly.
        if (append_observables) b.det.insert(b.det.end(), b.obs.begin(), b.obs.end());
        write_shots(b.det, out_rows, words, n, nullptr, bit_packed, out + done * stride);
        if (!append_observables && observables) {
            write_shots(b.obs, p.num_observables, words, n, nullptr, bit_packed, observables + done * obs_stride);
        }
    }
}

uint64_t random_seed() {
    std::random_device rd;
    return ((uint64_t)rd() << 32) ^ (uint64_t)rd();
}

} // namespace graphsim
