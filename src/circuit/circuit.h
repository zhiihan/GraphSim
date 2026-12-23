// circuit.h
//
// A Stim-compatible circuit for GraphSim.
//
// graphsim::Circuit holds a list of instructions written in a strict subset of
// Stim's circuit language (https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md):
// the same instruction names, argument order, target syntax and measurement
// record lookbacks. Any circuit GraphSim accepts is also a valid stim.Circuit,
// and printing one gives text that Stim parses to the same circuit.
//
// Circuits are executed on a GraphRegister. Noise channels are sampled with a
// seeded random number generator, and random measurement outcomes are drawn
// from the same generator, so a shot is reproducible from its seed.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_CIRCUIT_H
#define GRAPHSIM_CIRCUIT_H

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "core/graphsim.h"

namespace graphsim {

/*! One target of an instruction: a qubit (optionally inverted, for
measurements), a Pauli on a qubit (for MPP and correlated errors), a
measurement record lookback such as rec[-1], or the '*' that joins Paulis in a
product. */
struct GateTarget {
    enum Kind : uint8_t { QUBIT, PAULI, REC, COMBINER };
    //! The largest qubit index, and the furthest record lookback.
    static constexpr int32_t MAX_VALUE = (1 << 26) - 1;

    // Packed into 4 bytes, because a large circuit is mostly targets.
    uint32_t kind : 2;        //!< a Kind
    uint32_t inverted : 1;    //!< '!' prefix: flips the recorded result
    uint32_t pauli_code : 2;  //!< 1, 2, 3 for X, Y, Z when kind == PAULI, else 0
    int32_t value : 27;       //!< qubit index, or the (negative) lookback for REC

    GateTarget() : kind(QUBIT), inverted(0), pauli_code(0), value(0) {}
    //! 'X', 'Y' or 'Z' when kind == PAULI, else 0.
    char pauli() const { return "\0XYZ"[pauli_code]; }

    static GateTarget qubit(uint64_t q, bool inverted = false);
    static GateTarget pauli_target(char p, uint64_t q, bool inverted = false);
    static GateTarget rec(int64_t lookback);
    static GateTarget combiner();
    //! Parse one target token, e.g. "5", "!5", "X5", "!Y2", "rec[-1]", "*".
    static GateTarget parse(const std::string &token);
    //! Parse whitespace-separated target text, splitting products such as
    //! "X0*X1" into Paulis and combiners.
    static std::vector<GateTarget> parse_all(const std::string &text);

    std::string str() const;
    bool operator==(const GateTarget &o) const;
    bool operator!=(const GateTarget &o) const { return !(*this == o); }
};
static_assert(sizeof(GateTarget) == 4, "GateTarget should pack into 4 bytes");

class Circuit;

/*! One line of a circuit: an instruction with its arguments and targets, or
a REPEAT block (name "REPEAT") with a repeat count and a body. */
struct Instruction {
    std::string name;  //!< canonical Stim name, e.g. "CX" for "CNOT"
    std::vector<double> args;
    std::vector<GateTarget> targets;
    std::string tag;
    uint64_t repeat_count = 0;      //!< REPEAT only
    std::shared_ptr<Circuit> body;  //!< REPEAT only

    bool is_repeat() const { return name == "REPEAT"; }
    std::string str() const;  //!< one line (no trailing newline); REPEAT blocks span lines
    bool operator==(const Instruction &o) const;
    bool operator!=(const Instruction &o) const { return !(*this == o); }
};

/*! One noise event that fired during a shot. */
struct NoiseEvent {
    std::string gate;  //!< the instruction's canonical name, e.g. "Z_ERROR"
    //! Position of the instruction among those executed in the shot, counting
    //! from 0 with REPEAT blocks unrolled (REPEAT lines themselves don't count).
    uint64_t instruction = 0;
    std::vector<uint64_t> qubits;
    //! One Pauli per qubit ('I', 'X', 'Y' or 'Z'). Empty for a flipped
    //! measurement result.
    std::string paulis;
    //! The record entry this event wrote or flipped: the herald bit of a
    //! heralded channel, or the flipped result of a noisy measurement. -1 for
    //! Pauli noise, which writes nothing to the record.
    int64_t measurement = -1;
};

/*! The outcome of one shot. Detector and observable values are detection
events: the parity measured in this shot XORed with the parity of a noiseless
reference shot, as in Stim's detector sampler. */
struct ShotResult {
    std::vector<uint8_t> measurements;
    std::vector<uint8_t> detectors;
    std::vector<uint8_t> observables;
    GraphRegister final_register;
    //! One flag per record entry: a measurement result is erased when one of
    //! its qubits was lost (a HERALDED_ERASE fired on it) since that qubit was
    //! last reset. Herald bits themselves are never erased.
    std::vector<uint8_t> erased;
    //! Every noise event that fired, in the order it fired.
    std::vector<NoiseEvent> errors;
    //! One flag per record entry: the result was flipped by noise. That is,
    //! a measurement flip fired, or the Pauli noise so far (carried through
    //! the gates) anticommutes with what was measured. Loss is not included:
    //! it is reported by erased. Herald bits are never flipped.
    std::vector<uint8_t> flipped;
    //! The Pauli frame at the end of the shot, one of 'I', 'X', 'Y', 'Z' per
    //! qubit: the Pauli noise the state carries relative to a noiseless shot.
    std::string frame;
    //! One flag per qubit: the qubit was lost (a HERALDED_ERASE fired on it)
    //! and has not been reset since. A lost qubit stays lost when measured.
    std::vector<uint8_t> lost;
};

//! Return the canonical name for an instruction name or alias, or throw.
std::string canonical_gate_name(const std::string &name);
//! All instruction names GraphSim accepts (canonical names only).
std::vector<std::string> supported_gate_names();

class Circuit {
  public:
    std::vector<Instruction> instructions;

    Circuit() = default;
    explicit Circuit(std::string_view text);

    //! Parse Stim program text and append its instructions.
    void append_from_text(std::string_view text);
    //! Append one instruction, validating it. Fuses with the previous
    //! instruction when Stim would.
    void append(const std::string &name, const std::vector<GateTarget> &targets,
                const std::vector<double> &args, const std::string &tag = "");
    //! Append a REPEAT block.
    void append_repeat(uint64_t count, const Circuit &body, const std::string &tag = "");
    //! Append every instruction of another circuit.
    void append_circuit(const Circuit &other);

    std::string str() const;
    bool operator==(const Circuit &o) const { return instructions == o.instructions; }
    bool operator!=(const Circuit &o) const { return !(*this == o); }

    uint64_t num_qubits() const;
    uint64_t num_measurements() const;
    uint64_t num_detectors() const;
    uint64_t num_observables() const;

    /*! The probability that each qubit is still there at the end of the
    circuit: the product of (1 - p) over the HERALDED_ERASE(p) applied to it
    since it was last reset (R, RX, RY, MR, MRX, MRY), following SWAPs, with
    REPEAT blocks unrolled. One entry per qubit. */
    std::vector<double> transmission() const;

    //! Run one noisy shot on a GraphRegister.
    ShotResult simulate_shot(uint64_t seed) const;

    //! Detector and observable parities of a noiseless shot. Detection events
    //! are measured against this reference.
    void reference_parities(std::vector<uint8_t> &detectors,
                            std::vector<uint8_t> &observables) const;

    //! Run a shot with an existing generator. With noiseless, noise channels
    //! and measurement flips are skipped and heralds record 0. Detector and
    //! observable outputs are raw parities (not compared with a reference).
    ShotResult run(std::mt19937_64 &rng, bool noiseless) const;

  private:
    void append_text_into(std::string_view text, size_t &pos, int depth);
};

namespace detail {
//! A circuit compiled for the Pauli-frame sampler: a noiseless reference
//! record and the circuit's frame operations. Defined in circuit.cpp.
struct FrameProgram;
}

/*! Samples measurement records, like stim.CompiledMeasurementSampler.

This is a Pauli-frame sampler, built the way Stim's is. GraphSim runs the
circuit once without noise, taking every random measurement outcome as 0, to
get a reference record. Each shot is then a Pauli frame, an X and a Z bit per
qubit giving how that shot differs from the reference, and only the frames are
simulated: gates permute the bits, noise XORs random bits into them, and a
result is the reference result XOR the frame's anticommuting bit. Frames start
with a random Z on every qubit, and each measurement or reset adds its
post-measurement stabilizer at random, so random outcomes come out random and
correctly correlated. 64 shots share a machine word, so every gate updates
many shots with a few word operations, which compilers turn into SIMD.

Records follow the same distribution as Circuit::simulate_shot, but are not
the same draws. Each block of 64 shots has its own random number generator,
seeded from the seed and the block's index, so a seed gives the same records
on every machine and whatever the batch size. Successive calls to sample()
continue with the next blocks; each call starts a new block. */
class MeasurementSampler {
  public:
    MeasurementSampler(const Circuit &circuit, uint64_t seed);
    //! Row-major shots x num_measurements.
    std::vector<uint8_t> sample(uint64_t shots);
    /*! Write the same samples to out: shots rows of num_measurements bytes,
    or with bit_packed of ceil(num_measurements / 8) bytes, 8 results per
    byte, first in the lowest bit. */
    void sample_into(uint64_t shots, bool bit_packed, uint8_t *out);
    uint64_t num_measurements() const;

  private:
    std::shared_ptr<const detail::FrameProgram> program_;
    uint64_t seed_;
    uint64_t next_block_ = 0;  //!< index of the next block of 64 shots
};

/*! Samples detection events and observable flips, like
stim.CompiledDetectorSampler. A Pauli-frame sampler: see MeasurementSampler. */
class DetectorSampler {
  public:
    DetectorSampler(const Circuit &circuit, uint64_t seed);
    //! Row-major shots x num_detectors, and shots x num_observables.
    void sample(uint64_t shots, std::vector<uint8_t> &detectors,
                std::vector<uint8_t> &observables);
    /*! Write the same samples to out, in rows of bytes or bits as in
    MeasurementSampler::sample_into. With append_observables, each row of
    detectors goes on with the observables. Otherwise the observables go to
    observables, if it is not null. */
    void sample_into(uint64_t shots, bool bit_packed, bool append_observables, uint8_t *out,
                     uint8_t *observables);
    uint64_t num_detectors() const;
    uint64_t num_observables() const;

    /*! The probability that each qubit is still there at the end of the
    circuit: the product of (1 - p) over the HERALDED_ERASE(p) applied to it
    since it was last reset (R, RX, RY, MR, MRX, MRY), following SWAPs, with
    REPEAT blocks unrolled. One entry per qubit. */
    std::vector<double> transmission() const;

  private:
    std::shared_ptr<const detail::FrameProgram> program_;
    uint64_t seed_;
    uint64_t next_block_ = 0;  //!< index of the next block of 64 shots
};

//! A seed from std::random_device, for when the caller gives none.
uint64_t random_seed();

} // namespace graphsim

#endif // GRAPHSIM_CIRCUIT_H
