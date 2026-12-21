// concatenated.h
//
// Concatenated graph codes, and their loss- and error-tolerant measurement
// (Bell, Pettersson and Paesani, PRX Quantum 4, 020328, Sec. IV B and Appendix
// B 2).
//
// Every code qubit of a layer is the logical qubit of a block of the next
// layer. To measure a logical Pauli, a LossDecoder runs on the outermost block.
// When it asks for a qubit in some basis, the block below measures that logical
// Pauli with a decoder of its own, and so on down to the physical qubits. A block
// that fails is a lost qubit to the layer above.
//
// A block that succeeds also says how likely its corrected outcome is wrong.
// The paper passes up the average over all shots. Here it can also be the value
// for this very shot (message passing, Poulin, quant-ph/0606126), which corrects
// more: a block whose checks disagree is trusted less.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#ifndef GRAPHSIM_CONCATENATED_H
#define GRAPHSIM_CONCATENATED_H

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "adaptive/loss_decoder.h"

namespace graphsim {

class ConcatenatedCode {
  public:
    /*! layers[0] is the outermost code. Every layer must have one logical
    qubit. Throws std::invalid_argument otherwise, or without layers. */
    explicit ConcatenatedCode(std::vector<GraphCode> layers);

    const std::vector<GraphCode> &layers() const { return layers_; }
    //! The number of physical qubits: the product of the layers' n.
    size_t n() const;

    /*! The same code as one GraphCode. Its input is vertex 0 and physical qubit
    i is vertex i + 1. The physical qubits of one innermost block are
    consecutive, as are the blocks of one block. A Pauli on a qubit of a layer
    becomes that logical Pauli of its block. */
    GraphCode flatten() const;

  private:
    std::vector<GraphCode> layers_;
};

class ConcatenatedDecoder {
  public:
    //! What a measurement gives: nothing if it is lost, else the bit and the probability that it is wrong.
    struct Reading {
        bool success = false;
        int outcome = 0;
        double error = 0;
    };
    //! Asked to measure physical qubit i in 'X', 'Y' or 'Z': the outcome bit, or nothing if the qubit is lost.
    using Measure = std::function<std::optional<int>(size_t, char)>;

    /*! `basis` is "X", "Y" or "Z". Every physical qubit has the given
    transmission and Pauli noise. `method` is the LossDecoder method of every block.
    `average_messages` makes blocks pass up their average error rate, as in the
    paper, rather than the probability for this shot. The decision tree of a
    block in every layer but the outermost is walked, so those need small codes. */
    ConcatenatedDecoder(const ConcatenatedCode &code, const std::string &basis, double transmission,
                        const LossDecoder::PauliNoise &pauli, const std::string &method, bool average_messages);

    const ConcatenatedCode &code() const { return code_; }
    const std::string &basis() const { return basis_; }
    const std::string &method() const { return method_; }
    double transmission() const { return transmission_; }
    const LossDecoder::PauliNoise &pauli() const { return pauli_; }
    bool average_messages() const { return average_; }

    //! Decode once, with the measurements made by the caller.
    Reading decode(const Measure &measure) const;

    //! Exact probability that the logical measurement is not lost. Walks the outermost block's decision tree.
    double success_probability() const;
    /*! Exact probability that it is lost or wrong. Only with average messages:
    the messages of single shots have too many values to sum over. */
    double fault_probability() const;
    //! Monte Carlo at the decoder's noise, as LossDecoder::sample_faults: 0 right, 1 lost, 2 wrong.
    std::vector<uint8_t> sample_faults(size_t shots, uint64_t seed, uint64_t first_shot = 0) const;

  private:
    using Rates = LossDecoder::BasisRates;
    struct Node {
        LossDecoder::State state;
        LossDecoder::Next next;
        LossDecoder::Readout readout;  //!< once finished, on success
        int child[2] = {-1, -1};       //!< after a loss, after an arrival; -1 until first reached
    };
    //! The decoder of one layer's blocks for one basis, with the part of its decision tree seen so far.
    struct Block {
        std::unique_ptr<LossDecoder> decoder;
        mutable std::vector<Node> nodes;
    };
    Block make_block(const GraphCode &code, char basis, const Rates &below) const;
    static int add_node(const Block &b, LossDecoder::State state);
    static int step(const Block &b, int node, bool arrived);
    //! The chance that the logical qubit of a block arrives, and that it is then wrong.
    static std::pair<double, double> block_rates(const Block &b, const Rates &below);
    template <class Physical>
    Reading read(size_t layer, int basis, size_t index, bool signs, const Physical &physical) const;
    //! Read a block at the decoder's noise, with outcomes relative to the noiseless ones.
    Reading sample_block(size_t layer, int basis, uint64_t &rng) const;
    //! The mean error probability that such readings pass up.
    double sampled_flip(size_t layer, int basis) const;
    //! Forget large decision trees, between shots.
    void trim() const;
    const Block &block(size_t layer, int basis) const { return blocks_[layer][size_t(basis)]; }

    ConcatenatedCode code_;
    std::string basis_, method_;
    double transmission_;
    LossDecoder::PauliNoise pauli_;
    bool average_;
    int top_;  //!< the basis of the logical measurement: 0 X, 1 Y, 2 Z
    std::vector<std::array<Block, 3>> blocks_;  //!< by layer and basis; the outermost has only top_
    std::vector<Rates> below_;                  //!< the average rates of the qubits of each layer
    mutable std::optional<std::pair<double, double>> logical_rates_;
};

} // namespace graphsim

#endif // GRAPHSIM_CONCATENATED_H
