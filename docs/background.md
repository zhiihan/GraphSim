# Background and references

## How GraphSim works

GraphSim stores an $n$-qubit stabilizer state as a graph state plus one local
Clifford operator per qubit, the vertex operator (VOP). Every stabilizer state
can be written this way. Single-qubit Cliffords only change a VOP. A CZ, or a
Pauli measurement, rewrites the graph near the qubits involved, using local
complementation to make the VOPs simple enough first. Memory grows with the
number of edges rather than $n^2$, which is what makes large, sparse states
cheap. The algorithm is in Anders and Briegel (below), and
[GraphRegister](graphregister.md) shows the representation from Python.

## The C++ core

The Python and WebAssembly modules are thin bindings over a small C++ library
in `src/`. The headers have Doxygen-style comments, and are the reference for
the internals.

| File | Contents |
| --- | --- |
| `graphsim.h`, `graphsim.cpp` | `GraphRegister`: the graph, VOPs, gates, measurements, local complementation |
| `loccliff.h`, `loccliff.cpp` | `LocCliffOp`: the 24 single-qubit Cliffords, with multiplication and conjugation tables |
| `stabilizer.h`, `stabilizer.cpp` | `Stabilizer`: a register's state as an explicit list of stabilizer generators |
| `circuit.h`, `circuit.cpp` | `Circuit`: the Stim-compatible circuit format, noise channels and samplers ([Circuits](circuit.md)) |
| `bindings.cpp`, `bindings_circuit.cpp` | Python bindings (pybind11) |
| `bindings_wasm.cpp` | JavaScript bindings (Emscripten) |
| `cphase.tbl`, `multtbl.tbl` | Lookup tables used by the CZ gate and by VOP multiplication |
| `*.nb` | Mathematica notebooks from the original release, used to derive those tables |
| `gstest.cpp` | A small C++ program that applies random gates, from the original release |

The original 2005 release shipped generated Doxygen HTML and LaTeX, and a page
for its SWIG-based Python bindings. Those described an API that has since
changed, and were removed from the repository. They remain in its git
history.

## References

The algorithm:

- S. Anders and H. J. Briegel, *Fast simulation of stabilizer circuits using a
  graph-state representation*, Phys. Rev. A **73**, 022334 (2006),
  [arXiv:quant-ph/0504117](https://arxiv.org/abs/quant-ph/0504117). Please
  cite this paper if you use GraphSim.

Graph states and local Cliffords:

- M. Hein, J. Eisert and H. J. Briegel, *Multiparty entanglement in graph
  states*, Phys. Rev. A **69**, 062311 (2004),
  [arXiv:quant-ph/0307130](https://arxiv.org/abs/quant-ph/0307130).
- M. Van den Nest, J. Dehaene and B. De Moor, *Graphical description of the
  action of local Clifford transformations on graph states*, Phys. Rev. A
  **69**, 022316 (2004),
  [arXiv:quant-ph/0308151](https://arxiv.org/abs/quant-ph/0308151).
- M. B. Elliott, B. Eastin and C. M. Caves, *Graphical description of the
  action of Clifford operators on stabilizer states*,
  [arXiv:quant-ph/0703278](https://arxiv.org/abs/quant-ph/0703278). The test
  suite uses its notation for stabilizer states.
- T. Hsieh, Y. Lim and H. Wang, *Improved graph formalism for quantum circuit
  simulation*, [arXiv:2109.10210](https://arxiv.org/abs/2109.10210). The
  reduced and canonical forms in [Canonical forms](canonical.md).

Circuits and noise:

- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum **5**, 497
  (2021), [arXiv:2103.02202](https://arxiv.org/abs/2103.02202).
  `graphsim.Circuit` uses Stim's circuit format, documented in
  [its file format reference](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md).

Further reading:

- V. Murg, *Classical and Quantum Simulations of Many-Body Systems*, PhD
  thesis, Technische Universität München (2008). It was bundled with the old
  documentation.
