# Background and references

The algorithm is explained in [How GraphSim simulates](/states/simulation.md). This page lists the C++ core and the references.


## The C++ core

The Python and WebAssembly modules are thin bindings over a small C++ library
in `src/`. The headers have Doxygen-style comments, and are the reference for
the internals.

| File | Contents |
| --- | --- |
| `graphsim.h`, `graphsim.cpp` | {py:class}`GraphRegister <graphsim.GraphRegister>`: the graph, VOPs, gates, measurements, local complementation |
| `loccliff.h`, `loccliff.cpp` | {py:class}`LocCliffOp <graphsim.LocCliffOp>`: the 24 single-qubit Cliffords, with multiplication and conjugation tables |
| `stabilizer.h`, `stabilizer.cpp` | `Stabilizer`: a register's state as an explicit list of stabilizer generators |
| `circuit.h`, `circuit.cpp` | {py:class}`Circuit <graphsim.Circuit>`: the Stim-compatible circuit format, noise channels and samplers ([Circuits](/circuits/circuits.md)) |
| `bindings.cpp`, `bindings_circuit.cpp` | Python bindings (pybind11) |
| `bindings_wasm.cpp` | JavaScript bindings (Emscripten) |
| `cphase.tbl`, `multtbl.tbl` | Lookup tables used by the CZ gate and by VOP multiplication |
| `*.nb` | Mathematica notebooks from the original release, used to derive those tables |

The original 2005 release shipped generated Doxygen HTML and LaTeX, and a page
for its SWIG-based Python bindings. Those described an API that has since
changed, and were removed from the repository. They remain in its git
history.

## References

The algorithm is from {cite:t}`anders2006`, *Fast simulation of stabilizer circuits
using a graph-state representation*
([arXiv:quant-ph/0504117](https://arxiv.org/abs/quant-ph/0504117),
[Phys. Rev. A 73, 022334](https://doi.org/10.1103/PhysRevA.73.022334)). Please cite
this paper if you use GraphSim.

Simulating stabilizer circuits: {cite:t}`gottesman1998` presents the Gottesman-Knill
theorem ([arXiv:quant-ph/9807006](https://arxiv.org/abs/quant-ph/9807006)), and
{cite:t}`aaronson2004` the tableau simulator CHP, which the paper above compares
GraphSim with ([arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)).

Graph states and local Cliffords: {cite:t}`hein2004` describe graph states and how
measurements change them
([arXiv:quant-ph/0307130](https://arxiv.org/abs/quant-ph/0307130)).
{cite:t}`vandennest2004` show that every stabilizer state is a graph state up to local
Cliffords, and that local complementation connects the equivalent graphs
([arXiv:quant-ph/0308151](https://arxiv.org/abs/quant-ph/0308151)). The test suite uses
the notation for stabilizer states of {cite:t}`elliott2008`
([arXiv:quant-ph/0703278](https://arxiv.org/abs/quant-ph/0703278)). The reduced and
canonical forms in [Canonical forms](/states/canonical.md) and the fast CZ rules in
[Settings](/reference/settings.md) are from {cite:t}`hu2022`
([arXiv:2109.10210](https://arxiv.org/abs/2109.10210)).

Circuits and noise: {py:class}`graphsim.Circuit` uses the circuit format of Stim
{cite:p}`gidney2021`, documented in
[its file format reference](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md).

Further reading: {cite:t}`murg2008`, which was bundled with the old
documentation.

```{bibliography}
:all:
```
