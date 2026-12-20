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

The algorithm is {cite:t}`anders2006`. Please cite this paper if you use
GraphSim.

Graph states and local Cliffords: {cite:t}`hein2004`,
{cite:t}`vandennest2004`, and {cite:t}`elliott2008`, whose notation for
stabilizer states the test suite uses. The reduced and canonical forms in
[Canonical forms](/states/canonical.md) and the fast CZ rules in
[Settings](/reference/settings.md) are from {cite:t}`hu2022`.

Circuits and noise: {py:class}`graphsim.Circuit` uses the circuit format of Stim
{cite:p}`gidney2021`, documented in
[its file format reference](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md).

Further reading: {cite:t}`murg2008`, which was bundled with the old
documentation.

```{bibliography}
:all:
```
