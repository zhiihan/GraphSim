<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
    <img src="docs/_static/logo-light.svg" alt="GraphStateSim logo" width="120">
  </picture>
</p>

<!-- SPHINX-START -->

# GraphStateSim

This is a modified repository of Simon Anders' library GraphSim, using pybind11. GraphSim is able to simulate an important class of stabilizer circuits via a graph state representation with local clifford operators.

If you find this codebase useful, please cite the original paper [here](https://arxiv.org/abs/quant-ph/0504117).

Try the interactive web simulator, compiled with WebAssembly (experimental): 

[https://zhiihan.github.io/graphsim-wasm/](https://zhiihan.github.io/graphsim-wasm/).

**Claude was used to generate extensively in this codebase. Use at your own risk.**

## Installation

### PyPI

Install with pip:

```
pip install graphstatesim
```

Then in python, `import graphsim`.

### Building locally

To install, run
```
uv build
```

then navigate to the `dist/` folder and pip install the wheel.
```
uv pip install dist/*.whl
```

### WebAssembly (JavaScript)

GraphSim also builds as a WebAssembly ES module for browsers and Node, with the
same method names as the Python bindings:

```js
import createGraphSim from "./graphsim.mjs";

const gs = await createGraphSim();
const gr = new gs.GraphRegister(3);
gr.H(0); gr.H(1); gr.H(2);
gr.CZ(0, 1);
gr.measure(1, 0, "X");          // vertex, forced outcome (-1 = random), basis
console.log(gr.stabilizer_list());
gr.delete();                     // registers live in WebAssembly memory
```

Prebuilt `graphsim.mjs` files are attached to each GitHub release. To build it
yourself, install [Emscripten](https://emscripten.org/docs/getting_started/)
and run:

```
wasm/build.sh        # writes wasm/dist/graphsim.mjs
node wasm/test.mjs   # tests the built module
```

### Circuits (Stim subset)

`graphsim.Circuit` reads and writes a subset of
[Stim's circuit language](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md),
with the same instruction names, arguments, targets and `rec[-k]` lookbacks.
Every circuit GraphSim accepts is also a valid `stim.Circuit`, and
`stim.Circuit(str(c))` round-trips. Circuits run on a `GraphRegister`.

```python
import graphsim

# Fuse two 2-qubit graph states with a ZZ-biased fusion on qubits 1 and 2:
# loss (heralded erasure), fusion failure (XX outcome lost) and
# distinguishability (XX flipped).
c = graphsim.Circuit("""
    H 0 1 2 3
    CZ 0 1 2 3
    HERALDED_ERASE(0.05) 1
    HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
    Z_ERROR(0.05) 1
    MPP X1*X2 Z1*Z2
    MX 0 3
    DETECTOR rec[-1] rec[-2] rec[-3]
""")

shot = c.simulate_shot(seed=1)    # one shot on a GraphRegister
shot.measurements                 # record, herald bits included
shot.detectors                    # detection events (XOR the noiseless parity)
shot.register.stabilizer_list()   # the state after the shot

c.compile_sampler(seed=1).sample(1000)            # (1000, num_measurements)
c.compile_detector_sampler(seed=1).sample(1000)   # (1000, num_detectors)
```

Supported instructions (`graphsim.supported_gates()`):

| Group | Instructions |
| --- | --- |
| Gates | `I X Y Z H S S_DAG SQRT_X SQRT_X_DAG SQRT_Y SQRT_Y_DAG H_XY H_YZ H_NXY H_NXZ H_NYZ C_XYZ C_ZYX C_NXYZ C_XNYZ C_XYNZ C_NZYX C_ZNYX C_ZYNX CX CY CZ SWAP` |
| Measurement and reset | `M MX MY R RX RY MR MRX MRY MXX MYY MZZ MPP` |
| Noise | `X_ERROR Y_ERROR Z_ERROR DEPOLARIZE1 DEPOLARIZE2 PAULI_CHANNEL_1 PAULI_CHANNEL_2 E ELSE_CORRELATED_ERROR HERALDED_ERASE HERALDED_PAULI_CHANNEL_1` |
| Annotations | `DETECTOR OBSERVABLE_INCLUDE QUBIT_COORDS SHIFT_COORDS TICK REPEAT` |

`CX`, `CY` and `CZ` also take a measurement record target as the control
(`CX rec[-1] 3`): classical feedback, as in Stim.

Stim aliases such as `CNOT`, `MZ` and `CORRELATED_ERROR` are accepted and
printed under their canonical names. Other Stim instructions are rejected with
an error, as are `MPP` products that repeat a qubit. The samplers are
Pauli-frame samplers like Stim's: one noiseless GraphSim shot as a reference,
then bit-packed Pauli frames for the shots, at about Stim's speed. A seed gives
the same samples on every machine and for any batch size. To decode with
[sinter](https://pypi.org/project/sinter/), which is installed by default, use the
`graphsim.circuit` module (`SinterAdapter`, `sinter_decoders`, and
`collect`, a sinter.collect alternative with progress bars). `pip install "graphstatesim[extra]"` adds pymatching and matplotlib (for `graphsim.draw`).

The WebAssembly module has the same `Circuit` class. Optional arguments are
positional (`simulate_shot(seed)`, `compile_sampler(seed)`), and
`shot.register()` returns a new `GraphRegister` to `delete()`.

### Graph codes

`graphsim.GraphCode` reads a quantum error-correcting code off a register: mark
$k$ vertices as inputs, and the other $n$ are the code qubits of an
$[[n, k, d]]$ code (Schlingemann and Werner,
[quant-ph/0012111](https://arxiv.org/abs/quant-ph/0012111)). It works for any
stabilizer state, VOPs included, so every stabilizer code can be loaded.

```python
reg = graphsim.GraphRegister(6)
for v in range(6):
    reg.H(v)
for i in range(5):  # a 5-cycle, and vertex 5 joined to every vertex
    reg.CZ(i, (i + 1) % 5)
    reg.CZ(5, i)

code = graphsim.GraphCode(reg, inputs=[5])
code.n, code.k, code.distance()   # (5, 1, 3)
code.stabilizers()                # ['+XIXZZ', '+ZIZYY', '+IXZZX', '+IZYYZ']
code.logical_x(), code.logical_z()
code.encoder_circuit()            # CZs, MX on the inputs, then feedback
```

The distance is exact. The encoder is a `Circuit` that measures the inputs in
$X$ and fixes the outcomes with classical feedback (`CZ rec[-1] 3`). The
WebAssembly module has the same class, with `n()`, `k()`, `inputs()` and
`qubits()` as methods. See the documentation for how it works.

`graphsim.LossDecoder(code, basis)` measures a logical qubit under photon loss, in C++:
`basis` is `"X"`, `"Y"` or `"Z"` for a logical Pauli, or `"arbitrary"` for any basis of a one-qubit code.
It chooses the next code qubit to measure from which earlier ones were lost, and
`success_probability(eta)` is exact. The pentagon code breaks even at 38% loss for a Pauli and
23% for an arbitrary basis, as in Bell, Pettersson and Paesani,
[PRX Quantum 4, 020328](https://doi.org/10.1103/PRXQuantum.4.020328).

### Same results on every platform

Every build (Linux, macOS, Windows, WebAssembly) produces the identical graph
and vertex operators for the same operations, not just an equivalent state:
when GraphSim has to pick a neighbor (X measurements, CZ gates), it picks the
lowest-numbered one. The Python and WebAssembly tests check that the stored
graph does not depend on the order edges were added in.

## Tests

```
uv run --group dev pytest      # builds the extension and runs the tests
uv run --group dev ruff check .
```

The tests include:

- **Stim comparison** (`tests/circuit/test_compare_stim.py`): random Clifford circuits
  with Pauli measurements run in both GraphSim and
  [Stim](https://github.com/quantumlib/Stim), which must agree.
- **Local Clifford names** (`tests/core/test_local_clifford_mapping.py`): the 24
  vertex operators checked against products of H and S matrices.
- **Stabilizer graphs** (`tests/core/test_stabilizer_graph.py`): states drawn in the
  notation of Elliott, Eastin and Caves
  ([quant-ph/0703278](https://arxiv.org/abs/quant-ph/0703278)) and checked
  against the stored state. These are the same checks as
  [graphsim-wasm](https://github.com/zhiihan/graphsim-wasm)'s.
- **Neighbor order** (`tests/core/test_neighbor_order.py`): the stored graph does
  not depend on the order edges were added in.
- **Circuits** (`tests/circuit/test_circuit.py`): circuit text round-trips through
  Stim; every gate, measurement and reset matches Stim's tableau simulator on
  random circuits; and noisy circuits give the same outcome frequencies as
  Stim's samplers.
- **Frame samplers** (`tests/circuit/test_frame_sampler.py`): the Pauli-frame samplers
  give the same outcome frequencies as exact per-shot GraphSim simulation, on
  hand-picked and random circuits with every instruction, and a seed's samples
  do not depend on batching or the machine.

CI runs ruff and pytest on every pull request and on pushes to `master`.

## Documentation

The documentation is organised like a book. Each chapter builds on the one before, and the reference pages come last:

https://graphsim.readthedocs.io/en/latest/

Core:

1. **Start here** (`docs/start/`): install and a five-minute quickstart.
2. **States** (`docs/states/`): `graphsim.GraphRegister`, `graphsim.draw`, how GraphSim simulates, canonical forms and LC classes.

Adaptive decoding for photonics (top level of `graphsim`):

3. **Codes** (`docs/codes/`): `graphsim.GraphCode` and loading existing codes.
4. **Loss-tolerant decoding** (`docs/loss-decoding/`): `graphsim.LossDecoder` and its methods.
5. **Sampling loss decoding** (`docs/loss-sampling/`): estimating success by sampling.
6. **Fusion decoding** (`docs/fusion-decoding/`): `graphsim.FusionDecoder`.

Circuits and QEC, Stim and sinter style (`graphsim.circuit`):

7. **Circuits** (`docs/circuits/`): building and running circuits, noise and sampling.

The C++ sources (`src/core`, `src/circuit`, `src/adaptive`) and the tests
(`tests/core`, `tests/circuit`, `tests/adaptive`) are split the same way.
`circuit` never depends on `adaptive`.

Reference pages (`docs/reference/`), the API (`docs/api/`) and the JavaScript
guides (`docs/javascript/`) come last. The generated 2005 documentation that
used to live in `legacy_docs/` is in the git history.

## License

> This is GraphSim, a library to simulate stabilizer quantum circuits.
>
> - Author: Simon Anders, sanders@fs.tum.de, University of Innsbruck
> - Version: v.10 (initial release)
> - Date: 1 Feb 2005 (last change), 18 Apr 2005 (release prep)
> - (c) 2005, released under GPL
>
> For information about this package, please read
> - the paper describing the algorithm:
>      S. Anders, H. J. Briegel:
>      Fast Simulation of Stabilizer Circuits using a Graph State Formalism
>      quant-ph/0504117
> - the file COPYING for the text of the GPL
>
> If you use this paper for scientific work, please cite the paper 
> referenced above in your publication.
     
In case of problems, please submit an issue.
