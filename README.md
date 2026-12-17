<!-- SPHINX-START -->

# GraphStateSim

This is a modified repository of Simon Anders' library GraphSim, using pybind11. GraphSim is able to simulate an important class of stabilizer circuits via a graph state representation with local clifford operators.

If you find this codebase useful, please cite the original paper [here](https://arxiv.org/abs/quant-ph/0504117).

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

- **Stim comparison** (`tests/test_compare_stim.py`): random Clifford circuits
  with Pauli measurements run in both GraphSim and
  [Stim](https://github.com/quantumlib/Stim), which must agree.
- **Local Clifford names** (`tests/test_local_clifford_mapping.py`): the 24
  vertex operators checked against products of H and S matrices.
- **Stabilizer graphs** (`tests/test_stabilizer_graph.py`): states drawn in the
  notation of Elliott, Eastin and Caves
  ([quant-ph/0703278](https://arxiv.org/abs/quant-ph/0703278)) and checked
  against the stored state. These are the same checks as
  [graphsim-wasm](https://github.com/zhiihan/graphsim-wasm)'s.
- **Neighbor order** (`tests/test_neighbor_order.py`): the stored graph does
  not depend on the order edges were added in.

CI runs ruff and pytest on every pull request and on pushes to `master`.

## Documentation

Documentation regarding the python bindings can be found at:

https://graphsim.readthedocs.io/en/latest/

## License

This code is not actively supported or maintained, but pull requests for minor bug fixes will be accepted.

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
> - the documentation of the C++ library in doc/html/index.html
> - the documentation of the Python bindings in doc/graphsim_py.html
> - the file COPYING for the text of the GPL
>
> If you use this paper for scientific work, please cite the paper 
> referenced above in your publication.
     
In case of problems, please submit an issue.
