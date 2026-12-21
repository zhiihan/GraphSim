# Install

GraphStateSim needs Python 3.12 or later. Install it from PyPI:

```bash
pip install graphstatesim
```

Then in Python, `import graphsim`. This also installs sinter, Stim and rich,
which the [sampling](/circuits/index.md) tools use. The `extra` extra adds
pymatching, sinter's usual decoder, and matplotlib, for
[`graphsim.draw`](/states/drawing.md):

```bash
pip install "graphstatesim[extra]"
```

To check the install:

```python
>>> import graphsim
>>> graphsim.GraphRegister(2).stabilizer_list()
['+ZI', '+IZ']
```

## Building from source

Clone the repository and build the wheel with [uv](https://docs.astral.sh/uv/):

```bash
uv build
uv pip install dist/*.whl
```

or run the tests straight from the checkout, which builds the C++ extension
first:

```bash
uv run --group dev pytest
```

## WebAssembly

GraphSim also builds as a WebAssembly module for browsers and Node. Prebuilt
`graphsim.mjs` files are attached to each GitHub release; see
[JavaScript](/javascript/index.md) for how to call it.
