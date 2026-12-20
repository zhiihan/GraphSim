# JavaScript

The WebAssembly build has the same classes as the Python package, with a few differences in how they are called. Build it with `wasm/build.sh`, or take `graphsim.mjs` from a GitHub release. Objects live in WebAssembly memory, so free each with `delete()`.

```{toctree}
:maxdepth: 1

graphregister.md
circuit.md
graphcode.md
loss-decoder.md
canonical.md
```
