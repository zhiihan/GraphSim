# GraphRegister in JavaScript

The WebAssembly module's `GraphRegister` has the same methods as [the Python
class](/states/graphregister.md), with a few differences:

- `new gs.GraphRegister(n, seed)` takes the seed as a second argument.
- `VOP(v, "YC")` takes the name, and `VOP_index(v, 10)` the index.
- `measure(v, force, basis)` takes all three arguments.
- `adjacency_list()` returns sorted arrays.
- `fast_cphase` is a property: `gr.fast_cphase = true`. The library-wide
  default is `gs.set_default_fast_cphase(true)`.
- `copy()`, `reduced_form()` and `canonical_form()` return new registers, and
  every register must be freed with `delete()`.
- There is no `canonical_key()`; compare `vop_list()` and `adjacency_list()` of
  the canonical forms instead.

```js
const gr = new gs.GraphRegister(3, 42);   // seeded
gr.H(0); gr.H(1); gr.H(2);
gr.CZ(0, 1);
gr.measure(1, -1, "X");
gr.stabilizer_list();
gr.delete();
```
