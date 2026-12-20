# Canonical forms in JavaScript

The WebAssembly module has the [same methods as Python](/states/canonical.md) except `canonical_key()`,
`lc_equivalent()` and `lc_operation()`. To
compare states there, compare `vop_list()` and `adjacency_list()` of the
canonical forms, or `canonical_stabilizers()`. `reduced_form()` and
`canonical_form()` return new registers to `delete()`.

```js
const c = gr.canonical_form();
JSON.stringify([c.vop_list(), c.adjacency_list()]);
c.delete();
```
