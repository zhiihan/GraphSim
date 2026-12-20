# GraphCode in JavaScript

The WebAssembly module has the same class as [the Python `GraphCode`](/codes/graph-codes.md). `n()`, `k()`, `inputs()`,
`qubits()` and `register()` are methods, `distance()` and
`min_weight_logical()` return `null` above `maxWeight`, and the code and
circuits it returns must be freed with `delete()`:

```js
const code = new gs.GraphCode(reg, [5]);
code.n(), code.k(), code.distance();   // 5, 1, 3
code.stabilizers();                    // ["+XIXZZ", ...]
const enc = code.encoder_circuit();
console.log(enc.str());
enc.delete();
code.delete();
```
