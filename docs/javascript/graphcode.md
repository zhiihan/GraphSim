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

`GraphCode.from_edges(edges, input, numVertices)` and
`GraphCode.from_circuit(circuit, input, seed)` are class functions, with the
last argument optional and edges as `[[a, b], ...]`:

```js
const pentagon = gs.GraphCode.from_edges([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], 0);
pentagon.n(), pentagon.distance();     // 4, 2
pentagon.delete();
```
