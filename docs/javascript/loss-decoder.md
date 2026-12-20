# LossDecoder in JavaScript

The WebAssembly module has [`LossDecoder`](/loss-decoding/index.md) with method `"register"` only. The
calls that walk the whole decision tree (`success_probability`,
`success_polynomial`, `outcome_counts`, `break_even_loss`) and the ones only
`"enumerate"` has (`logical_operators`, `strategies`) are left out. Results
are plain objects, and `success` is `null` until decoding finishes.

```js
const code = gs.GraphCode.from_edges([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], 0);
const dec = new gs.LossDecoder(code, "Z");      // or (code, basis, logical, transmission)
dec.decode([]);              // {finished: false, success: null, next: {qubit, basis}, ...}
dec.decode([true, false]);   // after one success and one loss
dec.loss_distance();         // 2
dec.sample_shots(0.8, 1000, 7);   // Uint8Array, 1 where decoding succeeded
dec.sample_shot(0.8, 7, 12);      // shot 12 of that batch, as a decoding
dec.logical_outcome(outcomes, results);  // Pauli bases, after success
dec.delete();
code.delete();
```

`sample_shot` replaces Python's `LossDecoder.shot_seed`, whose 64-bit seeds a
JavaScript number cannot hold.
