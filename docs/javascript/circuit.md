# Circuit in JavaScript

The WebAssembly module has the same class as [the Python `Circuit`](/circuits/circuits.md). Optional arguments are
positional, results are plain arrays of 0 and 1, and objects that live in
WebAssembly memory need `delete()`:

```js
import createGraphSim from "./graphsim.mjs";

const gs = await createGraphSim();
const c = new gs.Circuit("H 0\nCX 0 1");
c.append("X_ERROR", [0], [0.1]);
c.append_from_stim_program_text("M 0 1\nDETECTOR rec[-1] rec[-2]");

const shot = c.simulate_shot(7);        // or simulate_shot() for a random seed
shot.measurements;                      // e.g. [1, 1]
shot.detectors;                         // [1] when the X_ERROR fired
shot.erased;                            // [0, 0]: no qubit was lost
shot.flipped;                           // [1, 0] when the X_ERROR fired
shot.frame;                             // "XI" when the X_ERROR fired
shot.errors;                            // e.g. [{gate: "X_ERROR", instruction: 2, qubits: [0],
                                        //        paulis: "X", measurement: null}]
const reg = shot.register();            // a new GraphRegister
reg.adjacency_list();
reg.delete();
shot.delete();

const sampler = c.compile_detector_sampler(1);
sampler.sample(100, { append_observables: true });
sampler.delete();
c.delete();
```

Errors, such as an unsupported instruction, are thrown as JavaScript
`Error`s.
