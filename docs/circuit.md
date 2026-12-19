# Circuits

{py:class}`graphsim.Circuit` describes a stabilizer circuit, with noise, in a subset of
[Stim's circuit language](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md)
and runs it on a {class}`graphsim.GraphRegister`. The instruction names,
arguments, targets and measurement record lookbacks are Stim's, so:

- every circuit GraphSim accepts is also a valid `stim.Circuit`, and
  `stim.Circuit(str(c))` gives back the same circuit;
- the Python API follows `stim.Circuit` where the two overlap.

What GraphSim adds is {meth}`~graphsim.Circuit.simulate_shot`, which runs one
shot and hands back the graph state it ends in.

## A first circuit

```python
>>> import graphsim

>>> c = graphsim.Circuit("""
...     H 0
...     CX 0 1
...     M 0 1
...     DETECTOR rec[-1] rec[-2]
... """)

>>> shot = c.simulate_shot(seed=7)
>>> shot.measurements  # both True or both False, depending on the seed
array([ True,  True])
>>> shot.detectors  # the two outcomes always agree
array([False])
>>> shot.register.stabilizer_list()  # the state after the measurements
['-ZI', '-IZ']
```

A circuit is text, one instruction per line. Each line is a name, optional
arguments in parentheses, and targets:

```text
X_ERROR(0.01) 0 1 2      # name, one argument, three qubit targets
MPP X0*X1 Z0*Z1          # Pauli products joined with *
M !3                     # ! inverts the recorded result
DETECTOR rec[-1] rec[-3] # rec[-k] is the k-th most recent measurement
REPEAT 10 {
    ...
}
```

Comments start with `#`, and names are not case-sensitive. Stim's aliases
(`CNOT`, `ZCZ`, `MZ`, `CORRELATED_ERROR`, ...) are accepted and printed
under their canonical names.

## Supported instructions

{func}`graphsim.supported_gates` lists them. Anything else, including Stim
instructions GraphSim doesn't support yet, raises `ValueError`.

| Group | Instructions | Targets |
| --- | --- | --- |
| Single-qubit gates | `I X Y Z H S S_DAG SQRT_X SQRT_X_DAG SQRT_Y SQRT_Y_DAG H_XY H_YZ H_NXY H_NXZ H_NYZ C_XYZ C_ZYX C_NXYZ C_XNYZ C_XYNZ C_NZYX C_ZNYX C_ZYNX` | qubits |
| Two-qubit gates | `CX CY CZ SWAP` | pairs of qubits; `rec[-k]` as a control for classical feedback |
| Measurement | `M MX MY`, measure-and-reset `MR MRX MRY` | qubits, `!` allowed |
| Reset | `R RX RY` | qubits |
| Pauli products | `MXX MYY MZZ` (pairs), `MPP` (any product) | qubits or `X0*Y1*Z2`, `!` allowed |
| Pauli noise | `X_ERROR Y_ERROR Z_ERROR DEPOLARIZE1 PAULI_CHANNEL_1` | qubits |
| Two-qubit noise | `DEPOLARIZE2 PAULI_CHANNEL_2` | pairs of qubits |
| Correlated noise | `E` (`CORRELATED_ERROR`), `ELSE_CORRELATED_ERROR` | Paulis, e.g. `X0 Z1` |
| Heralded noise | `HERALDED_ERASE HERALDED_PAULI_CHANNEL_1` | qubits |
| Annotations | `DETECTOR OBSERVABLE_INCLUDE QUBIT_COORDS SHIFT_COORDS TICK` | `rec[-k]` |
| Blocks | `REPEAT n { ... }` | |

Arguments follow Stim:

- `M(p)`, `MX(p)`, `MR(p)`, `MXX(p)`, `MPP(p)`: flip the recorded result with
  probability $p$. The state is not affected.
- `X_ERROR(p)`: apply $X$ with probability $p$. Likewise for `Y_ERROR` and
  `Z_ERROR`.
- `DEPOLARIZE1(p)`: apply $X$, $Y$ or $Z$, each with probability $p/3$.
- `PAULI_CHANNEL_1(px, py, pz)`: apply $X$, $Y$ or $Z$ with probabilities
  $p_x$, $p_y$ and $p_z$.
- `DEPOLARIZE2(p)`: apply each of the 15 non-identity two-qubit Paulis with
  probability $p/15$.
- `PAULI_CHANNEL_2(pix, piy, piz, pxi, pxx, ..., pzz)`: 15 probabilities, in
  the order $IX$, $IY$, $IZ$, $XI$, $XX$, $XY$, $XZ$, $YI$, $YX$, $YY$, $YZ$,
  $ZI$, $ZX$, $ZY$, $ZZ$.
- `E(p) X0 Z1`: apply the whole product with probability $p$.
  `ELSE_CORRELATED_ERROR(q) ...` right after it applies its product with
  probability $q$, but only if no earlier error in the chain fired.
- `HERALDED_ERASE(p)`: with probability $p$, the qubit is lost: it becomes
  fully mixed. Either way, record a herald bit saying whether it happened.
  See {ref}`photon-loss` for how GraphSim carries this out.
- `HERALDED_PAULI_CHANNEL_1(pi, px, py, pz)`: the herald fires with
  probability $p_i + p_x + p_y + p_z$, and then applies $I$, $X$, $Y$ or $Z$
  according to those probabilities. The herald bit is recorded.
- `DETECTOR(x, y, t)`, `QUBIT_COORDS(x, y)`, `SHIFT_COORDS(...)`: the
  coordinates are kept and printed. They don't affect the simulation.
- `OBSERVABLE_INCLUDE(k)`: add the targets' parity to logical observable $k$.
- `CX rec[-k] q`, `CY rec[-k] q`, `CZ rec[-k] q`: classical feedback, as in
  Stim. Apply $X$, $Y$ or $Z$ to qubit $q$ if the recorded result is 1. The
  record target must be the control (first of the pair), except for `CZ`,
  where either side can be. `SWAP` takes no record targets.

Every herald bit takes a place in the measurement record, so `rec[-k]` and
{py:obj}`num_measurements <graphsim.Circuit.num_measurements>` count them, as in Stim.

Two restrictions go beyond Stim's:

- An `MPP` product may not repeat a qubit (`X0*Z0` is rejected).
- `ELSE_CORRELATED_ERROR` must directly follow `E` or another
  `ELSE_CORRELATED_ERROR`.

## Building a circuit in Python

{meth}`~graphsim.Circuit.append` takes a name, targets and arguments, like
`stim.Circuit.append`. Targets can be ints (qubits), strings in circuit
syntax, or {class}`~graphsim.GateTarget` objects from the `target_*`
helpers:

```python
>>> c = graphsim.Circuit()
>>> c.append("H", [0, 1])
>>> c.append("DEPOLARIZE1", [0, 1], 0.01)
>>> c.append("MPP", [graphsim.target_x(0), graphsim.target_combiner(), graphsim.target_x(1)])
>>> c.append("MPP", "Z0*Z1")  # the same, as text
>>> c.append("M", [graphsim.target_inv(0), 1])  # M !0 1
>>> c.append("DETECTOR", [graphsim.target_rec(-1), graphsim.target_rec(-3)], [0, 0])
>>> print(c)
H 0 1
DEPOLARIZE1(0.01) 0 1
MPP X0*X1 Z0*Z1
M !0 1
DETECTOR(0, 0) rec[-1] rec[-3]
```

Consecutive instructions with the same name and arguments are merged, as Stim
does: `H 0` followed by `H 1` becomes `H 0 1`.

Circuits combine like Stim's:

```python
>>> round_ = graphsim.Circuit("CX 0 1\nMR 1\nDETECTOR rec[-1]")
>>> memory = graphsim.Circuit("R 0 1") + round_ * 5     # * makes a REPEAT block
>>> memory += graphsim.Circuit("M 0")
>>> len(memory), memory.num_measurements, memory.num_detectors
(3, 6, 5)
```

Iterating over a circuit gives {class}`~graphsim.CircuitInstruction` and
{class}`~graphsim.CircuitRepeatBlock` objects, which can be appended to
another circuit:

```python
>>> for item in memory:
...     if isinstance(item, graphsim.CircuitRepeatBlock):
...         print("REPEAT", item.repeat_count, "times:", item.body_copy())
...     else:
...         print(item.name, item.targets_copy(), item.gate_args_copy())
...
R [graphsim.GateTarget(0), graphsim.GateTarget(1)] []
REPEAT 5 times: CX 0 1
MR 1
DETECTOR rec[-1]
M [graphsim.GateTarget(0)] []
```

## Running a circuit

### One shot

{meth}`~graphsim.Circuit.simulate_shot` runs the circuit once on a fresh
register, with every qubit starting in $|0\rangle$. It returns a
{class}`~graphsim.ShotResult`:

| Attribute | Contents |
| --- | --- |
| {py:obj}`measurements <graphsim.ShotResult.measurements>` | bool array: the measurement record, herald bits included |
| {py:obj}`detectors <graphsim.ShotResult.detectors>` | bool array: one detection event per `DETECTOR` |
| {py:obj}`observables <graphsim.ShotResult.observables>` | bool array: one flip per observable index |
| {py:obj}`register <graphsim.ShotResult.register>` | a copy of the {class}`~graphsim.GraphRegister` after the shot |
| {py:obj}`erased <graphsim.ShotResult.erased>` | bool array, one flag per record entry: the measurement saw a lost qubit |
| {py:obj}`errors <graphsim.ShotResult.errors>` | list of {class}`~graphsim.NoiseEvent`: the noise that fired, in order |
| {py:obj}`flipped <graphsim.ShotResult.flipped>` | bool array, one flag per record entry: noise flipped the result |
| {py:obj}`frame <graphsim.ShotResult.frame>` | the Pauli frame at the end, one of `I X Y Z` per qubit |

The seed decides everything random in the shot: noise, heralds and random
measurement outcomes. The same seed always gives the same shot, on every
platform. Leave it out for a random seed.

```python
>>> shot = c.simulate_shot(seed=3)
>>> shot.register.adjacency_list()  # the graph the shot ends in
[set(), set()]
>>> shot.register.vop_list()  # its vertex operators
['XC', 'ZC']
```

### Which noise fired

{py:obj}`errors <graphsim.ShotResult.errors>` lists every noise event of the shot as a
{class}`~graphsim.NoiseEvent`, in the order it fired:

| Attribute | Contents |
| --- | --- |
| {py:obj}`gate <graphsim.NoiseEvent.gate>` | the instruction's name, e.g. `"Z_ERROR"` |
| {py:obj}`instruction <graphsim.NoiseEvent.instruction>` | the instruction's position among those executed, counting from 0, with `REPEAT` blocks unrolled |
| {py:obj}`qubits <graphsim.NoiseEvent.qubits>` | the qubits it acted on |
| {py:obj}`paulis <graphsim.NoiseEvent.paulis>` | one Pauli per qubit, e.g. `"XZ"`; empty for a flipped measurement result |
| {py:obj}`measurement <graphsim.NoiseEvent.measurement>` | the record entry it wrote (a herald bit) or flipped (`M(p)` and the like), or `None` for Pauli noise |

```python
>>> shot = graphsim.Circuit("H 0\nZ_ERROR(1) 0\nMX(1) 0").simulate_shot(seed=1)
>>> shot.errors
[graphsim.NoiseEvent(gate='Z_ERROR', instruction=1, qubits=[0], paulis='Z', measurement=None),
 graphsim.NoiseEvent(gate='MX', instruction=2, qubits=[0], paulis='', measurement=0)]
```

This is the shot's ground truth, for drawing or checking a noise model. A
decoder should only see the measurement record and the {py:obj}`erased <graphsim.ShotResult.erased>` flags.

### Which results noise flipped

GraphSim carries a Pauli frame through the shot, like Stim's frame
simulator: the product of the Pauli noise so far, pushed through every gate.
A result is in {py:obj}`flipped <graphsim.ShotResult.flipped>` when a measurement flip (`M(p)` and the like) fired
on it, or when the frame anticommutes with what was measured. {py:obj}`frame <graphsim.ShotResult.frame>` is the
frame left at the end, so `"IXZ"` means the state carries an $X$ on qubit 1
and a $Z$ on qubit 2 relative to a noiseless shot.

Loss is not part of the frame: a lost qubit's results are in {py:obj}`erased <graphsim.ShotResult.erased>`
instead. Without loss, each detection event is exactly the parity of the
{py:obj}`flipped <graphsim.ShotResult.flipped>` results its detector reads.

```python
>>> shot = graphsim.Circuit("X_ERROR(1) 0\nCX 0 1\nM 0 1").simulate_shot(seed=1)
>>> shot.flipped  # the X spread to qubit 1
array([ True,  True])
>>> shot.frame
'XX'
```

### Detectors and observables

A `DETECTOR` is a parity of measurement results that is always the same when
there is no noise. As in Stim, {py:obj}`detectors <graphsim.ShotResult.detectors>` and {py:obj}`observables <graphsim.ShotResult.observables>` report
detection events: the parity in this shot XOR its value in a noiseless
reference shot. A `True` means noise flipped it.

GraphSim does not check that a detector really is deterministic. One that
isn't will fire at random even without noise.

### Many shots

The samplers return arrays shaped like Stim's:

```python
>>> m = c.compile_sampler(seed=1).sample(1000)
>>> m.shape  # (1000, c.num_measurements)
(1000, 4)

>>> s = c.compile_detector_sampler(seed=1)
>>> s.sample(1000).shape  # (1000, c.num_detectors)
(1000, 1)
>>> s.sample(1000, append_observables=True).shape  # detectors, then observables
(1000, 1)
>>> det, obs = s.sample(1000, separate_observables=True)
```

The samplers are Pauli-frame samplers, built the way Stim's are:

1. **One reference shot.** At compile time GraphSim runs the circuit once,
   without noise, taking every random measurement outcome as 0.
2. **Frames, not states.** Each shot is a Pauli frame: an X bit and a Z bit
   per qubit, saying how the shot differs from the reference. Gates update the
   bits (H swaps them, CZ copies each qubit's X bit into the other's Z bit,
   and so on), and a result is the reference result XOR whether the frame
   anticommutes with what was measured. No graph is touched.
3. **Random outcomes.** Frames start with a random Z on every qubit, and every
   measurement and reset adds its new stabilizer (Z after `M` or `R`, X after
   `MX`, the product after `MPP`) to a random half of the frames. Neither
   changes any shot's state, but measurements that should be random come out
   random, and correlated as they should be.
4. **Noise.** Pauli channels, measurement flips, `E` and
   `ELSE_CORRELATED_ERROR`, `HERALDED_PAULI_CHANNEL_1` and `HERALDED_ERASE`
   XOR random bits into the frames. The loss model (a $Z$ measurement, then a
   random Pauli) is the fully depolarizing channel, which in a frame is a
   uniformly random Pauli. Classical feedback XORs in where a result differs
   from the reference.
5. **Bit-packing.** 64 shots share each machine word, and a batch holds up
   to 1024 shots, so a gate updates many shots in a few word operations,
   which the compiler turns into SIMD instructions.

So the samplers give the same distribution as `simulate_shot`, at about the
speed of Stim's samplers, but not the same draws: `compile_sampler(seed=k)`
does not reproduce `simulate_shot(k)`. Use `simulate_shot` to look at a
shot's graph, frame and noise events, which the samplers don't keep.

Speed on 100,000 shots, with circuits from `stim.Circuit.generated` at noise
$10^{-3}$, in milliseconds (one x86-64 core with AVX-512, Stim 1.15):

| Circuit | Qubits | Measurements | GraphSim | Stim | Stim, `bit_packed=True` |
|---|---|---|---|---|---|
| Repetition code, d = 25, 25 rounds | 49 | 625 | 154 | 447 | 149 |
| Rotated surface code, d = 5, 5 rounds | 64 | 145 | 38 | 84 | 38 |
| Rotated surface code, d = 11, 11 rounds | 274 | 1441 | 395 | 1041 | 416 |
| Colour code, d = 7, 7 rounds | 55 | 163 | 42 | 108 | 50 |

GraphSim returns unpacked bools; Stim's unpacked output costs it more time
than the sampling. Compiling costs one GraphSim shot (10 ms for the d = 11
surface code), which Stim's tableau reference shot does faster.

### Seeds

Each block of 64 shots draws its random numbers from its own generator
(xoshiro256\*\*), seeded from the sampler's seed and the block's index, and
turns them into probabilities with exact IEEE arithmetic only. So a seed gives
the same samples on every machine and in WebAssembly, whatever the batch size
or SIMD width, and `sample(640)` gives the same rows as ten calls of
`sample(64)`. Each call to `sample` starts a new block, so calls of sizes that
are not multiples of 64 skip the rest of their last block. (Stim promises the
same samples only on the same machine, version and batch size.)

(photon-loss)=

## Photon loss

A lost photon is an erasure: its qubit is traced out. GraphSim writes this as
Stim's `HERALDED_ERASE(p)`, placed wherever the photon can be lost, and
carries it out in two steps when it fires:

1. Measure the qubit in $Z$ and discard the result. In a graph state, that
   cuts the vertex out of the graph, which is exactly the partial trace on its
   neighbours.
2. Apply a uniformly random Pauli, which leaves the qubit fully mixed.

Measuring and then depolarising is the same channel as depolarising alone,
$\rho \mapsto \tfrac{I}{2} \otimes \mathrm{Tr}_q\,\rho$, which is how Stim
treats `HERALDED_ERASE`. Every outcome distribution therefore matches Stim's,
and the shot's graph shows the lost vertex disconnected. Both random choices
come from the shot's seed, so shots stay reproducible.

```python
>>> line = graphsim.Circuit("H 0 1 2\nCZ 0 1 1 2\nHERALDED_ERASE(1) 1")
>>> line.simulate_shot(seed=0).register.adjacency_list()
[set(), set(), set()]
```

The lost qubit stays fully mixed through later gates. A single-qubit gate
leaves it unchanged, but a two-qubit gate reaches its partner: a `CZ` with a
lost qubit applies $Z$ to the partner with probability 1/2. The decoder never
sees that error.

### Unheralded loss

In dual rail, a lost photon shows up only when it fails to click at
measurement, with no record of when or where in the circuit it was lost. We
call this **unheralded loss**. GraphSim models it like this:

- Put `HERALDED_ERASE(p)` at each place the photon can be lost, with that
  place's loss probability. For a photon that only goes through linear optics
  between its source and its measurement, one `HERALDED_ERASE` just before the
  measurement is enough: where it is lost along that path makes no
  difference.
- Treat the herald bits in {py:obj}`measurements <graphsim.ShotResult.measurements>` as ground truth, and don't give them
  to the decoder.
- Give the decoder {py:obj}`erased <graphsim.ShotResult.erased>`. A measurement result is erased if any of its
  qubits was lost since that qubit was last reset (`R`, `MR` and their X and Y
  forms). Measuring doesn't clear it, because a lost photon stays lost until a
  new one is prepared, so both results of a fusion are erased if either
  photon was lost. `SWAP` moves the flag with the photon.

Set loss per photon by putting one `HERALDED_ERASE` on each photon's qubit.
The per-fusion loss rate $1 - (1-\ell_1)(1-\ell_2)$ then follows on its own.

## Example: a fusion with photonic noise

Fusing two graph states with a dual-rail type-II fusion measures $X_1 X_2$ and
$Z_1 Z_2$ on the two fused qubits. With the fusion biased so that a failure
still returns $Z_1 Z_2$:

- **Loss** of each photon is an erasure: `HERALDED_ERASE(p_loss)` on each
  fused qubit. The fusion's outcomes are erased if either photon is lost.
- **Fusion failure** loses the $X_1 X_2$ outcome but keeps $Z_1 Z_2$:
  `HERALDED_PAULI_CHANNEL_1(p_fail/2, 0, 0, p_fail/2)`. The herald fires with
  probability $p_\text{fail}$, and half the time it applies $Z$, which
  randomises $X_1 X_2$ and leaves $Z_1 Z_2$ alone.
- **Partial distinguishability** flips the $X_1 X_2$ outcome:
  `Z_ERROR(p_flip)`, with $p_\text{flip} \approx (1 - V)/2$ for Hong–Ou–Mandel
  visibility $V$.

```python
>>> fusion = graphsim.Circuit("""
...     # Two 2-qubit graph states: 0-1 and 2-3.
...     H 0 1 2 3
...     CZ 0 1 2 3
...     # Photonic noise on the fused qubit.
...     HERALDED_ERASE(0.05) 1 2
...     HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
...     Z_ERROR(0.02) 1
...     # The fusion, then read out the outer qubits.
...     MPP X1*X2 Z1*Z2
...     MX 0 3
...     # X0 X3 times Z1 Z2 is fixed by the fusion.
...     DETECTOR rec[-1] rec[-2] rec[-3]
... """)

>>> shot = fusion.simulate_shot(seed=5)
>>> lost1, lost2, failed, xx, zz, x0, x3 = shot.measurements   # lost1, lost2: ground truth
>>> shot.erased[3:5]  # what the decoder sees for XX, ZZ
array([ True,  True])
```

## Using it with Stim

The text format is shared, so a circuit moves between the two libraries as
text:

```python
>>> import stim

>>> s = stim.Circuit(str(fusion))          # GraphSim -> Stim
>>> g = graphsim.Circuit(str(s))           # Stim -> GraphSim (if every instruction is supported)
>>> # Stim's tools work on the same circuit. Heralded channels need
>>> # approximate_disjoint_errors: Stim then treats their effects as independent.
>>> s.detector_error_model(approximate_disjoint_errors=True)
stim.DetectorErrorModel('''
    error(0.04875) D0
''')
```

`stim.Circuit.generated(...)` circuits for surface and repetition codes use
only supported instructions, so they run in GraphSim as they are.

## JavaScript

The WebAssembly module has the same class. Optional arguments are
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
