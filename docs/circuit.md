# Circuits

`graphsim.Circuit` describes a stabilizer circuit, with noise, in a subset of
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
import graphsim

c = graphsim.Circuit("""
    H 0
    CX 0 1
    M 0 1
    DETECTOR rec[-1] rec[-2]
""")

shot = c.simulate_shot(seed=7)
shot.measurements                  # array([ True,  True]) or array([False, False])
shot.detectors                     # array([False]): the two outcomes always agree
shot.register.stabilizer_list()    # the state after the measurements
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
| Two-qubit gates | `CX CY CZ SWAP` | pairs of qubits |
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
- `HERALDED_ERASE(p)`: with probability $p$, apply a uniformly random Pauli
  ($I$, $X$, $Y$ or $Z$). Either way, record a herald bit saying whether it
  happened.
- `HERALDED_PAULI_CHANNEL_1(pi, px, py, pz)`: the herald fires with
  probability $p_i + p_x + p_y + p_z$, and then applies $I$, $X$, $Y$ or $Z$
  according to those probabilities. The herald bit is recorded.
- `DETECTOR(x, y, t)`, `QUBIT_COORDS(x, y)`, `SHIFT_COORDS(...)`: the
  coordinates are kept and printed. They don't affect the simulation.
- `OBSERVABLE_INCLUDE(k)`: add the targets' parity to logical observable $k$.

Every herald bit takes a place in the measurement record, so `rec[-k]` and
`num_measurements` count them, as in Stim.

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
c = graphsim.Circuit()
c.append("H", [0, 1])
c.append("DEPOLARIZE1", [0, 1], 0.01)
c.append("MPP", [graphsim.target_x(0), graphsim.target_combiner(), graphsim.target_x(1)])
c.append("MPP", "Z0*Z1")                         # the same, as text
c.append("M", [graphsim.target_inv(0), 1])       # M !0 1
c.append("DETECTOR", [graphsim.target_rec(-1), graphsim.target_rec(-3)], [0, 0])
print(c)
```

Consecutive instructions with the same name and arguments are merged, as Stim
does: `H 0` followed by `H 1` becomes `H 0 1`.

Circuits combine like Stim's:

```python
round_ = graphsim.Circuit("CX 0 1\nMR 1\nDETECTOR rec[-1]")
memory = graphsim.Circuit("R 0 1") + round_ * 5     # * makes a REPEAT block
memory += graphsim.Circuit("M 0")
len(memory), memory.num_measurements, memory.num_detectors   # (3, 6, 5)
```

Iterating over a circuit gives {class}`~graphsim.CircuitInstruction` and
{class}`~graphsim.CircuitRepeatBlock` objects, which can be appended to
another circuit:

```python
for item in memory:
    if isinstance(item, graphsim.CircuitRepeatBlock):
        print("REPEAT", item.repeat_count, "times:", item.body_copy())
    else:
        print(item.name, item.targets_copy(), item.gate_args_copy())
```

## Running a circuit

### One shot

{meth}`~graphsim.Circuit.simulate_shot` runs the circuit once on a fresh
register, with every qubit starting in $|0\rangle$. It returns a
{class}`~graphsim.ShotResult`:

| Attribute | Contents |
| --- | --- |
| `measurements` | bool array: the measurement record, herald bits included |
| `detectors` | bool array: one detection event per `DETECTOR` |
| `observables` | bool array: one flip per observable index |
| `register` | a copy of the {class}`~graphsim.GraphRegister` after the shot |

The seed decides everything random in the shot: noise, heralds and random
measurement outcomes. The same seed always gives the same shot, on every
platform. Leave it out for a random seed.

```python
shot = c.simulate_shot(seed=3)
shot.register.adjacency_list()   # the graph the shot ends in
shot.register.vop_list()         # its vertex operators
```

### Detectors and observables

A `DETECTOR` is a parity of measurement results that is always the same when
there is no noise. As in Stim, `detectors` and `observables` report
detection events: the parity in this shot XOR its value in a noiseless
reference shot. A `True` means noise flipped it.

GraphSim does not check that a detector really is deterministic. One that
isn't will fire at random even without noise.

### Many shots

The samplers return arrays shaped like Stim's:

```python
m = c.compile_sampler(seed=1).sample(1000)
m.shape                                   # (1000, c.num_measurements)

s = c.compile_detector_sampler(seed=1)
s.sample(1000)                            # (1000, num_detectors)
s.sample(1000, append_observables=True)   # detectors, then observables
det, obs = s.sample(1000, separate_observables=True)
```

Each sample is a full GraphSim shot, so sampling is exact but much slower than
Stim's Pauli-frame samplers. For large statistics, sample with Stim on
`stim.Circuit(str(c))`, and use GraphSim to look at individual shots.

## Example: a fusion with photonic noise

Fusing two graph states with a dual-rail type-II fusion measures $X_1 X_2$ and
$Z_1 Z_2$ on the two fused qubits. With the fusion biased so that a failure
still returns $Z_1 Z_2$:

- **Loss** of a photon is a heralded erasure: `HERALDED_ERASE(p_loss)`.
- **Fusion failure** loses the $X_1 X_2$ outcome but keeps $Z_1 Z_2$:
  `HERALDED_PAULI_CHANNEL_1(p_fail/2, 0, 0, p_fail/2)`. The herald fires with
  probability $p_\text{fail}$, and half the time it applies $Z$, which
  randomises $X_1 X_2$ and leaves $Z_1 Z_2$ alone.
- **Partial distinguishability** flips the $X_1 X_2$ outcome:
  `Z_ERROR(p_flip)`, with $p_\text{flip} \approx (1 - V)/2$ for Hong–Ou–Mandel
  visibility $V$.

```python
fusion = graphsim.Circuit("""
    # Two 2-qubit graph states: 0-1 and 2-3.
    H 0 1 2 3
    CZ 0 1 2 3
    # Photonic noise on the fused qubit.
    HERALDED_ERASE(0.05) 1
    HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
    Z_ERROR(0.02) 1
    # The fusion, then read out the outer qubits.
    MPP X1*X2 Z1*Z2
    MX 0 3
    # X0 X3 times Z1 Z2 is fixed by the fusion.
    DETECTOR rec[-1] rec[-2] rec[-3]
""")

shot = fusion.simulate_shot(seed=5)
erased, failed, xx, zz, x0, x3 = shot.measurements
```

## Using it with Stim

The text format is shared, so a circuit moves between the two libraries as
text:

```python
import stim

s = stim.Circuit(str(fusion))          # GraphSim -> Stim
g = graphsim.Circuit(str(s))           # Stim -> GraphSim (if every instruction is supported)
# Stim's tools work on the same circuit. Heralded channels need
# approximate_disjoint_errors: Stim then treats their effects as independent.
s.detector_error_model(approximate_disjoint_errors=True)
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
