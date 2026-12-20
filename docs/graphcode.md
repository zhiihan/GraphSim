# Graph codes

{py:class}`graphsim.GraphCode` turns a register into a quantum error-correcting code.
Mark $k$ of its $n + k$ vertices as *inputs*, one per logical qubit; the other
$n$ are the *code qubits*. This is the construction of
{cite:t}`schlingemann2001`: a graph with
input vertices defines an $[[n, k, d]]$ code.

## Using GraphCode

### 1. Build a register and choose the inputs

Make the graph state as usual (`H` on every vertex for $|+\rangle$, then a
`CZ` per edge), then pass the input vertices. Here a 5-cycle with one input
joined to every vertex gives the $[[5, 1, 3]]$ code:

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(6)
>>> for v in range(6):
...     reg.H(v)  # |+>
...
>>> for i in range(5):
...     reg.CZ(i, (i + 1) % 5)  # the 5-cycle
...     reg.CZ(5, i)            # input 5, joined to every vertex
...

>>> code = graphsim.GraphCode(reg, inputs=[5])
```

{py:class}`GraphCode <graphsim.GraphCode>` copies the register, so changing `reg` afterwards doesn't change
the code (`code.register` returns a copy of the one it was made from).

The inputs must be maximally entangled with the code qubits; otherwise no code
exists and {py:class}`GraphCode <graphsim.GraphCode>` raises `ValueError`, naming a stabilizer that lives on
the inputs alone. Typical causes are an isolated input, or two inputs whose
only neighbor is the same vertex:

```python
>>> lonely = graphsim.GraphRegister(3)
>>> for v in range(3):
...     lonely.H(v)
...
>>> lonely.CZ(0, 1)
>>> graphsim.GraphCode(lonely, [2])
Traceback (most recent call last):
    ...
ValueError: The inputs 2 are not maximally entangled with the code qubits, ...
The state has the stabilizer +X on inputs 2 alone.
```

It also raises `ValueError` when there are no inputs, an input is repeated or
out of range, or every vertex is an input.

### 2. Read off the code

Pauli strings are over the code qubits, in the order of `code.qubits`, with a
sign, like {py:obj}`GraphRegister.stabilizer_list() <graphsim.GraphRegister.stabilizer_list>`.

```python
>>> code.n, code.k
(5, 1)
>>> code.inputs
[5]
>>> code.qubits
[0, 1, 2, 3, 4]
>>> code.stabilizers()
['+XIXZZ', '+ZIZYY', '+IXZZX', '+IZYYZ']
>>> code.logical_x()  # K_0 = X_0 Z_1 Z_4 Z_5 without the Z_5
['+XZIIZ']
>>> code.logical_z()  # Z on the neighbors of input 5
['+ZZZZZ']
```

- {py:obj}`stabilizers() <graphsim.GraphCode.stabilizers>` gives $n - k$ independent generators in canonical (reduced
  row echelon) form, so two registers that define the same code give the
  same list.
- {py:obj}`logical_x()[i] <graphsim.GraphCode.logical_x>` and {py:obj}`logical_z()[i] <graphsim.GraphCode.logical_z>` belong to logical qubit $i$, the one
  on `inputs[i]`. They anticommute with each other, commute with every
  other logical operator and every stabilizer, and carry their signs.
- The convention follows {cite:t}`hwang2016`, and the operators
  are read straight off the graph, as the encoder makes them. For a graph
  state, the logical $Z$ of an input is $Z$ on the input's neighbors (the code
  part of the input's generator $K_\text{in} = X_\text{in} Z_{N(\text{in})}$), and
  the logical $|0\rangle$ is the graph state on the code qubits projected onto
  $\bar Z = +1$. The logical $X$ is the code part of $K_b$ for a neighbor $b$
  of the input (the lightest one). These are the operators of
  {cite:t}`bell2023`, with $X$ and $Z$
  swapped: they call $Z_{N(\text{in})}$ the logical $X$ and $K_b$ the logical
  $Z$.
- These are not minimum-weight representatives in general. For the least
  weight of any logical operator, use {py:obj}`distance() <graphsim.GraphCode.distance>` and {py:obj}`min_weight_logical() <graphsim.GraphCode.min_weight_logical>`.
- {py:obj}`canonical_logicals() <graphsim.GraphCode.canonical_logicals>` returns the same logical operators in canonical
  form, as a pair `(logical_x, logical_z)`: each is reduced by the
  stabilizers (it has the identity on the stabilizers' pivot columns), so it
  depends only on the code, not on which graph represents it. Use it to
  compare codes or registers; two registers for the same code give the same
  strings.

  ```python
  >>> code.canonical_logicals()
  (['+IIZXZ'], ['-IIYZY'])
  ```

### 3. Distance

```python
>>> code.distance()
3
>>> code.min_weight_logical()  # a logical operator of weight 3
'+XIYYI'
>>> print(code.distance(max_weight=2))  # every logical operator is heavier
None
>>> print(code.min_weight_logical(max_weight=2))
None
```

The distance is exact (the Distance section below says how it is found).
It is fast for codes up to a few dozen qubits, and for larger codes when the
distance is small. On a large code, `max_weight` bounds the search: the call
returns `None` as soon as it knows the distance is larger.

### 4. Encode and simulate

{py:obj}`encoder_circuit() <graphsim.GraphCode.encoder_circuit>` returns a {py:class}`graphsim.Circuit`, which is also valid Stim.
Logical qubit $i$ starts on qubit `inputs[i]`. Prepare the state to encode
there, add the encoder, and carry on as with any circuit: add noise,
measurements, detectors, or hand it to Stim.

```python
>>> c = graphsim.Circuit("H 5")          # the logical |+> on input 5
>>> c += code.encoder_circuit()          # CZs, MX 5, then feedback such as CZ rec[-1] 2
>>> c.append("DEPOLARIZE1", code.qubits, 0.01)
>>> shot = c.simulate_shot(1)            # the encoded state is in shot.register

>>> import stim
>>> stim.Circuit(str(c))  # the same circuit in Stim
stim.Circuit('''
    H 5 5
    RX 0 1 2 3 4
    TICK
    CZ 0 1 0 4 0 5 1 2 1 5 2 3 2 5 3 4 3 5 4 5
    TICK
    MX 5
    CX rec[-1] 0
    CZ rec[-1] 1 rec[-1] 4
    DEPOLARIZE1(0.01) 0 1 2 3 4
''')
```

After the encoder, the inputs have been measured in $X$ and the code qubits
hold the encoded state: $X_i$ and $Z_i$ of the state you prepared have become
{py:obj}`logical_x()[i] <graphsim.GraphCode.logical_x>` and {py:obj}`logical_z()[i] <graphsim.GraphCode.logical_z>`. To measure a logical operator, use
`MPP` with it, e.g. `MPP Z2*X3*Z4` for `+IIZXZ`.

### 5. Load a code you already have

Any stabilizer state works as the register, VOPs included, so any stabilizer
code can be loaded: prepare the state in which each logical qubit is
Bell-paired with a reference qubit, with $H$ on the reference,
$(H \otimes E)|\Phi^+\rangle$, and mark the reference qubits as inputs. With Stim, that state comes straight from the
code's stabilizers and logical operators:

```python
>>> import stim

>>> def register_for_code(stabilizers, logical_x, logical_z):
...     """(H ⊗ E)|Φ+> for a code: code qubits 0..n-1, references n..n+k-1."""
...     n, k = len(stim.PauliString(stabilizers[0])), len(logical_x)
...     gens = [stim.PauliString(s) + stim.PauliString(k) for s in stabilizers]
...     for i in range(k):
...         # Z on the reference goes with the logical X, and X with the logical
...         # Z, as for an input in |+> joined to the code qubits by CZs.
...         for logical, letter in ((logical_x[i], "Z"), (logical_z[i], "X")):
...             g = stim.PauliString(logical) + stim.PauliString(k)
...             g[n + i] = letter
...             gens.append(g)
...     circuit = stim.Tableau.from_stabilizers(gens).to_circuit()
...     reg = graphsim.Circuit(str(circuit)).simulate_shot(0).register
...     return reg, list(range(n, n + k))
...

>>> steane = ["XIXIXIX", "IXXIIXX", "IIIXXXX", "ZIZIZIZ", "IZZIIZZ", "IIIZZZZ"]
>>> reg, inputs = register_for_code(steane, ["XXXXXXX"], ["ZZZZZZZ"])
>>> code = graphsim.GraphCode(reg, inputs)
>>> code.n, code.k, code.distance()
(7, 1, 3)
>>> reg.adjacency_list()  # the graph GraphSim found for it
[{1, 3, 6}, {0, 4, 5}, {3, 6, 7}, {0, 2, 5}, {1, 6, 7}, {1, 3, 7}, {0, 2, 4}, {2, 4, 5}]
>>> reg.vop_list()  # and its VOPs
['IA', 'YC', 'IA', 'YC', 'IA', 'IA', 'YC', 'IA']
```

The register's graph and VOPs are then a graph-state form of the code, which
you can look at, simplify with local complementations, or put in canonical
form ({py:obj}`reg.canonical_form() <graphsim.GraphRegister.canonical_form>`) without changing the code.

### From JavaScript

The WebAssembly module has the same class. `n()`, `k()`, `inputs()`,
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

## How the code is read off the register

The register holds a stabilizer state on $n + k$ qubits. When the inputs are
maximally entangled with the code qubits, the state is

$$
|\psi\rangle = (H^{\otimes k}_\text{in} \otimes E)\,|\Phi^+\rangle^{\otimes k},
$$

where $|\Phi^+\rangle = (|00\rangle + |11\rangle)/\sqrt 2$ and $E$ is an
isometry that encodes $k$ qubits into the $n$ code qubits. The $H$ makes each
input look like a $|+\rangle$ joined to the code qubits by CZs: for a graph
state, $|\psi\rangle = (|{+}\rangle_\text{in}|0_L\rangle + |{-}\rangle_\text{in}|1_L\rangle)/\sqrt 2$
with $|0_L\rangle \propto (1 + Z_{N(\text{in})})|G\rangle$, as in Hwang and Heo.
Since $(P \otimes I)|\Phi^+\rangle = (I \otimes P^T)|\Phi^+\rangle$ and
$H X H = Z$, the stabilizer of $|\psi\rangle$ contains

- $I_\text{in} \otimes S$ for every stabilizer $S$ of the code, and
- $Z_i \otimes \bar X_i$ and $X_i \otimes \bar Z_i$, where
  $\bar X_i = E X_i E^\dagger$ and $\bar Z_i = E Z_i E^\dagger$ are the logical
  operators of logical qubit $i$.

{py:class}`GraphCode <graphsim.GraphCode>` row-reduces the stabilizer generators on the input columns (input
by input, $X$ before $Z$). The rows that are the identity on the inputs give
the $n - k$ stabilizers, which are then put in canonical (reduced row echelon)
form, qubit by qubit, $X$ before $Z$. Any element that is $Z_i$ (or $X_i$) on
input $i$ and the identity on the other inputs gives $\bar X_i$ (or
$\bar Z_i$) on the code qubits; they differ only by stabilizers. {py:class}`GraphCode <graphsim.GraphCode>`
picks the ones the graph gives: the register's generator for input $i$,
$U K_i U^\dagger$ ($U$ the VOPs), for $\bar Z_i$, and the lightest generator of
a code-qubit neighbor of input $i$ for $\bar X_i$. When a generator also acts
on other inputs (an edge between inputs) or acts on input $i$ with the wrong
Pauli (a VOP on the input), it is multiplied by the reduced rows to fix its
part on the inputs. With no VOPs and no edges between inputs, nothing needs
fixing, and $\bar Z_i = Z_{N(i)}$ exactly. Signs are kept throughout.

The inputs are maximally entangled with the code qubits exactly when the
input columns have full rank $2k$. Otherwise there is a stabilizer element on
the inputs alone, no isometry $E$ exists, and {py:class}`GraphCode <graphsim.GraphCode>` raises `ValueError`
naming that element.

Any stabilizer state can be loaded this way, VOPs included, so every
stabilizer code is a {py:class}`GraphCode <graphsim.GraphCode>` for some register: prepare
$(H \otimes E)|\Phi^+\rangle$ with a circuit and mark the reference qubits as
inputs. On a plain graph state (no VOPs) this is exactly Schlingemann and
Werner's graph code.

## Distance

{py:obj}`code.distance() <graphsim.GraphCode.distance>` is the least weight of a logical operator that is not a
stabilizer: a Pauli on the code qubits that commutes with every stabilizer but
not with every logical operator. The search is exact. It uses whichever of two
methods is cheaper:

- by weight: try every Pauli of weight $1, 2, \dots$, which costs
  $\binom{n}{w} 3^w$ for weight $w$ and is fast when the distance is small, even
  for large $n$;
- by walking the group: step through all $2^{n+k}$ products of the
  stabilizers and logical operators in Gray-code order, which suits small
  codes of larger distance.

{py:obj}`distance(max_weight=w) <graphsim.GraphCode.distance>` stops after weight $w$ and returns `None` if every
logical operator is heavier. {py:obj}`min_weight_logical() <graphsim.GraphCode.min_weight_logical>` returns one logical
operator of least weight (with sign +).

## Encoder circuit

{py:obj}`code.encoder_circuit() <graphsim.GraphCode.encoder_circuit>` returns a {py:class}`graphsim.Circuit` (valid Stim) that
encodes $k$ qubits with the graph, as in measurement-based quantum computing:

1. Logical qubit $i$ starts on qubit `inputs[i]`. Apply $H$ to it, then, if
   that vertex has a VOP $U$, $U^T$. (With no VOP, $H$, CZ and an $X$
   measurement is Hwang and Heo's encoder: $H$, CZ, $H$, $Z$ measurement.)
2. Reset the code qubits to $|+\rangle$ (`RX`).
3. Apply `CZ` along every edge of the graph.
4. Measure the inputs in $X$ (`MX`).
5. Outcome 1 on input $i$ applied $Z_i$ to the data just before the CZs,
   which afterwards is the logical $X$ of the bare graph's code. Undo it
   with classical feedback (`CZ rec[-k] q`, `CX rec[-k] q`, `CY rec[-k] q`).
6. Apply the code qubits' VOPs.

Afterwards the code qubits hold $E|\phi\rangle$: $X_i$ and $Z_i$ of the input
state have become {py:obj}`logical_x()[i] <graphsim.GraphCode.logical_x>` and {py:obj}`logical_z()[i] <graphsim.GraphCode.logical_z>`, signs included. The
tests check this in both Stim and GraphSim by encoding halves of Bell pairs.

## Loss-tolerant logical measurements

Photon loss erases a qubit and says which one, but only when you try to measure
it. {py:class}`graphsim.PauliDecoder` measures logical $X$, $Y$ or $Z$ of one
logical qubit with that kind of loss, following Sec. II A and Algorithm 1 of
{cite:t}`bell2023`. It is written in C++ and limited to 7 code qubits.

The decoder measures code qubits one at a time in Pauli bases. Of the logical
operators that measure the Pauli ($\bar A$ times each of the $2^{n-k}$
stabilizers), those that are still possible are the identity on every lost qubit
and, on every measured qubit, the identity or the Pauli that was measured. The
logical Pauli is measured as soon as one of them lies entirely on measured qubits
(its eigenvalue is the product of the outcomes); it fails when none is left.
Until then the next qubit to measure comes from the lightest operator that is
left, in the basis that operator has there. This is the paper's rule, with ties
going to the operator with the fewest qubits still to measure.

The pentagon code of Fig. 4 is the 5-cycle with one vertex as the input. Each of
$\bar X$, $\bar Y$ and $\bar Z$ is measured with probability
$\bar\eta = 2\eta^2 - \eta^4$, where $\eta$ is the probability that a qubit is
not lost:

```python
>>> reg = graphsim.GraphRegister(5)
>>> for v in range(5):
...     reg.H(v)
...
>>> for v in range(5):
...     reg.CZ(v, (v + 1) % 5)
...
>>> pentagon = graphsim.GraphCode(reg, inputs=[0])
>>> decoder = graphsim.PauliDecoder(pentagon, "Z")
>>> decoder.outcome_counts()  # {(measurements, losses): leaves that succeed}
{(2, 0): 1, (2, 1): 1, (3, 1): 1}
>>> eta = 0.8
>>> round(decoder.success_probability(eta), 6), round(2 * eta**2 - eta**4, 6)
(0.8704, 0.8704)
>>> round(decoder.break_even_loss(), 4)  # the 38% of the paper
0.382
```

The break-even loss is where the logical loss rate equals the physical one,
$\ell = (3 - \sqrt 5) / 2$ here. Below it the code does better than a bare qubit,
and the logical loss goes as $4\ell^2$.

{py:obj}`decode(outcomes) <graphsim.PauliDecoder.decode>` says what to measure
next, given whether each earlier measurement succeeded (`True`) or its qubit was
lost (`False`):

```python
>>> decoder.decode([]).next
PauliMeasurement(qubit=1, basis='Z')
>>> d = decoder.decode([False])  # qubit 1 was lost
>>> d.lost, d.next
([1], PauliMeasurement(qubit=2, basis='Y'))
>>> d = decoder.decode([False, True, True])
>>> d.finished, d.success, d.logical_operator
(True, True, '+IYYI')
```

On success, `logical_operator` is the operator that was read out and
{py:obj}`logical_outcome(results) <graphsim.PauliDecoding.logical_outcome>` turns
the outcome bits of the successful measurements into the value of the logical
Pauli, signs included. {py:obj}`sample(transmission, seed) <graphsim.PauliDecoder.sample>`
runs a whole decoding in which each attempt succeeds with the given probability.

### Checking it against the state

The decoder never looks at the state, so the tests run it against one. They
build the progenitor register, measure the qubits it asks for in the bases it
chooses (skipping the ones the channel loses), and compare. After a successful
decoding the input vertex is in an eigenstate of $Z$ for logical $X$, $X$ for
logical $Z$ and $Y$ for logical $Y$, with the eigenvalue that `logical_outcome`
read off the outcomes. This catches wrong operators and wrong signs, which the
success probability alone would not.

Notes:

- Enumerating the logical operators is the cheap part for these sizes (64 for
  7 code qubits). It is the only part that grows exponentially, and the
  decision tree is walked once and cached, so `success_probability` is a
  polynomial evaluation. For larger codes the register can answer the same
  question without enumerating anything, as the success test "the input is in an
  eigenstate of the Pauli after measuring the measured qubits" (the C++
  `GraphRegister::measure` reports whether an outcome was determined).
- It uses only integer arithmetic for the tree and plain multiplication for the
  powers, and `sample` draws from a fixed generator, so results are the same on
  every machine.

## Loss-tolerant teleportation

Photon loss erases a qubit and says which one. A code can still do a logical
operation after losses if it has another measurement pattern that avoids the
lost qubits. {py:class}`graphsim.LossDecoder` finds those patterns for a code
with one logical qubit ($k = 1$) and chooses, measurement by measurement, which
qubit to try next. It follows {cite:t}`bell2023`; the reference implementation
is [LTdecode](https://github.com/tomjbell/LTdecode).

The logical qubit is teleported onto a code qubit $t$, which is then measured
in an arbitrary basis, so the result is an effective logical measurement. A
*strategy* is a Pauli pattern on the other code qubits that does this: the
product of two stabilizers of the register (the code with its input) that
anticommute on the input and on $t$ and commute everywhere else.

```python
>>> reg = graphsim.GraphRegister(6)
>>> for v in range(6):
...     reg.H(v)
...
>>> for i in range(5):
...     reg.CZ(i, (i + 1) % 5)
...     reg.CZ(5, i)
...
>>> decoder = graphsim.LossDecoder(graphsim.GraphCode(reg, inputs=[5]))
>>> len(decoder.strategies())
150
>>> decoder.strategies()[0]
Strategy(target=0, pattern={1: 'X', 2: 'Z', 3: 'Z'}, checks=('IXIZI', 'IIZZI'))
```

Qubits are labelled as in the register. {py:obj}`decode(outcomes) <graphsim.LossDecoder.decode>`
says what to measure next, given whether each earlier measurement succeeded
(`True`) or its qubit was lost (`False`), in the order they were asked for:

```python
>>> decoder.decode([]).next
Measurement(qubit=4, basis='arbitrary')
>>> d = decoder.decode([True, True, True])
>>> d.next
Measurement(qubit=3, basis='X')
>>> d = decoder.decode([False])  # qubit 4 was lost: switch target
>>> d.lost, d.next
((4,), Measurement(qubit=0, basis='arbitrary'))
>>> d = decoder.decode([True, True, True, True])
>>> d.finished, d.success
(True, True)
```

For a run on hardware, call it again with one more outcome after each attempt.
{py:obj}`sample(transmission, rng) <graphsim.LossDecoder.sample>` simulates a whole run in which every
measurement succeeds with probability `transmission`.

The decoder is deterministic, so its decision tree can be walked exactly.
{py:obj}`success_probability(eta) <graphsim.LossDecoder.success_probability>` is the probability that the logical measurement
succeeds when each qubit survives with probability $\eta$, and
{py:obj}`outcome_counts() <graphsim.LossDecoder.outcome_counts>` gives the successful leaves of the tree as
`{(successes, losses): leaves}`. For the $[[5, 1, 3]]$ code, four measurements
suffice and one loss is tolerated:

```python
>>> decoder.outcome_counts()
{(4, 0): 1, (4, 1): 4}
>>> round(decoder.success_probability(0.9), 4)
0.9185
```

Notes:

- It works on the stabilizer group of the register, whose $2^{n+1}$ elements it
  enumerates, so it suits codes up to about a dozen qubits.
- Signs and Pauli corrections are not tracked: the decoder decides what to
  measure, not what to apply afterwards.
- Strategies that factor into stabilizers on disjoint supports are skipped, as
  in LTdecode, and ties between equally good strategies go to the last one in
  a fixed order. LTdecode's order depends on its dictionary insertion order, so
  on graphs with ties the success probability can differ slightly from
  LTdecode's.
