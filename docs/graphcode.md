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

### Shortcuts: edges, circuits and graph libraries

Instead of building the register by hand, make the code from an edge list, a
{py:class}`graphsim.Circuit`, or a networkx or rustworkx graph. All three need
`input`, the progenitor qubit, and for now only one progenitor qubit is
supported, so the codes are $[[n, 1, d]]$ codes. (For $k > 1$ use
`GraphCode(register, inputs)` as above.)

```python
>>> edges = [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)]
>>> graphsim.GraphCode.from_edges(edges, input=5)
graphsim.GraphCode(n=5, k=1, inputs=[5])
```

`from_circuit` runs the circuit once without noise (noise channels and
`HERALDED_ERASE` are ignored) and takes the state it prepares from
$|0\rangle^{n+1}$. Any gate the simulator supports works, not only `H` and `CZ`:

```python
>>> circuit = graphsim.Circuit("""
... H 0 1 2 3 4 5
... CZ 0 1 1 2 2 3 3 4 4 0
... CZ 5 0 5 1 5 2 5 3 5 4
... """)
>>> graphsim.GraphCode.from_circuit(circuit, input=5)
graphsim.GraphCode(n=5, k=1, inputs=[5])
```

{py:func}`graphsim.graph_code_from_graph` takes a networkx or rustworkx graph
(neither is imported, so neither is required). Nodes become vertices in the
order the graph lists them, and it returns the code with the list of node
labels, so `labels[v]` is the node of vertex `v`. The input is given as a node:

```python
>>> import networkx as nx
>>> graph = nx.cycle_graph(["a", "b", "c", "d", "e"])
>>> graph.add_edges_from(("in", v) for v in "abcde")
>>> code, labels = graphsim.graph_code_from_graph(graph, input="in")
>>> [labels[v] for v in code.qubits]
['a', 'b', 'c', 'd', 'e']
```

In every case the input must be maximally entangled with the other qubits, or
`ValueError` says so, as above.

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
it. {py:class}`graphsim.LossDecoder` measures a logical qubit of a code with that
kind of loss, following Sec. II of {cite:t}`bell2023` (the reference
implementation is [LTdecode](https://github.com/tomjbell/LTdecode)). It is
written in C++. By default it enumerates every logical operator, which costs
time exponential in the number of code qubits (see the notes below): 7 code
qubits take milliseconds. `method="register"` decodes larger codes without
enumerating, and `method="optimal"` gives the best possible policy for small
ones (see {ref}`loss-methods`).

The decoder measures code qubits one at a time and chooses the next from which
earlier attempts succeeded. Its choices depend only on those outcomes, so the
decision tree can be walked exactly and the success probability is a polynomial
in the probability $\eta$ that a qubit is not lost. The `basis` says what is
measured:

| `basis` | Measures | Strategies |
| --- | --- | --- |
| `"X"`, `"Y"`, `"Z"` | a logical Pauli of logical qubit `logical` (Algorithm 1) | the logical operators, $\bar A$ times each stabilizer |
| `"arbitrary"` | the logical qubit in any basis, for $k = 1$ (Algorithm 2) | a target qubit and a Pauli pattern that teleports onto it |

For a Pauli, a logical operator is still possible while it is the identity on
every lost qubit and, on every measured qubit, the identity or the Pauli that
was measured. The measurement succeeds as soon as one lies entirely on measured
qubits (its eigenvalue is the product of the outcomes) and fails when none is
left. The next qubit to measure comes from the lightest operator that is left,
with ties going to the one with the fewest qubits still to measure.

For an arbitrary basis the logical qubit is teleported onto a target code qubit,
which is measured in that basis. A *strategy* is a pattern of Pauli measurements
on the other code qubits: the product of two stabilizers of the register (the
code with its input) that anticommute on the input and on the target and commute
everywhere else. The target is measured first; if it is lost, the decoder
switches target, and it switches strategy as other qubits are lost.

### The pentagon code

The pentagon code of Fig. 4 is the 5-cycle with one vertex as the input, a
$[[4, 1]]$ code. A Pauli is measured with probability
$\bar\eta = 2\eta^2 - \eta^4$ (the same for $X$, $Y$ and $Z$) and an arbitrary
basis with $\bar\eta = 4\eta^3 - 3\eta^4$:

```python
>>> reg = graphsim.GraphRegister(5)
>>> for v in range(5):
...     reg.H(v)
...
>>> for v in range(5):
...     reg.CZ(v, (v + 1) % 5)
...
>>> pentagon = graphsim.GraphCode(reg, inputs=[0])
>>> pauli = graphsim.LossDecoder(pentagon, "Z")
>>> pauli.outcome_counts()  # {(measurements, losses): leaves that succeed}
{(2, 0): 1, (2, 1): 1, (3, 1): 1}
>>> arbitrary = graphsim.LossDecoder(pentagon, "arbitrary")
>>> arbitrary.outcome_counts()
{(3, 0): 1, (3, 1): 3}
>>> eta = 0.8
>>> round(pauli.success_probability(eta), 6), round(2 * eta**2 - eta**4, 6)
(0.8704, 0.8704)
>>> round(arbitrary.success_probability(eta), 6), round(4 * eta**3 - 3 * eta**4, 6)
(0.8192, 0.8192)
```

The break-even loss is where the logical loss rate equals the physical one;
below it the code beats a bare qubit. The two decoders break even at different
losses, 38% for a Pauli and 23% for an arbitrary basis, as in the paper:

```python
>>> round(pauli.break_even_loss(), 4)  # (3 - sqrt(5)) / 2
0.382
>>> round(arbitrary.break_even_loss(), 4)
0.2324
```

### Decoding as qubits are measured

{py:obj}`decode(outcomes) <graphsim.LossDecoder.decode>` says what to measure
next, given whether each earlier measurement succeeded (`True`) or its qubit was
lost (`False`), in the order they were asked for. Call it again with one more
outcome after each attempt:

```python
>>> pauli.decode([]).next
Attempt(qubit=1, basis='Z')
>>> d = pauli.decode([False])  # qubit 1 was lost
>>> d.lost, d.next
([1], Attempt(qubit=2, basis='Y'))
>>> d = pauli.decode([False, True, True])
>>> d.finished, d.success, d.logical_operator
(True, True, '+IYYI')
>>> arbitrary.decode([]).next  # the target comes first
Attempt(qubit=4, basis='arbitrary')
>>> arbitrary.decode([True, True, True]).strategy
Strategy(target=4, pattern={1: 'Z', 3: 'Z'}, checks=('ZIII', 'ZIZI'))
```

For a Pauli, `logical_operator` is the operator that was read out and
{py:obj}`logical_outcome(results) <graphsim.LossDecoder.Decoding.logical_outcome>` turns the
outcome bits of the successful measurements into the value of the logical Pauli,
signs included. For an arbitrary basis, `strategy` is the completed strategy
(signs and Pauli corrections are not tracked: the decoder decides what to
measure, not what to apply afterwards). {py:obj}`sample(transmission, seed) <graphsim.LossDecoder.sample>`
runs a whole decoding in which each attempt succeeds with the given probability.

`d.next` is a {py:class}`LossDecoder.Attempt <graphsim.LossDecoder.Attempt>`;
{py:obj}`instruction() <graphsim.LossDecoder.Attempt.instruction>` gives it as a
circuit instruction (`MX`, `MY` or `M`), or `None` for an arbitrary-basis target.
The decoder's result types live under {py:class}`~graphsim.LossDecoder`:
`LossDecoder.Attempt`, `LossDecoder.Strategy`, `LossDecoder.Decoding` and
`LossDecoder.Run`.

### Per-qubit loss

Every attempt is on a different qubit, so each successful leaf of the decision
tree is a set of qubits that were there and a set that were lost, and the
probability of success is a multilinear polynomial in the transmissions
$\eta_v$ of the code qubits:
$P = \sum_\text{leaves} \prod_{v\,\text{there}} \eta_v \prod_{v\,\text{lost}} (1 - \eta_v)$.
{py:obj}`success_leaves() <graphsim.LossDecoder.success_leaves>` lists the
leaves, {py:obj}`success_polynomial() <graphsim.LossDecoder.success_polynomial>`
expands the sum into monomials, and `success_probability` takes one
transmission per code qubit as well as a single one. With every $\eta_v = \eta$
it is the polynomial above:

```python
>>> pauli.success_polynomial()  # 2 eta^2 - eta^4, qubit by qubit
{(1, 2, 3, 4): -1, (1, 4): 1, (2, 3): 1}
>>> round(pauli.success_probability([0.9, 0.5, 0.5, 0.9]), 6)  # qubits 1, 2, 3, 4
0.8575
```

Given a transmission, the decoder may also choose by it. Its rankings prefer
the operator (or strategy) whose remaining qubits are most likely all there,
and for a Pauli, optionally try the least reliable qubit first. They are greedy
and not always better than the paper's choices, so the decoder walks the tree of
each policy at that transmission and keeps the best, the paper's on a tie (as
for a uniform transmission). {py:obj}`policy <graphsim.LossDecoder.policy>` says
which it kept, and `success_probability()` with no argument evaluates it at its
own transmission:

```python
>>> five = graphsim.GraphRegister(6)  # the [[5, 1, 3]] code again
>>> for v in range(6):
...     five.H(v)
...
>>> for i in range(5):
...     five.CZ(i, (i + 1) % 5)
...     five.CZ(5, i)
...
>>> five = graphsim.GraphCode(five, inputs=[5])
>>> eta = [0.5, 0.95, 0.6, 0.95, 0.7]
>>> aware = graphsim.LossDecoder(five, "Z", transmission=eta)
>>> aware.policy
'ranked, least reliable first'
>>> round(graphsim.LossDecoder(five, "Z").success_probability(eta), 4), round(aware.success_probability(), 4)
(0.6812, 0.8688)
```

(loss-methods)=

### Enumerate, register or optimal

`method` chooses how the decoder decides what to measure:

| `method` | Decides by | Cost | Use it for |
| --- | --- | --- | --- |
| `"enumerate"` (default) | the paper's ranking of every logical operator or strategy | $2^n$ to build | reproducing the paper |
| `"register"` | linear algebra on the stabilizer generators, plus a heuristic search | polynomial per shot | codes too large to enumerate (up to 63 qubits) |
| `"optimal"` | dynamic programming over the measured and lost qubits | $5^n$ ($6^n$ arbitrary), at most 8 qubits | the best any adaptive policy can do |

The register method never lists the stabilizer group. Write $M$ for the qubits
measured so far, with their bases, and $L$ for those found lost. Whether some
logical operator lies on $M$ in the measured bases (success), and whether one
still avoids $L$ (still possible), are linear systems over GF(2) in the
generators, solved by elimination. In the arbitrary basis it looks for two
stabilizers of the register whose letters differ on the input and on the
target. Once their supports are measured, the input and the target are an
isolated Bell pair. Only the choice of the next operator is heuristic. The
elimination runs with the unmeasured qubits in a few seeded orders, which gives
operators whose unmeasured support cannot be shrunk. It keeps the one that the
fewest single losses would ruin, then the one with the fewest qubits left to
measure, and holds it until a loss hits it. The seeds come from $(M, L)$, so a
decoding is the same on every machine. In the arbitrary basis the search can
miss a strategy that exists, so it may give up early.

The optimal method uses the fact that the probability of success depends only
on $(M, L)$. It is the best over the next qubit $q$ and basis $b$ of

$$P(M, L) = \max_{q, b}\; \eta_q\, P(M + q{:}b,\ L) + (1 - \eta_q)\, P(M,\ L + q).$$

The policy depends on the transmission, so it needs one. Among equally good
choices it takes the one with the fewest expected attempts. Since it is optimal,
it is the yardstick for the other two. On a 5-qubit code the paper's ranking
falls well short of it, while the register heuristic reaches it:

```python
>>> reg = graphsim.GraphRegister(6)
>>> for v in range(6):
...     reg.H(v)
...
>>> for a, b in [(0, 3), (0, 4), (0, 5), (1, 4), (1, 5), (2, 3), (2, 5), (3, 4), (3, 5)]:
...     reg.CZ(a, b)
...
>>> code = graphsim.GraphCode(reg, inputs=[0])
>>> [round(graphsim.LossDecoder(code, "X", method=m).success_probability(0.8), 4) for m in ("enumerate", "register")]
[0.7168, 0.8192]
>>> round(graphsim.LossDecoder(code, "X", method="optimal", transmission=0.8).success_probability(), 4)
0.8192
```

On random codes of at most 7 qubits, both heuristics are usually optimal, and
the register one is as close as the paper's or closer. The optimal arbitrary-basis
tolerance does not change under local complementation (App. D of {cite:t}`bell2023`),
which the tests check. Neither heuristic is invariant, because their tie-breaks
are not.

(loss-distance)=

### Loss distance is not the code distance

Two numbers count how many qubits a code can lose, and they answer different
questions:

- The **code distance** $d$, from {py:obj}`GraphCode.distance() <graphsim.GraphCode.distance>`,
  is the least weight of a logical operator: the $d$ of $[[n, k, d]]$. Any
  $d - 1$ erasures can be corrected, with any recovery operation you like.
- The **loss distance**, from {py:obj}`LossDecoder.loss_distance() <graphsim.LossDecoder.loss_distance>`,
  is the fewest losses that can make one decoder fail. That decoder measures
  one logical (a Pauli, or the arbitrary basis) with single-qubit measurements,
  chosen adaptively. Any `loss_distance() - 1` losses are tolerated, whichever
  qubits they hit. It depends on the basis and on the decoder's policy, not only
  on the code.

Neither bounds the other. A star graph has code distance 1, yet its logical $X$
survives the loss of all but one qubit. The $[[5, 1, 3]]$ code has distance 3,
yet every one of its logical measurements can fail after two losses:

```python
>>> star = graphsim.GraphRegister(5)
>>> for v in range(5):
...     star.H(v)
...
>>> for v in range(1, 5):
...     star.CZ(0, v)
...
>>> star = graphsim.GraphCode(star, inputs=[0])
>>> star.distance(), [graphsim.LossDecoder(star, b).loss_distance() for b in "XYZ"]
(1, [4, 1, 1])
>>> five.distance(), [graphsim.LossDecoder(five, b).loss_distance() for b in ("X", "Y", "Z", "arbitrary")]
(3, [2, 2, 2, 2])
```

`loss_distance` follows the decision tree along every path with at most $t$
losses, for $t = 0, 1, \ldots$, so it costs about $n^t$ decodings. That is cheap
when the answer is small, even for a large code with `method="register"`.
`max_losses` stops the search early: the call returns `None` once it knows the
decoder survives every pattern of that many losses.

(loss-shots)=

### Decoding a lossy Circuit shot

Once the code is prepared, only measurements follow; the decoder decides
their bases and their order. So a shot is a circuit of the encoder and
`HERALDED_ERASE`s (see {ref}`photon-loss`), and
{py:obj}`run(register, lost) <graphsim.LossDecoder.run>` measures the shot's
register as the decoder asks, skipping the qubits the shot lost. It returns a
{py:class}`LossDecoder.Run <graphsim.LossDecoder.Run>` with the decoding, the
measurement results, the logical value and the measurements made, as a
{py:class}`~graphsim.Circuit`:

```python
>>> c = graphsim.Circuit()                            # logical |0> on input 0
>>> c += pentagon.encoder_circuit()
>>> c.append("HERALDED_ERASE", [1], 1.0)              # qubit 1 is lost
>>> eta = [c.transmission()[q] for q in pentagon.qubits]
>>> z = graphsim.LossDecoder(pentagon, "Z", transmission=eta)
>>> shot = c.simulate_shot(seed=0)
>>> r = z.run(shot.register, shot.lost)
>>> r.success, r.logical_outcome, r.decoding.lost
(True, 0, [1])
>>> print(r.circuit)
MY 2
MY 3
```

Qubit 1 was lost, so it was not measured, and the decoder read $\bar Z$
from $Y_2 Y_3$ instead. To go one
attempt at a time, call {py:obj}`step <graphsim.LossDecoder.step>` and pass the
last `Run` back as `resume`. An arbitrary-basis target is not measured: `run`
records it as there unless lost and leaves the measurement in the arbitrary
basis to you.

### Checking a Pauli decoder against the state

The tests also run the decoder against the state by hand. They
build the progenitor register, measure the qubits it asks for in the bases it
chooses (skipping the ones the channel loses), and compare. After a successful
decoding the input vertex is in an eigenstate of $Z$ for logical $X$, $X$ for
logical $Z$ and $Y$ for logical $Y$, with the eigenvalue that `logical_outcome`
read off the outcomes. This catches wrong operators and wrong signs, which the
success probability alone would not.

Notes:

- With `method="enumerate"` the arbitrary-basis decoder enumerates the $2^{n+1}$
  elements of the register's stabilizer group, and a Pauli decoder the
  $2^{n-k}$ logical operators, so each extra qubit at least doubles the time and
  memory. `method="register"` avoids this (see {ref}`loss-methods`). The only
  hard limit is 63 code qubits (qubit sets are 64-bit masks). The decision tree
  is walked once and cached, so `success_probability` is a polynomial
  evaluation. Walking it is exponential for every method, so for large codes
  estimate the success probability with `sample`.
- Strategies that factor into stabilizers on disjoint supports are skipped, as in
  LTdecode, and in the arbitrary basis ties between equally good strategies go to
  the last one in a fixed order. LTdecode's order depends on its dictionary
  insertion order, so on graphs with ties the success probability can differ
  slightly from LTdecode's.
- Only integer arithmetic is used for the tree and plain multiplication for the
  powers, and `sample` draws from a fixed generator, so results are the same on
  every machine.
