# Graph codes

{py:class}`graphsim.GraphCode` turns a register into a quantum error-correcting code.
Mark $k$ of its $n + k$ vertices as *inputs*, one per logical qubit; the other
$n$ are the *code qubits*. This is the construction of
{cite:t}`schlingemann2001`: a graph with
input vertices defines an $[[n, k, d]]$ code.

To measure a logical qubit when photons can be lost, continue with
[Loss-tolerant decoding](/loss-decoding/idea.md). How the code is read off the register,
how the distance is found and how the encoder is built are explained at the end.

## Build a register and choose the inputs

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

![The [[5, 1, 3]] code's graph, with the input in orange, next to the pentagon code's](/images/graphcode/codes.png)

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

## Read off the code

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

## Distance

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

This is the *code* distance, the same for every logical operator. How many lost qubits a
*measurement* of one logical qubit tolerates is a different number, the loss distance:
see [Code distance and loss distance](/loss-decoding/step-by-step.md#code-distance-and-loss-distance).

The distance is exact ([How the distance is found](/reference/code-internals.md#how-the-distance-is-found) says how).
It is fast for codes up to a few dozen qubits, and for larger codes when the
distance is small. On a large code, `max_weight` bounds the search: the call
returns `None` as soon as it knows the distance is larger.

## Encode and simulate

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

## The encoder circuit

{py:obj}`code.encoder_circuit() <graphsim.GraphCode.encoder_circuit>` returns a
{py:class}`graphsim.Circuit` (valid Stim) that encodes $k$ qubits with the
graph, as in measurement-based quantum computing. Take the pentagon code
$[[4, 1, 2]]$: the 5-cycle with vertex 0 as the input. Here is the code, drawn
with {py:func}`graphsim.draw`, and its encoder:

```python
>>> reg = graphsim.GraphRegister(5)
>>> for v in range(5):
...     reg.H(v)
...
>>> for v in range(5):
...     reg.CZ(v, (v + 1) % 5)
...
>>> pentagon = graphsim.GraphCode(reg, inputs=[0])
>>> pentagon.n, pentagon.k, pentagon.distance()
(4, 1, 2)
>>> ax = graphsim.draw(pentagon)  # the input, vertex 0, has the red ring
>>> print(pentagon.encoder_circuit())
H 0
RX 1 2 3 4
TICK
CZ 0 1 0 4 1 2 2 3 3 4
TICK
MX 0
CX rec[-1] 1
CZ rec[-1] 2
```

![The pentagon code drawn by graphsim.draw: a 5-cycle with vertex 0, the input, ringed](/images/graphcode/pentagon-draw.png)

![The encoder circuit of the pentagon code: H on the input, CZ along the five edges, an X measurement of the input, and the corrections X^m on qubit 1 and Z^m on qubit 2](/images/graphcode/encoder-circuit.png)

The input starts in the state to encode, $|\phi\rangle$, and gets an $H$ (a vertex
with a VOP $U$ would also get $U^T$, and each code qubit its $U$ at the end).
The code qubits start in $|+\rangle$. A CZ acts on every edge of the graph, and
then the input is measured in $X$ with outcome $m$. The outcome applied a $Z$
to the data before the CZs, so classical feedback corrects the code qubits
with a Pauli $P^m$: here $X^m$ on qubit 1 and $Z^m$ on qubit 2. The LaTeX of the picture, with
the quantikz package, is:

```latex
\begin{quantikz}
\lstick{|\phi\rangle} & \gate{H} & \ctrl{1} & \ctrl{4} & \qw & \qw & \qw & \meter{X} & \cw \\
\lstick{|+\rangle} & \qw & \control{} & \qw & \ctrl{1} & \qw & \qw & \qw & \gate{X^m} \\
\lstick{|+\rangle} & \qw & \qw & \qw & \control{} & \ctrl{1} & \qw & \qw & \gate{Z^m} \\
\lstick{|+\rangle} & \qw & \qw & \qw & \qw & \control{} & \ctrl{1} & \qw & \qw \\
\lstick{|+\rangle} & \qw & \qw & \control{} & \qw & \qw & \control{} & \qw & \qw
\end{quantikz}
```

Afterwards the code qubits hold $E|\phi\rangle$: $X_i$ and $Z_i$ of the input
state have become {py:obj}`logical_x()[i] <graphsim.GraphCode.logical_x>` and {py:obj}`logical_z()[i] <graphsim.GraphCode.logical_z>`, signs included. The
tests check this in both Stim and GraphSim by encoding halves of Bell pairs.

## Where next

- [Loading a code you already have](/codes/loading-codes.md), such as the Steane code.
- [Loss-tolerant decoding](/loss-decoding/idea.md) measures a logical qubit when photons can be lost.
- [Graph code internals](/reference/code-internals.md) says how the code is read off and how the distance is found.
