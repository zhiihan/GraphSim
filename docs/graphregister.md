# The GraphRegister

{class}`graphsim.GraphRegister` is GraphSim's simulator: a register of qubits
in a stabilizer state, changed one gate or measurement at a time. Use it when
you want to work with the graph directly. To describe a whole circuit, with
noise, use [Circuits](circuit.md), which runs on a {py:class}`GraphRegister <graphsim.GraphRegister>`
underneath.

The examples need only `import graphsim`. A [table of the 24 local Cliffords](#local-clifford-operators)
and the [JavaScript differences](#javascript) are at the end.

## Look at a register

A register stores its state as a graph plus one local Clifford operator per
qubit, the vertex operator (VOP):

$$
|\psi\rangle = (\mathrm{VOP}_0 \otimes \mathrm{VOP}_1 \otimes \dots \otimes \mathrm{VOP}_{n-1}) |G\rangle
$$

where $|G\rangle$ is the graph state of the graph $G$: $|+\rangle$ on every
vertex and a CZ on every edge. Every stabilizer state can be written this way. The three ways to
look at it are:

```python
>>> import graphsim

>>> gr = graphsim.GraphRegister(3)
>>> gr.adjacency_list()  # no edges
[set(), set(), set()]
>>> gr.vop_list()  # YC is the Hadamard
['YC', 'YC', 'YC']
>>> gr.stabilizer_list()  # the state |000>
['+ZII', '+IZI', '+IIZ']
```

A new register starts in $|0 \dots 0\rangle$: no edges, and a Hadamard as
every vertex operator, since $H|+\rangle = |0\rangle$.

## Apply gates

```python
>>> gr = graphsim.GraphRegister(3)
>>> for q in range(3):
...     gr.H(q)
...
>>> gr.CZ(0, 1)
>>> gr.CZ(1, 2)

>>> gr.adjacency_list()  # a linear cluster state
[{1}, {0, 2}, {1}]
>>> gr.vop_list()  # identity VOPs
['IA', 'IA', 'IA']
>>> gr.stabilizer_list()
['+XZI', '+ZXZ', '+IZX']
```

| Method | Gate |
| --- | --- |
| {py:obj}`H(v) <graphsim.GraphRegister.H>`, {py:obj}`S(v) <graphsim.GraphRegister.S>`, {py:obj}`X(v) <graphsim.GraphRegister.X>`, {py:obj}`Z(v) <graphsim.GraphRegister.Z>` | Hadamard $H$, $S = \mathrm{diag}(1, i)$, Pauli $X$, Pauli $Z$ |
| {py:obj}`I(v) <graphsim.GraphRegister.I>` (also {py:obj}`Id <graphsim.GraphRegister.Id>`, {py:obj}`identity <graphsim.GraphRegister.identity>`) | nothing, but grows the register to include `v` |
| {py:obj}`VOP(v, op) <graphsim.GraphRegister.VOP>` | any of the 24 local Cliffords, as a {class}`~graphsim.LocCliffOp` (below) |
| {py:obj}`CZ(a, b) <graphsim.GraphRegister.CZ>` | controlled-Z |
| {py:obj}`CX(c, t) <graphsim.GraphRegister.CX>` | controlled-X, control `c`, target `t` |

Single-qubit gates only change the qubit's VOP, so they are cheap. {py:obj}`CZ <graphsim.GraphRegister.CZ>` and
{py:obj}`CX <graphsim.GraphRegister.CX>` rewrite the graph near the two qubits. Two-qubit gates need two different
qubits, and raise `ValueError` otherwise, as Stim does.

### Faster CZ (optional)

{py:obj}`CZ <graphsim.GraphRegister.CZ>` and {py:obj}`CX <graphsim.GraphRegister.CX>` can use the $O(d)$ update rules of Hu and Khesin instead. Turn them
on for one register with `gr.fast_cphase = True`, or for the whole library
with {py:func}`graphsim.set_default_fast_cphase(True) <graphsim.set_default_fast_cphase>`. See [Settings](settings.md).

Gates on a qubit past the end of the register add qubits, in $|0\rangle$, up to
that index:

```python
>>> gr = graphsim.GraphRegister(1)
>>> gr.H(3)
>>> len(gr)
4
```

There is no `Y` or `S_DAG` method. Apply them with {py:obj}`VOP <graphsim.GraphRegister.VOP>`, or use a
{class}`~graphsim.Circuit`, which supports all of Stim's single-qubit gates.

## Measure qubits

{py:obj}`measure(vertex, force=-1, basis="Z") <graphsim.GraphRegister.measure>` measures one qubit in the $X$, $Y$ or $Z$
basis and returns 0 for the $+1$ eigenvalue and 1 for $-1$. The qubit is left in
the eigenstate it was found in, with no edges.

```python
>>> ghz = graphsim.GraphRegister(3)
>>> ghz.H(0)
>>> ghz.CX(0, 1)
>>> ghz.CX(0, 2)
>>> ghz.stabilizer_list()
['+XXX', '+ZZI', '+ZIZ']

>>> m = ghz.measure(0)  # 0 or 1, at random
>>> sign = "+-"[m]                 # + when m is 0, - when m is 1
>>> ghz.stabilizer_list() == [sign + "ZII", sign + "IZI", sign + "IIZ"]
True
```

When the outcome is random, `force=0` or `force=1` picks it. When the state
determines the outcome, `force` is ignored and the determined outcome is
returned.

Random outcomes come from a generator that belongs to the register. Give a
seed to make them reproducible: the same seed and the same operations give the
same outcomes on every run and platform. Copies and merges carry on from the
original register's generator state.

```python
>>> def run(seed):
...     gr = graphsim.GraphRegister(3, seed=seed)
...     gr.H(0)
...     gr.CX(0, 1)
...     gr.CX(0, 2)
...     return [gr.measure(q, basis="X") for q in range(3)]
...

>>> run(seed=42) == run(seed=42)
True
```

Without a seed, the generator is seeded from the operating system. (The
`randomize` argument is from the original release: given a value of 0 or
more, and no seed, it seeds with the current time plus that value.)

```python
>>> ghz = graphsim.GraphRegister(3)
>>> ghz.H(0)
>>> ghz.CX(0, 1)
>>> ghz.CX(0, 2)
>>> ghz.measure(1, force=1, basis="X")
1
>>> ghz.stabilizer_list()
['-XIX', '-IXI', '+ZIZ']
```

Measuring a qubit cuts it out of the graph, and the graph around it is
rewired so that the other qubits keep the state they should have. Here is a
five-qubit cluster state, and what measuring its middle qubit in each basis
does to it. The vertex operator of every qubit is written under its node.

![A five-qubit cluster state and the graph after measuring the middle qubit in Z, Y and X](images/graphregister/measurement.png)

A $Z$ measurement removes the qubit's edges. A $Y$ or $X$ measurement joins its
former neighbors to each other first (that is a local complementation, see
[editing the graph](#edit-the-graph)), so the state of the others is not lost.

## Read the state

| Method | Returns |
| --- | --- |
| {py:obj}`stabilizer_list() <graphsim.GraphRegister.stabilizer_list>` | $n$ stabilizer generators as strings, sign first, e.g. `'+XZI'` |
| {py:obj}`adjacency_list() <graphsim.GraphRegister.adjacency_list>` | a list of neighbor sets, one per qubit |
| {py:obj}`adjacency_matrix() <graphsim.GraphRegister.adjacency_matrix>` | an $n \times n$ NumPy `uint8` array |
| {py:obj}`vop_list() <graphsim.GraphRegister.vop_list>` | the VOP names, e.g. `['IA', 'YC']` |
| {py:obj}`print_adjacency_list() <graphsim.GraphRegister.print_adjacency_list>` | each vertex's VOP and neighbors, as text |
| {py:obj}`num_qubits() <graphsim.GraphRegister.num_qubits>`, `len(gr)` | the number of qubits |

{py:obj}`stabilizer_list() <graphsim.GraphRegister.stabilizer_list>` gives one generator per qubit: $X$ on that qubit and $Z$
on its neighbors, conjugated by the VOPs. Generators are not unique, so two registers
in the same state can list different generators. To compare states, use
{py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` or {py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>`, from
[Canonical forms](canonical.md).

The stored graph is the same on every platform for the same operations. When
GraphSim has to pick a neighbor (in $X$ measurements and CZ gates), it picks the
lowest-numbered one.

## Draw the graph

{py:func}`graphsim.draw` draws a register (or a [graph code](graphcode.md), with
its inputs ringed) with matplotlib, in the colors and layouts of the
[graphsim-wasm app](https://github.com/zhiihan/graphsim-wasm). It needs
`pip install "graphstatesim[extra]"`.

```python
>>> ax = graphsim.draw(gr)  # a matplotlib Axes; draw on your own with ax=...
>>> ax = graphsim.draw(gr, mode="zx", layout="circle")
```

There are three modes. `"vop"` (the default) fills each node with the color of
its vertex operator and writes its index and the operator's name (`labels="vop"`, `"index"` or `"none"` change that). `"stabilizer"` draws the stabilizer
graph of Elliott, Eastin and Caves: a solid or hollow node, a loop for $S$ and a
minus sign for $Z$. `"zx"` reads that graph as a ZX diagram, with green $Z$
spiders, red $X$ spiders, blue Hadamard edges and the phases written out. One
state in each:

![The same six-qubit state drawn with mode vop, stabilizer and zx](images/graphregister/draw-modes.png)

The stabilizer and ZX drawings of a state whose vertex operators cannot be
drawn directly use another graph for the same state (found by local
complementations), so their edges can differ from the stored graph's. `layout`
is `"force"` (the default), `"circle"`, `"grid"`, `"tree"` or `"rings"`, or give
`positions`.

## Edit the graph

These methods work on the stored representation rather than applying a gate:

| Method | Effect | State |
| --- | --- | --- |
| {py:obj}`invert_neighborhood(v) <graphsim.GraphRegister.invert_neighborhood>` | local complementation on `v`, with VOPs adjusted to compensate | unchanged |
| {py:obj}`local_complementation(v) <graphsim.GraphRegister.local_complementation>` | toggle every edge between neighbors of `v`; VOPs unchanged | changed |
| {py:obj}`add_edge(a, b) <graphsim.GraphRegister.add_edge>`, {py:obj}`del_edge(a, b) <graphsim.GraphRegister.del_edge>`, {py:obj}`toggle_edge(a, b) <graphsim.GraphRegister.toggle_edge>` | edit one edge; VOPs unchanged (self-loops raise `ValueError`) | changed |

{py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>` gives another way to write the same state, which is how
GraphSim simplifies VOPs before a CZ. The others are for building states from
a graph you already have.

![A star graph and the same state after invert_neighborhood(0), drawn with its vertex operators](images/graphregister/local-complementation.png)

The picture shows one state drawn as two graphs: the edges between the center's
neighbors flip, and the neighbors' vertex operators compensate. With identity
VOPs, adding an edge is the same as a CZ, so a graph state can be written down
directly:

```python
>>> star = graphsim.GraphRegister(4)
>>> for q in range(4):
...     star.H(q)                  # identity VOPs
...
>>> for leaf in (1, 2, 3):
...     star.add_edge(0, leaf)     # the same as CZ(0, leaf) here
...
>>> star.stabilizer_list()
['+XZZZ', '+ZXII', '+ZIXI', '+ZIIX']

>>> star.local_complementation(0)
>>> star.adjacency_list()
[{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}]
```

### Reduced and canonical forms

Many graphs and VOPs describe the same state. {py:obj}`canonical_form() <graphsim.GraphRegister.canonical_form>` rewrites a
register into the one standard form of its state, so two registers hold the
same state exactly when their canonical forms are equal, and
{py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` gives a hashable key for counting states:

```python
>>> from collections import Counter

>>> circuit = graphsim.Circuit("H 0\nCX 0 1 0 2\nMX 0")
>>> counts = Counter(
...     circuit.simulate_shot(seed=s).register.canonical_key() for s in range(100)
... )
>>> len(counts)  # one state for each outcome of MX 0
2
```

[Canonical forms](canonical.md) explains the forms, all the methods, how they
are computed and how they are tested.

## Combine registers

{py:obj}`merge <graphsim.GraphRegister.merge>` (or `+`) returns a new register holding both states side by side. The
second register's qubits come after the first's:

```python
>>> pair = graphsim.GraphRegister(2)
>>> pair.H(0)
>>> pair.H(1)
>>> pair.CZ(0, 1)
>>> both = pair + graphsim.GraphRegister(1)
>>> both.adjacency_list()
[{1}, {0}, set()]
>>> both.vop_list()
['IA', 'IA', 'YC']
```

## Local Clifford operators

There are 24 single-qubit Cliffords, up to global phase. GraphSim names each
one with two characters: a Pauli (`I`, `X`, `Y`, `Z`) and a letter `A` to `F`.
{class}`~graphsim.LocCliffOp` can be made from that name, from its index 0 to
23, or from the two parts:

```python
>>> h = graphsim.LocCliffOp("YC")    # the Hadamard
>>> h.op
10
>>> h.get_name()
'YC'
>>> h.get_matrix()  # a 2 x 2 complex NumPy array
array([[ 0.70710677+0.j,  0.70710677+0.j],
       [ 0.70710677+0.j, -0.70710677+0.j]], dtype=complex64)
>>> graphsim.LocCliffOp(2, 2).get_name()  # Pauli Y (2), letter C (2)
'YC'

>>> gr = graphsim.GraphRegister(1)
>>> gr.VOP(0, graphsim.LocCliffOp("YB"))  # apply S
>>> gr.vop_list()  # S after the starting H
['IF']
```

Each name equals a product of $H$ and $S$ matrices, up to global phase. In
the table, the rightmost letter acts first, so $HS$ means "apply $S$, then
$H$".

| Name | Gate | Name | Gate | Name | Gate | Name | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IA` | $I$ | `XA` | $X$ | `YA` | $Y$ | `ZA` | $Z$ |
| `IB` | $HSSHS$ | `XB` | $S^\dagger$ ($SSS$) | `YB` | $S$ | `ZB` | $HSSHSSS$ |
| `IC` | $HSSHSSH$ | `XC` | $HSS$ | `YC` | $H$ | `ZC` | $SSH$ |
| `ID` | $SSSHS$ | `XD` | $SSHSH$ | `YD` | $SHS$ | `ZD` | $HSH$ |
| `IE` | $SHSH$ | `XE` | $SSHS$ | `YE` | $SSSHSH$ | `ZE` | $HS$ |
| `IF` | $SH$ | `XF` | $SSSH$ | `YF` | $SHSSHSSH$ | `ZF` | $SHSS$ |

`tests/test_local_clifford_mapping.py` checks this table against the
matrices.

## JavaScript

The WebAssembly module's `GraphRegister` has the same methods, with a few
differences:

- `new gs.GraphRegister(n, seed)` takes the seed as a second argument.
- `VOP(v, "YC")` takes the name, and `VOP_index(v, 10)` the index.
- `measure(v, force, basis)` takes all three arguments.
- `adjacency_list()` returns sorted arrays.
- `fast_cphase` is a property: `gr.fast_cphase = true`. The library-wide
  default is `gs.set_default_fast_cphase(true)`.
- `copy()`, `reduced_form()` and `canonical_form()` return new registers, and
  every register must be freed with `delete()`.
- There is no `canonical_key()`; compare `vop_list()` and `adjacency_list()` of
  the canonical forms instead.
- `lc_equivalent(other)` is the same, and `lc_operation(other)` returns one VOP
  name per qubit (apply it with `VOP(v, name)`) or `null`.

```js
const gr = new gs.GraphRegister(3, 42);   // seeded
gr.H(0); gr.H(1); gr.H(2);
gr.CZ(0, 1);
gr.measure(1, -1, "X");
gr.stabilizer_list();
gr.delete();
```

## Where next

- [Circuits](circuit.md) describe whole experiments, with noise, and run on a register.
- [Graph codes](graphcode.md) turn a register into an error-correcting code.
- [Canonical forms](canonical.md) compare and count states.
