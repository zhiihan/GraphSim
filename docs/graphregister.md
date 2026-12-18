# GraphRegister

{class}`graphsim.GraphRegister` is GraphSim's simulator: a register of qubits
in a stabilizer state, changed one gate or measurement at a time. Use it when
you want to work with the graph directly. To describe a whole circuit, with
noise, use [Circuits](circuit.md), which runs on a `GraphRegister`
underneath.

## How the state is stored

A register stores its state as a graph plus one local Clifford operator per
qubit, the vertex operator (VOP):

|ψ⟩ = (VOP₀ ⊗ VOP₁ ⊗ … ⊗ VOPₙ₋₁) |G⟩

where |G⟩ is the graph state of the graph G: |+⟩ on every vertex and a CZ on
every edge. Every stabilizer state can be written this way. The three ways to
look at it are:

```python
import graphsim

gr = graphsim.GraphRegister(3)
gr.adjacency_list()     # [set(), set(), set()]: no edges
gr.vop_list()           # ['YC', 'YC', 'YC']: YC is the Hadamard
gr.stabilizer_list()    # ['+ZII', '+IZI', '+IIZ']: the state |000>
```

A new register starts in |0…0⟩: no edges, and a Hadamard as every vertex
operator, since H|+⟩ = |0⟩.

## Gates

```python
gr = graphsim.GraphRegister(3)
for q in range(3):
    gr.H(q)
gr.CZ(0, 1)
gr.CZ(1, 2)

gr.adjacency_list()     # [{1}, {0, 2}, {1}]: a linear cluster state
gr.vop_list()           # ['IA', 'IA', 'IA']: identity VOPs
gr.stabilizer_list()    # ['+XZI', '+ZXZ', '+IZX']
```

| Method | Gate |
| --- | --- |
| `H(v)`, `S(v)`, `X(v)`, `Z(v)` | Hadamard, S = diag(1, i), Pauli X, Pauli Z |
| `I(v)` (also `Id`, `identity`) | nothing, but grows the register to include `v` |
| `VOP(v, op)` | any of the 24 local Cliffords, as a {class}`~graphsim.LocCliffOp` (below) |
| `CZ(a, b)` | controlled-Z |
| `CX(c, t)` | controlled-X, control `c`, target `t` |

Single-qubit gates only change the qubit's VOP, so they are cheap. `CZ` and
`CX` rewrite the graph near the two qubits. Two-qubit gates need two different
qubits, and raise `ValueError` otherwise, as Stim does.

Gates on a qubit past the end of the register add qubits, in |0⟩, up to
that index:

```python
gr = graphsim.GraphRegister(1)
gr.H(3)
len(gr)                 # 4
```

There is no `Y` or `S_DAG` method. Apply them with `VOP`, or use a
{class}`~graphsim.Circuit`, which supports all of Stim's single-qubit gates.

## Measurements

`measure(vertex, force=-1, basis="Z")` measures one qubit in the X, Y or Z
basis and returns 0 for the +1 eigenvalue and 1 for −1. The qubit is left in
the eigenstate it was found in, with no edges.

```python
ghz = graphsim.GraphRegister(3)
ghz.H(0)
ghz.CX(0, 1)
ghz.CX(0, 2)
ghz.stabilizer_list()            # ['+XXX', '+ZZI', '+ZIZ']

m = ghz.measure(0)               # 0 or 1, at random
ghz.stabilizer_list()            # ['+ZII', '+IZI', '+IIZ'] or ['-ZII', '-IZI', '-IIZ']
```

When the outcome is random, `force=0` or `force=1` picks it. When the state
determines the outcome, `force` is ignored and the determined outcome is
returned.

Random outcomes come from a generator that belongs to the register. Give a
seed to make them reproducible: the same seed and the same operations give the
same outcomes on every run and platform. Copies and merges carry on from the
original register's generator state.

```python
def run(seed):
    gr = graphsim.GraphRegister(3, seed=seed)
    gr.H(0)
    gr.CX(0, 1)
    gr.CX(0, 2)
    return [gr.measure(q, basis="X") for q in range(3)]

run(seed=42) == run(seed=42)      # True
```

Without a seed, the generator is seeded from the operating system. (The
`randomize` argument is from the original release: given a value of 0 or
more, and no seed, it seeds with the current time plus that value.)

```python
ghz = graphsim.GraphRegister(3)
ghz.H(0)
ghz.CX(0, 1)
ghz.CX(0, 2)
ghz.measure(1, force=1, basis="X")   # 1
ghz.stabilizer_list()                # ['-XIX', '-IXI', '+ZIZ']
```

## Reading the state

| Method | Returns |
| --- | --- |
| `stabilizer_list()` | n stabilizer generators as strings, sign first, e.g. `'+XZI'` |
| `adjacency_list()` | a list of neighbor sets, one per qubit |
| `adjacency_matrix()` | an n × n NumPy `uint8` array |
| `vop_list()` | the VOP names, e.g. `['IA', 'YC']` |
| `print_adjacency_list()` | each vertex's VOP and neighbors, as text |
| `num_qubits()`, `len(gr)` | the number of qubits |

`stabilizer_list()` gives one generator per qubit: X on that qubit and Z on its
neighbors, conjugated by the VOPs. Generators are not unique, so two registers
in the same state can list different generators. To compare states, use
`canonical_stabilizers()` or `canonical_key()`, below.

The stored graph is the same on every platform for the same operations. When
GraphSim has to pick a neighbor (in X measurements and CZ gates), it picks the
lowest-numbered one.

## Changing the graph directly

These methods work on the stored representation rather than applying a gate:

| Method | Effect | State |
| --- | --- | --- |
| `invert_neighborhood(v)` | local complementation on `v`, with VOPs adjusted to compensate | unchanged |
| `local_complementation(v)` | toggle every edge between neighbors of `v`; VOPs unchanged | changed |
| `add_edge(a, b)`, `del_edge(a, b)`, `toggle_edge(a, b)` | edit one edge; VOPs unchanged (self-loops raise `ValueError`) | changed |

`invert_neighborhood` gives another way to write the same state, which is how
GraphSim simplifies VOPs before a CZ. The others are for building states from
a graph you already have. With identity VOPs, adding an edge is the same as
a CZ, so a graph state can be written down directly:

```python
star = graphsim.GraphRegister(4)
for q in range(4):
    star.H(q)                  # identity VOPs
for leaf in (1, 2, 3):
    star.add_edge(0, leaf)     # the same as CZ(0, leaf) here
star.stabilizer_list()         # ['+XZZZ', '+ZXII', '+ZIXI', '+ZIIX']

star.local_complementation(0)
star.adjacency_list()          # [{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}]
```

## Reduced and canonical forms

Many graphs and VOPs describe the same state, and the ones GraphSim stores
depend on the order of operations. Hsieh, Lim and Wang
([arXiv:2109.10210](https://arxiv.org/abs/2109.10210), Section III) define two
standard ways to write a state:

- **Reduced form**: every VOP is c z, with c one of I, S or H and z one of I
  or Z (z acts first), and no edge joins two qubits whose c is H. In
  GraphSim's names the six VOPs are `IA` (I), `ZA` (Z), `YB` (S), `XB` (S Z),
  `YC` (H) and `XC` (H Z).
- **Canonical form**: reduced form in which every neighbor of a qubit whose c
  is H has a higher index. Each state has exactly one canonical form, so two
  registers hold the same state (up to global phase) if and only if their
  canonical forms have the same edges and VOPs.

| Method | Returns |
| --- | --- |
| `reduce()`, `canonicalize()` | nothing: rewrites the register in place, keeping the state |
| `reduced_form()`, `canonical_form()` | a new register in that form; the original is unchanged |
| `is_reduced()`, `is_canonical()` | whether the register is already in that form |
| `canonical_key()` | a hashable `(VOP names, sorted edges)` tuple of the canonical form |
| `canonical_stabilizers()` | the stabilizer group in Stim's canonical form |
| `copy()` | an independent copy of the register |

The rewrites only use `invert_neighborhood` (local complementation, with the
VOPs adjusted), so the state never changes. Which qubit is rewritten is chosen
by index, so the result is the same on every platform. For a register with
maximum degree d, they take O(n d²) time.

```python
gr = graphsim.GraphRegister(3)
gr.H(0)
gr.CX(0, 1)
gr.CX(0, 2)                      # GHZ state
gr.vop_list()                    # ['IA', 'YC', 'YC']
gr.adjacency_list()              # [{1, 2}, {0}, {0}]
gr.is_reduced()                  # True
gr.is_canonical()                # False: qubit 1 has H and a lower neighbor, 0

c = gr.canonical_form()
c.vop_list()                     # ['YC', 'YC', 'IA']
c.adjacency_list()               # [{2}, {2}, {0, 1}]
c.is_canonical()                 # True
```

`canonical_key()` makes it easy to count how often each final state appears,
for example over shots of a circuit:

```python
from collections import Counter

circuit = graphsim.Circuit("H 0\nCX 0 1 0 2\nMX 0")
counts = Counter(
    circuit.simulate_shot(seed=s).register.canonical_key() for s in range(100)
)
len(counts)                      # 2: one state for each outcome of MX 0
```

`canonical_stabilizers()` puts the generators in reduced row echelon form,
with the columns in the order X₀, Z₀, X₁, Z₁, …, which is how Stim's
`TableauSimulator.canonical_stabilizers()` does it. The list is unique to the
state, and equal to Stim's for the same state (written with `I` where Stim
writes `_`):

```python
gr.canonical_stabilizers()       # ['+XXX', '+ZIZ', '+IZZ']
```

`tests/test_canonical_form.py` checks all of this against Stim, and checks
that the canonical forms of all 1080 three-qubit stabilizer states are
different.

## Combining registers

`merge` (or `+`) returns a new register holding both states side by side. The
second register's qubits come after the first's:

```python
pair = graphsim.GraphRegister(2)
pair.H(0)
pair.H(1)
pair.CZ(0, 1)
both = pair + graphsim.GraphRegister(1)
both.adjacency_list()          # [{1}, {0}, set()]
both.vop_list()                # ['IA', 'IA', 'YC']
```

## Local Clifford operators

There are 24 single-qubit Cliffords, up to global phase. GraphSim names each
one with two characters: a Pauli (`I`, `X`, `Y`, `Z`) and a letter `A` to `F`.
{class}`~graphsim.LocCliffOp` can be made from that name, from its index 0 to
23, or from the two parts:

```python
h = graphsim.LocCliffOp("YC")    # the Hadamard
h.op                             # 10
h.get_name()                     # 'YC'
h.get_matrix()                   # 2 x 2 complex NumPy array
graphsim.LocCliffOp(2, 2).get_name()   # 'YC': Pauli Y (2), letter C (2)

gr = graphsim.GraphRegister(1)
gr.VOP(0, graphsim.LocCliffOp("YB"))   # apply S
gr.vop_list()                           # ['IF']: S after the starting H
```

Each name equals a product of H and S matrices, up to global phase. In the
table, the rightmost letter acts first, so `HS` means "apply S, then H".

| Name | Gate | Name | Gate | Name | Gate | Name | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IA` | I | `XA` | X | `YA` | Y | `ZA` | Z |
| `IB` | HSSHS | `XB` | S† (SSS) | `YB` | S | `ZB` | HSSHSSS |
| `IC` | HSSHSSH | `XC` | HSS | `YC` | H | `ZC` | SSH |
| `ID` | SSSHS | `XD` | SSHSH | `YD` | SHS | `ZD` | HSH |
| `IE` | SHSH | `XE` | SSHS | `YE` | SSSHSH | `ZE` | HS |
| `IF` | SH | `XF` | SSSH | `YF` | SHSSHSSH | `ZF` | SHSS |

`tests/test_local_clifford_mapping.py` checks this table against the
matrices.

## JavaScript

The WebAssembly module's `GraphRegister` has the same methods, with a few
differences:

- `new gs.GraphRegister(n, seed)` takes the seed as a second argument.
- `VOP(v, "YC")` takes the name, and `VOP_index(v, 10)` the index.
- `measure(v, force, basis)` takes all three arguments.
- `adjacency_list()` returns sorted arrays.
- `copy()`, `reduced_form()` and `canonical_form()` return new registers, and
  every register must be freed with `delete()`.
- There is no `canonical_key()`; compare `vop_list()` and `adjacency_list()` of
  the canonical forms instead.

```js
const gr = new gs.GraphRegister(3, 42);   // seeded
gr.H(0); gr.H(1); gr.H(2);
gr.CZ(0, 1);
gr.measure(1, -1, "X");
gr.stabilizer_list();
gr.delete();
```
