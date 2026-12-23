# LC classes

Two states are *locally Clifford equivalent* (LC equivalent) when a Clifford on
each qubit separately turns one into the other. Entanglement is a property of
the whole class: local operations can't create or remove it. For graph states,
there is a neat description (Van den Nest, Dehaene and De Moor): the states of
two graphs are LC equivalent exactly when one graph can be reached from the
other by a sequence of *local complementations*, which toggle every edge among
the neighbors of one vertex. All the states reachable that way are an *LC
class*.

![The five graphs in the LC class of the four-qubit GHZ state: four stars and the complete graph](/images/states/lc-class.png)

The class of the four-qubit GHZ state has five graphs. A local complementation at
the center of a star gives the complete graph, and at any vertex of the complete
graph gives the star centered there. Leaves of a star have one neighbor, so
complementing them changes nothing. The five graphs are five different
states, but one local Clifford per qubit turns any one into any other.

## Testing equivalence

Two states can differ and still be related by local Cliffords, one per
qubit. {py:obj}`lc_equivalent() <graphsim.GraphRegister.lc_equivalent>` decides that, and
{py:obj}`lc_operation() <graphsim.GraphRegister.lc_operation>` returns the operations: applying
`VOP(v, ops[v])` to every qubit gives the other state, up to global phase. A
star and a triangle are equivalent (local complementation at the center turns
one into the other); a single edge with an isolated qubit is not:

```python
>>> import graphsim

>>> def graph(n, edges):
...     reg = graphsim.GraphRegister(n)
...     for v in range(n):
...         reg.H(v)
...     for a, b in edges:
...         reg.CZ(a, b)
...     return reg
>>> star = graph(3, [(0, 1), (0, 2)])
>>> triangle = graph(3, [(0, 1), (0, 2), (1, 2)])
>>> star.lc_equivalent(triangle)
True
>>> [op.get_name() for op in star.lc_operation(triangle)]
['XD', 'IE', 'IE']
>>> star.lc_equivalent(graph(3, [(1, 2)]))
False
```

{py:obj}`lc_operation() <graphsim.GraphRegister.lc_operation>` is not the
local complementation itself but the local Cliffords that relate the two
states. {py:obj}`local_complement() <graphsim.GraphRegister.local_complement>`
toggles the edges and leaves the vertex operators alone, which gives another
member of the class:

```python
>>> ghz = graph(4, [(0, 1), (0, 2), (0, 3)])
>>> other = ghz.copy()
>>> other.local_complement(0)  # the center: a star becomes K4
>>> other.adjacency_list()
[{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}]
>>> ghz.lc_equivalent(other)
True
>>> ghz.canonical_key() == other.canonical_key()  # but they are different states
False
```

## A sequence of local complementations

Two graph states are LC equivalent exactly when one graph can be reached from
the other by local complementations.
{py:obj}`lc_sequence() <graphsim.GraphRegister.lc_sequence>` finds such a
sequence, compares only the graphs (VOPs are ignored), and returns `None` when
there is none. It is built from the solutions of Bouchet's test, so it takes
O(n^4) and at most 2n steps. It is short but not always the shortest:

```python
>>> star.lc_sequence(triangle)
[0]
>>> line = graph(4, [(0, 1), (1, 2), (2, 3)])
>>> other = line.copy()
>>> for v in [1, 2, 1]:
...     other.local_complement(v)
>>> other.adjacency_list()  # a pivot on the edge 1-2: the line becomes a square
[{2, 3}, {2, 3}, {0, 1}, {0, 1}]
>>> seq = line.lc_sequence(other)
>>> seq
[1, 2, 1]
>>> for v in seq:
...     line.lc_rewrite(v)  # keeps the state
>>> line.adjacency_list() == other.adjacency_list()
True
>>> [op.get_name() for op in line.lc_operation(other)]  # what is left
['ZA', 'IC', 'IC', 'ZA']
```

{py:obj}`lc_rewrite() <graphsim.GraphRegister.lc_rewrite>`
is the local complementation that keeps the state (it updates the vertex
operators), so after the sequence the graphs agree and
{py:obj}`lc_operation() <graphsim.GraphRegister.lc_operation>` gives the local
Cliffords that are left.

<!-- hidden:
## Why it matters

Properties of a state that come from its entanglement are the same across a
class. Bell, Pettersson and Paesani (Appendix D of the loss-tolerance paper)
show that the best loss tolerance a graph code can reach, over every adaptive
measurement policy, does not change under local complementation. A heuristic
decoder's tie-breaks are not so invariant, so two LC-equivalent codes can get
different heuristic results; the `"optimal"` method of
[Choosing a method](/loss-decoding/methods.md) is the one that sees the class.
-->

## How the test works

The test is Bouchet's, as written for graph states by Van den Nest, Dehaene and
De Moor ([Phys. Rev. A 70, 034302](https://arxiv.org/abs/quant-ph/0405023)): a
linear system over GF(2) in the $4n$ entries of the local Clifford, solved per
connected component, then a check of at most $O(n^2)$ candidate solutions. It
costs $O(n^4)$, about a millisecond at 40 qubits. Qubit labels are kept:
graphs that are equivalent only after relabelling the qubits (isomorphism) are
not recognized. `canonical_key()` cannot do this, since it identifies the
exact state.

## Where next

- [Split decomposition](/states/split-decomposition.md) cuts a graph into cliques, stars and prime graphs, along cuts that are the same across an LC class.
- [Comparing states with canonical forms](/states/canonical.md) identifies the exact state instead of the class.
- [Canonical forms in detail](/reference/canonical-forms.md) defines the forms and gives the algorithm.
