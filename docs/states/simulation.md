# How GraphSim simulates

Writing down a general state of $n$ qubits takes $2^n$ numbers, which is hopeless
beyond a few dozen qubits. *Stabilizer circuits* are an exception. They use only
Clifford gates (such as $H$, $S$, CNOT and CZ), Pauli measurements and resets, and an
ordinary computer can simulate them efficiently. This is the Gottesman-Knill
theorem {cite:p}`gottesman1998`.

The usual way is to track a table of Pauli operators, a *tableau*
{cite:p}`aaronson2004`, as Stim does. GraphSim tracks a graph instead, with the
algorithm of {cite:t}`anders2006`. In short:

1. The state is stored as a graph, plus one small label per qubit.
2. A single-qubit gate changes one label.
3. A CZ adds or removes an edge, sometimes after rewriting the graph near its two
   qubits.
4. A measurement cuts the qubit out of the graph.

The rest of this page goes through these steps. [Comparing with
Stim](/states/comparing-with-stim.md) compares the speed and memory with a tableau
simulator.

## A graph and one operator per qubit

A *graph state* $|G\rangle$ is made by putting every qubit in $|+\rangle$ and
applying a CZ along every edge of a graph $G$ {cite:p}`hein2004`. Not every
stabilizer state is a graph state, but every one is a graph state up to a
single-qubit Clifford on each qubit {cite:p}`vandennest2004`. So GraphSim stores
the graph and those Cliffords, called *vertex operators* (VOPs):

$$
|\psi\rangle = (\mathrm{VOP}_0 \otimes \dots \otimes \mathrm{VOP}_{n-1}) |G\rangle .
$$

The graph holds the entanglement, and the VOPs say which basis each qubit is in.
There are only 24 single-qubit Cliffords up to phase, so a VOP is one of 24 names
([the table](/reference/local-cliffords.md)). The memory needed is one small
integer per qubit and the list of edges, so it grows with the number of edges, not
as $n^2$.

## An example: a GHZ state

A new register is $|000\rangle$. That is a graph with no edges and a Hadamard,
named `YC`, on every qubit, because $H|+\rangle = |0\rangle$:

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(3)
>>> reg.adjacency_list(), reg.vop_list()
([set(), set(), set()], ['YC', 'YC', 'YC'])
```

An $H$ on qubit 0 cancels its Hadamard and leaves the identity, `IA`. The graph
does not change:

```python
>>> reg.H(0)
>>> reg.adjacency_list(), reg.vop_list()
([set(), set(), set()], ['IA', 'YC', 'YC'])
```

Two CNOTs entangle the qubits, and each one adds an edge:

```python
>>> reg.CX(0, 1)
>>> reg.CX(1, 2)
>>> reg.adjacency_list(), reg.vop_list()
([{1}, {0, 2}, {1}], ['YC', 'IA', 'YC'])
```

So the GHZ state $(|000\rangle + |111\rangle)/\sqrt{2}$ is stored as the line
0–1–2 with a Hadamard on each end.

## Gates

**Single-qubit gates** only change the VOP of their qubit. GraphSim looks up the
product of the new gate and the old VOP in a $24 \times 24$ table, which costs the
same however big the register is.

**CZ** is the one two-qubit gate that needs its own rule, because the others are a CZ
with single-qubit gates around it. For example, a CNOT is a CZ with an $H$ before
and after on the target. There are two cases:

- *The easy case.* If the VOPs of both qubits commute with CZ, as $I$, $Z$, $S$ and
  $S^\dagger$ do, the CZ can act directly on the graph. It toggles the edge between
  the two qubits: adds it if it is missing, removes it if it is there.
- *The other case.* A VOP such as $H$ is in the way. GraphSim first *rewrites the
  graph near the two qubits*, without changing the state, until the VOPs are simple
  enough. The rewrite is a [local complementation](#local-complementation), and at
  most five are needed to clear one VOP. If a qubit has no neighbors except possibly
  the other one, there is nothing to rewrite with, and a lookup table gives the
  answer.

The rewrite touches the neighbors of the two qubits, so the cost grows with their
number, the degree $d$, as $O(d^2)$ in the worst case. The optional rules of
{cite:t}`hu2022` bring some cases down to $O(d)$ ([Settings](/reference/settings.md)).

## Local complementation

*Local complementation* at a vertex $v$ toggles every edge between two neighbors of
$v$: neighbors that were joined are separated, and neighbors that were not are
joined. On its own it changes the state, but with the right Cliffords on $v$ and its
neighbors, it doesn't. {py:obj}`lc_rewrite() <graphsim.GraphRegister.lc_rewrite>` is
that compensated version:

![A star graph and the same state after lc_rewrite(0), drawn with its vertex operators](/images/graphregister/local-complementation.png)

This gives GraphSim its freedom: it can trade an awkward VOP for a different set of
edges. It is also why one state has many descriptions, and why [canonical
forms](/states/canonical.md) are needed to compare them. All graphs that local
complementations turn into each other are in the same [LC
class](/states/lc-classes.md).

## Measurements

To measure a qubit, GraphSim first uses its VOP to translate the measurement into one
on the bare graph state. For example, measuring $Z$ on a qubit whose VOP is $H$ is
measuring $X$ on the graph. What happens next depends on the translated basis:

- **$Z$** removes the qubit's edges.
- **$Y$** joins the qubit's neighbors to each other with a local complementation,
  then removes the qubit's edges.
- **$X$** does a similar but longer rewrite, which also uses one of the neighbors.

Either way the measured qubit ends up with no edges, and the VOPs are updated to
match the outcome. A $Z$ measurement costs $O(d)$, and the other two cost up to
$O(d^2)$. The picture shows the middle qubit of a cluster state measured in each
basis:

![A five-qubit cluster state and the graph after measuring the middle qubit in Z](/images/graphregister/measurement.png)

![The same graph after measuring the middle qubit in Y and in X](/images/graphregister/measurement-yx.png)

If the outcome is random, GraphSim draws it from the register's own seeded
generator, so a seed gives the same outcomes on every machine. If the state fixes
the outcome, that is what comes back.

## Where next

- [Comparing with Stim](/states/comparing-with-stim.md) shows when the graph is faster than a tableau, and when it is not.
- [Comparing states with canonical forms](/states/canonical.md) shows the exact state behind the graph.
- [Background and references](/reference/background.md) lists the C++ core and the papers.
