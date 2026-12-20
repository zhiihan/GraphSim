# How GraphSim simulates

A stabilizer circuit can be simulated by tracking a table of $2n$ Pauli
operators, as Stim does, or by tracking a graph, as GraphSim does. This page
explains the graph way: what is stored, what a gate or a measurement does to it,
what it costs, and how it compares with a tableau simulator.

## A graph and one operator per qubit

GraphSim stores an $n$-qubit stabilizer state as a graph state plus one local
Clifford operator per qubit, the *vertex operator* (VOP):

$$
|\psi\rangle = (\mathrm{VOP}_0 \otimes \dots \otimes \mathrm{VOP}_{n-1}) |G\rangle ,
$$

where $|G\rangle$ puts $|+\rangle$ on every vertex and a CZ on every edge. Every
stabilizer state can be written this way (Anders and Briegel, 2006). The graph
says who is entangled with whom, and the VOPs say in which basis. A register
shows both:

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(3)
>>> for q in range(3):
...     reg.H(q)
...
>>> reg.CZ(0, 1)
>>> reg.CZ(1, 2)
>>> reg.adjacency_list(), reg.vop_list()  # a line, with identity VOPs
([{1}, {0, 2}, {1}], ['IA', 'IA', 'IA'])
```

There are 24 single-qubit Cliffords up to phase, so a VOP is one of 24 names
([the table](/reference/local-cliffords.md)). The register's memory holds one
small integer per qubit and the edge lists, so it grows with the number of
edges, not as $n^2$.

## Gates

A single-qubit Clifford only changes the VOP of its qubit: GraphSim looks up the
product of the new gate and the old VOP in a $24 \times 24$ table. That costs the
same however big the register is.

A CZ is harder. If both VOPs are simple enough, the CZ toggles the edge between
the two qubits and a lookup table updates their VOPs. Otherwise GraphSim first *rewrites the graph near the two qubits* with local
complementations, which change the graph without changing the state, until the
VOPs are simple enough. The rewrite touches the neighbors of the two qubits, so
the cost grows with their number, the degree $d$, as $O(d^2)$ in the worst case.
The faster rules of Hu and Khesin bring some cases down to $O(d)$ ([Settings](/reference/settings.md)).

## Measurements

A $Z$ measurement of a qubit removes it from the graph: its edges go and its VOP
becomes the eigenstate that was found. A $Y$ or $X$ measurement first uses a local
complementation to join the qubit's neighbors to each other, so that the state of
the others survives, and then cuts the qubit out the same way. The picture shows
the middle qubit of a cluster state measured in each basis:

![A five-qubit cluster state and the graph after measuring the middle qubit in Z](/images/graphregister/measurement.png)

![The same graph after measuring the middle qubit in Y and in X](/images/graphregister/measurement-yx.png)

If the outcome is random, GraphSim draws it from the register's own seeded
generator, so a seed gives the same outcomes on every machine. If the state fixes
the outcome, that is what comes back.

## Local complementation

The rewrite that does the work is *local complementation*: at a vertex $v$, toggle
every edge between two neighbors of $v$. On its own it changes the state; with
the right Cliffords on $v$ and its neighbors, it doesn't.
{py:obj}`invert_neighborhood() <graphsim.GraphRegister.invert_neighborhood>` is
that compensated version:

![A star graph and the same state after invert_neighborhood(0), drawn with its vertex operators](/images/graphregister/local-complementation.png)

It is why one state has many descriptions, and why [canonical forms](/states/canonical.md)
are needed to compare them. All graphs one local complementation apart are in
the same [LC class](/states/lc-classes.md).

## Comparing with Stim

[Stim](https://github.com/quantumlib/Stim) simulates the same circuits with a
tableau: $2n$ Pauli strings of length $n$, stored as bits. The two make different
trade-offs:

| | GraphSim | Stim's tableau simulator |
| --- | --- | --- |
| What is stored | a graph and a VOP per qubit | a $2n \times 2n$ bit table |
| Memory | grows with the number of edges | grows as $n^2$ |
| Single-qubit gate | one table lookup | updates a column of the table |
| Two-qubit gate or measurement | rewrites the graph near the qubits, $O(d^2)$ | updates the whole table, $O(n)$ to $O(n^2)$ |
| What you can read off | the graph, the VOPs, canonical forms, LC equivalence | stabilizers and the tableau |
| Circuits | the same text format | the same text format |

On speed, Stim is the faster tableau simulator, and not by a little. This chart
times random Clifford circuits on both, on one machine. In *local* circuits, where
every qubit stays joined to a few neighbors, GraphSim catches up as the register
grows. In circuits with random pairs, the graph becomes dense and Stim stays far
ahead:

![Time to simulate random circuits with GraphSim and Stim against the number of qubits, for local circuits and for random pairs](/images/states/stim-comparison.png)

(The picture is drawn by `benchmarks/stim_comparison.py`. GraphSim's time includes
returning the final register.) So GraphSim is not a faster Stim. It is the
simulator that keeps the graph, which is what makes drawing a state,
[comparing states exactly](/states/canonical.md), testing [LC
equivalence](/states/lc-classes.md) and [loss-tolerant decoding](/loss-decoding/idea.md)
possible. For sampling a circuit many times, GraphSim's [frame
samplers](/sampling/frame-samplers.md) work the way Stim's do and run at about
the same speed.

Every circuit GraphSim accepts is also a valid `stim.Circuit`, and the tests run
random circuits in both and compare the results, so you can use the two side by
side.

## Where next

- [Comparing states with canonical forms](/states/canonical.md) shows the exact state behind the graph.
- [Background and references](/reference/background.md) lists the C++ core and the papers.
