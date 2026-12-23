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

The rest of this page goes through these steps, then compares the cost with a
tableau simulator.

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

## Comparing with Stim

[Stim](https://github.com/quantumlib/Stim) {cite:p}`gidney2021` simulates the same
circuits with a tableau: $2n$ Pauli strings of length $n$, stored as bits. The two
make different trade-offs:

| | GraphSim | Stim's tableau simulator |
| --- | --- | --- |
| What is stored | a graph and a VOP per qubit | a $2n \times 2n$ bit table |
| Memory | grows with the number of edges | grows as $n^2$ |
| Single-qubit gate | one table lookup | updates a column of the table |
| Two-qubit gate or measurement | rewrites the graph near the qubits, $O(d^2)$ | updates the whole table, $O(n)$ to $O(n^2)$ |
| What you can read off | the graph, the VOPs, canonical forms, LC equivalence | stabilizers and the tableau |
| Circuits | the same text format | the same text format |

Which one is faster depends on the circuit, and mostly on the degree: the number of
neighbors a qubit has in the graph. The charts below go up to 12,800 qubits and use three kinds of Clifford
circuit on $n$ qubits:

- **Local circuit (small degree).** The qubits sit on a line, and CZs act only between
  neighbors on it. There are six layers of CZs, alternating between the pairs
  (0, 1), (2, 3), ... and (1, 2), (3, 4), .... After each layer, every qubit gets a
  random $S$, $H$ or $\sqrt{X}$ with probability 0.3. The average degree stays the same
  however large $n$ is: about 3.
- **Random pairs (dense graph).** There are $3n$ CZs, each between two qubits picked at
  random from the whole register and followed by a random $S$, $H$ or $\sqrt{X}$ on a
  random qubit. A graph is *dense* when the degree grows in proportion to $n$. Here each
  qubit ends up joined to about a quarter of the others.
- **All pairs (complete graph).** There is one CZ on every pair of qubits and no other
  gate. Every qubit is joined to all the others, so no graph has more edges.

All three start with an $H$ on every qubit and end by measuring every fourth one. These are
the degrees just before the measurements, with the default CZ:

| Circuit | Qubits | Average degree | Largest degree |
| --- | --- | --- | --- |
| Local | 100 | 2.7 | 9 |
| Local | 12,800 | 3.4 | 31 |
| Random pairs | 100 | 24 | 49 |
| Random pairs | 12,800 | 3,324 | 4,942 |
| All pairs | $n$ | $n - 1$ | $n - 1$ |

### Circuit simulation

This chart runs a whole circuit in one call, once, on one core. The numbers change from
run to run and between machines.

- In local circuits, Stim is faster on small registers and GraphSim on large ones.
  GraphSim takes the lead between 800 and 1,600 qubits. At 12,800 qubits it is about 20
  times faster than Stim, and with [fast CZ](/reference/settings.md) about 28 times.
- With random pairs, Stim is faster at every size: about 20 times at 12,800 qubits, or 6
  times against fast CZ.
- With all pairs, Stim is up to 2 times faster than the default CZ at 1,600 qubits and
  below. GraphSim is ahead from 3,200 qubits on, and about 4 times faster at 12,800, or 8
  times with fast CZ.

![Circuit Simulation: time for one circuit with GraphSim, GraphSim with fast CZ, and Stim against the number of qubits, for local circuits, random pairs and all pairs](/images/states/stim-comparison.png)

### API simulation

When you call one method per gate from Python, as with
{py:class}`GraphRegister <graphsim.GraphRegister>` and Stim's `TableauSimulator`, the
calls themselves take time too. This chart times the same circuits that way: both
simulators get the same list of calls, such as `reg.CZ(0, 1)` and `sim.cz(0, 1)`, and the
time for one circuit is the total for making the simulator and all of its calls.

![API Simulation: time for one circuit with one method call per gate, with GraphRegister and with Stim's TableauSimulator, against the number of qubits](/images/states/stim-comparison-api.png)

Stim has two lines, because it can measure all the qubits in one `measure_many()` call
or one at a time with `measure()`, as when later gates depend on each result. Each
`measure()` call reworks the whole tableau, which takes minutes in total at 12,800
qubits. Against `measure_many()`:

- In local circuits, `GraphRegister` is faster at every size, about 13 times at 12,800
  qubits.
- With random pairs, Stim is ahead from 200 qubits on, or from 400 with fast CZ.
- With all pairs, `GraphRegister` is 3 to 7 times faster.

### Frame sampling

To collect many shots, both libraries run the circuit once and then track only how each
shot differs from that run (see [frame samplers](/circuits/frame-samplers.md)). This
chart times 10,000 shots with `sample(10_000, bit_packed=True)`, without the time to
compile the sampler. The graph plays no part here, so what counts is the number of gates,
not the degree.

![Frame Sampling: time for 10,000 shots with GraphSim's and Stim's compiled samplers against the number of qubits](/images/states/stim-comparison-sampling.png)

- In local circuits, GraphSim is 4 to 5 times faster.
- With random pairs, GraphSim is 2.5 to 5 times faster.
- With all pairs, Stim is up to 1.8 times faster from 400 qubits on.

These circuits have no noise. [Sampler validation](/reference/sampler-validation.md#speed)
times noisy error-correction circuits.

### Memory

This chart shows the most memory each library has allocated at once in the runs above. It
includes the parsed circuit in the first and last row. In the middle row there is no
parsed circuit, so it shows the size of the state itself.

![Peak Memory: peak memory of GraphSim and Stim against the number of qubits, with one row each for circuit simulation, API simulation and frame sampling](/images/states/stim-comparison-memory.png)

At 12,800 qubits, in MB:

| | Local | Random pairs | All pairs |
| --- | --- | --- | --- |
| Circuit simulation, GraphSim | 6.4 | 42 | 5,564 |
| Circuit simulation, Stim | 96 | 103 | 2,143 |
| API simulation, `GraphRegister` | 1.2 | 16 | 21 |
| API simulation, `TableauSimulator` | 95 | 95 | 95 |
| Frame sampling, GraphSim | 12 | 64 | 5,690 |
| Frame sampling, Stim | 81 | 93 | 6,144 |

- Stim's tableau has the same size for every circuit. The graph is smaller, even when
  it is complete, because each pair of qubits needs about two bits.
- With all pairs, the 82 million CZs of the parsed circuit take most of the memory.
  GraphSim stores a gate less compactly than Stim does.
- Fast CZ needs about the same memory as the default CZ.

### Which one to use

Many edges alone don't make GraphSim slow. In the complete graph every CZ meets a VOP
that commutes with it, so it only toggles one edge. The slow case is a dense graph whose
VOPs keep changing, as with random pairs: then CZs have to rewrite the graph around
qubits of high degree $d$. So the graph way pays off when qubits keep few neighbors.
{cite:t}`anders2006` expect this for quantum error
correction and entanglement purification, where circuits avoid acting on one qubit
too often so that errors don't spread.

(The charts are drawn by `benchmarks/stim_comparison.py`. In circuit simulation,
GraphSim's time includes returning the final register.) So GraphSim is a good fit for large, sparse states, and
Stim for dense states with many mixed gates. GraphSim is also the simulator that keeps the graph, which is what makes drawing a state,
[comparing states exactly](/states/canonical.md) and testing [LC
equivalence](/states/lc-classes.md) <!-- hidden: and [loss-tolerant decoding](/loss-decoding/idea.md) -->possible. For sampling a circuit many times, GraphSim's [frame
samplers](/circuits/frame-samplers.md) work the way Stim's do and are
[mostly faster on one core](/reference/sampler-validation.md#speed).

Every circuit GraphSim accepts is also a valid `stim.Circuit`, and the tests run
random circuits in both and compare the results, so you can use the two side by
side.

## Where next

- [Comparing states with canonical forms](/states/canonical.md) shows the exact state behind the graph.
- [Background and references](/reference/background.md) lists the C++ core and the papers.
