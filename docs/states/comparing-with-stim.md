# Comparing with Stim

[Stim](https://github.com/quantumlib/Stim) {cite:p}`gidney2021` simulates the same
circuits with a tableau: $2n$ Pauli strings of length $n$, stored as bits. The two
make different trade-offs:

| | GraphSim | Stim's tableau simulator |
| --- | --- | --- |
| What is stored | a graph and a [vertex operator (VOP)](/states/simulation.md#a-graph-and-one-operator-per-qubit) per qubit | a $2n \times 2n$ bit table |
| Memory | grows with the number of edges | grows as $n^2$ |
| Single-qubit gate | one table lookup | updates a column of the table |
| Two-qubit gate or measurement | rewrites the graph near the qubits, $O(d^2)$ | updates the whole table, $O(n)$ to $O(n^2)$ |
| What you can read off | the graph, the VOPs, canonical forms, LC equivalence | stabilizers and the tableau |
| Circuits | the same text format | the same text format |

Which one is faster depends on the circuit, and mostly on the degree: the number of
neighbors a qubit has in the graph.

## The test circuits

The charts below go up to 12,800 qubits and use three kinds of Clifford circuit on $n$
qubits:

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

## Circuit simulation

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

## API simulation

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

## Frame sampling

To collect many shots, both libraries run the circuit once and then track only how each
shot differs from that run (see [frame samplers](/circuits/frame-samplers.md)). This
chart times 10,000 shots with `sample(10_000, bit_packed=True)`, without the time to
compile the sampler. The graph plays no part here, so what counts is the number of gates,
not the degree.

![Frame Sampling: time for 10,000 shots with GraphSim's and Stim's compiled samplers against the number of qubits](/images/states/stim-comparison-sampling.png)

- In local circuits, GraphSim is 4 to 5 times faster.
- With random pairs, GraphSim is 2.5 to 5 times faster.
- With all pairs, Stim is up to 1.8 times faster from 400 qubits on.

### Noisy error-correction circuits

The circuits above have no noise. The times below are in milliseconds for
100,000 shots, best of 7. These circuits come from
`stim.Circuit.generated` at noise $10^{-3}$, run on one x86-64 core with
AVX-512, against Stim 1.15.

| Circuit | Qubits | Measurements | GraphSim | GraphSim, `bit_packed=True` | Stim | Stim, `bit_packed=True` | GraphSim detectors | Stim detectors |
|---|---|---|---|---|---|---|---|---|
| Repetition code, d = 25, 25 rounds | 49 | 625 | 47 | 38 | 619 | 133 | 50 | 650 |
| Rotated surface code, d = 5, 5 rounds | 64 | 145 | 15 | 13 | 122 | 33 | 14 | 83 |
| Rotated surface code, d = 11, 11 rounds | 274 | 1441 | 183 | 134 | 1274 | 367 | 165 | 1263 |
| Colour code, d = 7, 7 rounds | 55 | 163 | 21 | 18 | 139 | 47 | 20 | 87 |

- **Measurement records.** With `bit_packed=True` on both, GraphSim is about 2.5
  to 3.5 times faster than Stim. By default both return unpacked bools.
  Unpacking costs Stim more time than the sampling itself, so the packed columns
  are the fair comparison.
- **Detector samplers.** With unpacked output, GraphSim's is 4 to 13 times faster
  than Stim's. Much of that is again Stim's unpacking.
- **Before the frame sampler.** One GraphSim shot per sample took between 290 µs
  (repetition code) and 9 ms (d = 11) per shot. That made the d = 11 surface
  code thousands of times slower than it is now.
- **Compiling.** Compiling costs one GraphSim shot, 9 ms for the d = 11
  surface code. Stim's tableau reference shot is faster.

## Memory

This chart shows the most memory each library has allocated at once on the three test
circuits. It includes the parsed circuit in the first and last row. In the middle row there is no
parsed circuit, so it shows the size of the state itself.

![Peak Memory: peak memory of GraphSim and Stim against the number of qubits, with one row each for circuit simulation, API simulation and frame sampling](/images/states/stim-comparison-memory.png)

At 12,800 qubits, in MB:

| | Local | Random pairs | All pairs |
| --- | --- | --- | --- |
| Circuit simulation, GraphSim | 4.8 | 41 | 1,191 |
| Circuit simulation, Stim | 96 | 103 | 2,143 |
| API simulation, `GraphRegister` | 1.2 | 16 | 21 |
| API simulation, `TableauSimulator` | 95 | 95 | 95 |
| Frame sampling, GraphSim | 10 | 61 | 1,434 |
| Frame sampling, Stim | 81 | 93 | 6,144 |

- Stim's tableau has the same size for every circuit. The graph is smaller, even when
  it is complete, because each pair of qubits needs about two bits.
- With all pairs, the 82 million CZs of the parsed circuit take most of the memory.
  GraphSim stores each qubit of a gate in 4 bytes.
- In small circuits of random pairs, up to 1,600 qubits, GraphSim needs more memory than
  Stim's tableau simulator.
- Fast CZ needs about the same memory as the default CZ.

## Which one to use

Many edges alone don't make GraphSim slow. In the complete graph every CZ meets a VOP
that commutes with it, so it only toggles one edge. The slow case is a dense graph whose
VOPs keep changing, as with random pairs: then CZs have to rewrite the graph around
qubits of high degree $d$. So the graph way pays off when qubits keep few neighbors.
{cite:t}`anders2006` expect this for quantum error
correction and entanglement purification, where circuits avoid acting on one qubit
too often so that errors don't spread.

So GraphSim is a good fit for large, sparse states, and Stim for dense states with many
mixed gates. GraphSim is also the simulator that keeps the graph, which is what makes
drawing a state, [comparing states exactly](/states/canonical.md) and testing [LC
equivalence](/states/lc-classes.md) <!-- hidden: and [loss-tolerant decoding](/loss-decoding/idea.md) -->possible. For sampling a circuit many times, GraphSim's
[frame samplers](/circuits/frame-samplers.md) work the way Stim's do, and are faster
unless the circuit has very many gates per qubit.

Every circuit GraphSim accepts is also a valid `stim.Circuit`, and the tests run
random circuits in both and compare the results, so you can use the two side by
side.

## Running the benchmarks

```console
uv run --with matplotlib --with memray python benchmarks/stim_comparison.py
uv run python benchmarks/frame_sampler_speed.py
```

The first draws the charts, and takes about 25 minutes. With `--redraw` it draws them
from the saved results instead. In circuit simulation, GraphSim's time includes returning
the final register. The second prints the table of noisy circuits.

## Where next

- [How GraphSim simulates](/states/simulation.md) explains the graph, the VOPs and the degree.
- [Sampler validation](/reference/sampler-validation.md) checks the samplers' statistics against Stim's.
