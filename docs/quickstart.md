# Quickstart

This page takes you through the whole library in five short steps, each of
which has its own tutorial for the details. You need `pip install graphstatesim`
and nothing else.

## Step 1: make a state and look at it

A {py:class}`~graphsim.GraphRegister` holds a stabilizer state as a graph plus a
local Clifford operator on every qubit. Make a three-qubit cluster state with
a Hadamard on each qubit and a CZ on each edge of a line:

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(3)
>>> for q in range(3):
...     reg.H(q)
...
>>> reg.CZ(0, 1)
>>> reg.CZ(1, 2)
>>> reg.adjacency_list()  # the graph
[{1}, {0, 2}, {1}]
>>> reg.stabilizer_list()  # the same state, as Paulis
['+XZI', '+ZXZ', '+IZX']
```

[The GraphRegister tutorial](graphregister.md) covers gates, measurements and
editing the graph.

## Step 2: measure it

Measuring the middle qubit in $Z$ cuts it out of the graph and leaves the other
two qubits unentangled. Passing `force` chooses the outcome when it is random:

```python
>>> reg.measure(1, force=0, basis="Z")
0
>>> reg.adjacency_list()
[set(), set(), set()]
```

## Step 3: run a circuit with noise

A {py:class}`~graphsim.Circuit` is Stim's circuit language. A shot gives you the
measurements, the detection events, and the final state:

```python
>>> circuit = graphsim.Circuit("""
...     H 0
...     CX 0 1
...     X_ERROR(0.1) 1
...     M 0 1
...     DETECTOR rec[-1] rec[-2]
... """)
>>> shot = circuit.simulate_shot(seed=3)
>>> shot.measurements.shape, shot.detectors.shape
((2,), (1,))
```

The detector fires when the noise flipped one of the two outcomes. [The circuit
tutorial](circuit.md) covers noise, loss and Stim.

## Step 4: sample many shots

The compiled samplers run at about Stim's speed, and a seed gives the same
samples on every machine:

```python
>>> detection_events = circuit.compile_detector_sampler(seed=1).sample(100_000)
>>> float(detection_events.mean().round(2))  # about the 10% error rate
0.1
```

See [Frame samplers](frame-sampler.md) for seeds, sinter and checks against Stim.

## Step 5: build an error-correcting code

Mark one vertex of a graph state as the input and the others become a quantum
error-correcting code. A 5-cycle with an input joined to every vertex is the
$[[5, 1, 3]]$ code:

```python
>>> edges = [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)]
>>> code = graphsim.GraphCode.from_edges(edges, input=5)
>>> code.n, code.k, code.distance()
(5, 1, 3)
>>> code.stabilizers()
['+XIXZZ', '+ZIZYY', '+IXZZX', '+IZYYZ']
```

[Graph codes](graphcode.md) shows how to read, encode and load codes, and
[Loss-tolerant decoding](loss-decoding.md) measures a logical qubit when photons
can be lost.
