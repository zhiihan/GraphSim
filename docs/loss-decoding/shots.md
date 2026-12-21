# Decoding lossy circuit shots

A circuit can lose qubits, and the decoder can read a shot of it. This page runs
the decoder on a lossy shot and checks it against the state.

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(5)
>>> for v in range(5):
...     reg.H(v)
...
>>> for v in range(5):
...     reg.CZ(v, (v + 1) % 5)
...
>>> pentagon = graphsim.GraphCode(reg, inputs=[0])
```

(loss-shots)=

## Decode a lossy circuit shot

Once the code is prepared, only measurements follow; the decoder decides
their bases and their order. So a shot is a circuit of the encoder and
`HERALDED_ERASE`s (see {ref}`photon-loss`), and
{py:obj}`run(register, lost) <graphsim.LossDecoder.run>` measures the shot's
register as the decoder asks, skipping the qubits the shot lost. It returns
the final [State](/loss-decoding/state.md) and the measurement results. The
state turns the results into the logical value, and gives the measurements made
as a {py:class}`~graphsim.Circuit`:

```python
>>> c = graphsim.Circuit()                            # logical |0> on input 0
>>> c += pentagon.encoder_circuit()
>>> c.append("HERALDED_ERASE", [1], 1.0)              # qubit 1 is lost
>>> eta = [c.transmission()[q] for q in pentagon.qubits]
>>> z = graphsim.LossDecoder(pentagon, "Z", transmission=eta, method="enumerate")
>>> shot = c.simulate_shot(seed=0)
>>> state, results = z.run(shot.register, shot.lost)
>>> state.success, state.logical_outcome(results), state.lost
(True, 0, [1])
>>> print(state.circuit())
MY 2
MY 3
```

Qubit 1 was lost, so it was not measured, and the decoder read $\bar Z$
from $Y_2 Y_3$ instead. To go one
action at a time, call `run` with `max_attempts=1` and pass the last state back
as `state`; each call returns only its own new results. You can step the state
with any other policy in between. An arbitrary-basis target is not measured: `run`
records it as there unless lost and leaves the measurement in the arbitrary
basis to you.

## Check a Pauli decoder against the state

The tests also run the decoder against the state by hand. They
build the progenitor register, measure the qubits it asks for in the bases it
chooses (skipping the ones the channel loses), and compare. After a successful
decoding the input vertex is in an eigenstate of $Z$ for logical $X$, $X$ for
logical $Z$ and $Y$ for logical $Y$, with the eigenvalue that `logical_outcome`
read off the outcomes. This catches wrong operators and wrong signs, which the
success probability alone would not.

## Where next

- [Correcting Pauli errors](/loss-decoding/pauli-errors.md) handles wrong outcomes as well as lost ones.
