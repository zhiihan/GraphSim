# Noise and photon loss

GraphSim models a lost photon as an erasure, and a circuit can carry the loss of
each qubit<!-- hidden: , which the [loss decoder](/loss-decoding/idea.md) then works with -->.
This page adds loss to a circuit, shows how a decoder sees it, and builds a
photonic fusion with the usual noise.

```python
>>> import graphsim
```

(photon-loss)=

## Photon loss

A lost photon is an erasure: its qubit is traced out. GraphSim writes this as
Stim's `HERALDED_ERASE(p)`, placed wherever the photon can be lost, and
carries it out in two steps when it fires:

1. Measure the qubit in $Z$ and discard the result. In a graph state, that
   cuts the vertex out of the graph, which is exactly the partial trace on its
   neighbours.
2. Apply a uniformly random Pauli, which leaves the qubit fully mixed.

Measuring and then depolarising is the same channel as depolarising alone,
$\rho \mapsto \tfrac{I}{2} \otimes \mathrm{Tr}_q\,\rho$, which is how Stim
treats `HERALDED_ERASE`. Every outcome distribution therefore matches Stim's,
and the shot's graph shows the lost vertex disconnected. Both random choices
come from the shot's seed, so shots stay reproducible.

```python
>>> line = graphsim.Circuit("H 0 1 2\nCZ 0 1 1 2\nHERALDED_ERASE(1) 1")
>>> line.simulate_shot(seed=0).register.adjacency_list()
[set(), set(), set()]
```

The lost qubit stays fully mixed through later gates. A single-qubit gate
leaves it unchanged, but a two-qubit gate reaches its partner: a `CZ` with a
lost qubit applies $Z$ to the partner with probability 1/2. The decoder never
sees that error.

### Unheralded loss

In dual rail, a lost photon shows up only when it fails to click at
measurement, with no record of when or where in the circuit it was lost. We
call this **unheralded loss**. GraphSim models it like this:

- Put `HERALDED_ERASE(p)` at each place the photon can be lost, with that
  place's loss probability. For a photon that only goes through linear optics
  between its source and its measurement, one `HERALDED_ERASE` just before the
  measurement is enough: where it is lost along that path makes no
  difference.
- Treat the herald bits in {py:obj}`measurements <graphsim.ShotResult.measurements>` as ground truth, and don't give them
  to the decoder.
- Give the decoder {py:obj}`erased <graphsim.ShotResult.erased>`. A measurement result is erased if any of its
  qubits was lost since that qubit was last reset (`R`, `MR` and their X and Y
  forms). Measuring doesn't clear it, because a lost photon stays lost until a
  new one is prepared, so both results of a fusion are erased if either
  photon was lost. `SWAP` moves the flag with the photon.

Set loss per photon by putting one `HERALDED_ERASE` on each photon's qubit.
The per-fusion loss rate $1 - (1-\ell_1)(1-\ell_2)$ then follows on its own.

{py:obj}`transmission() <graphsim.Circuit.transmission>` gives the probability
that each qubit is still there at the end: the product of $1 - p$ over its
erasures since its last reset, following `SWAP`s. {py:obj}`lost <graphsim.ShotResult.lost>`
says which qubits a shot actually lost<!-- hidden: . Together they feed
{py:class}`~graphsim.LossDecoder` (see {ref}`loss-shots`) -->:

```python
>>> lossy = graphsim.Circuit("HERALDED_ERASE(0.1) 0 1\nHERALDED_ERASE(0.5) 1\nSWAP 1 2")
>>> [round(t, 6) for t in lossy.transmission()]
[0.9, 1.0, 0.45]
>>> graphsim.Circuit("HERALDED_ERASE(1) 0\nH 1").simulate_shot(seed=0).lost
array([ True, False])
```

(fusion-example)=

## A fusion with photonic noise

Fusing two graph states with a dual-rail type-II fusion measures $X_1 X_2$ and
$Z_1 Z_2$ on the two fused qubits. With the fusion biased so that a failure
still returns $Z_1 Z_2$:

- **Loss** of each photon is an erasure: `HERALDED_ERASE(p_loss)` on each
  fused qubit. The fusion's outcomes are erased if either photon is lost.
- **Fusion failure** loses the $X_1 X_2$ outcome but keeps $Z_1 Z_2$:
  `HERALDED_PAULI_CHANNEL_1(p_fail/2, 0, 0, p_fail/2)`. The herald fires with
  probability $p_\text{fail}$, and half the time it applies $Z$, which
  randomises $X_1 X_2$ and leaves $Z_1 Z_2$ alone.
- **Partial distinguishability** flips the $X_1 X_2$ outcome:
  `Z_ERROR(p_flip)`, with $p_\text{flip} \approx (1 - V)/2$ for Hong–Ou–Mandel
  visibility $V$.

```python
>>> fusion = graphsim.Circuit("""
...     # Two 2-qubit graph states: 0-1 and 2-3.
...     H 0 1 2 3
...     CZ 0 1 2 3
...     # Photonic noise on the fused qubit.
...     HERALDED_ERASE(0.05) 1 2
...     HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
...     Z_ERROR(0.02) 1
...     # The fusion, then read out the outer qubits.
...     MPP X1*X2 Z1*Z2
...     MX 0 3
...     # X0 X3 times Z1 Z2 is fixed by the fusion.
...     DETECTOR rec[-1] rec[-2] rec[-3]
... """)

>>> shot = fusion.simulate_shot(seed=5)
>>> lost1, lost2, failed, xx, zz, x0, x3 = shot.measurements   # lost1, lost2: ground truth
>>> shot.erased[3:5]  # what the decoder sees for XX, ZZ
array([ True,  True])
```
