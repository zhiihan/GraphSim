# Estimating success by sampling

The exact numbers in the loss-decoding pages come from walking the decoder's
whole decision tree, which doubles in size with every code qubit. For a code
with dozens of qubits, sample instead. Run many shots, each of them one adaptive
decoding in which every attempted qubit is lost at random. The fraction that
succeeds estimates the success probability. With `method="register"` a shot
costs polynomial time, so this works up to the decoder's limit of 63 code
qubits.

One shot is a loop:

1. The decoder picks the next qubit and basis from what it has seen so far.
2. A coin with probability $\eta_q$ decides whether qubit $q$ is there.
3. If the logical measurement has succeeded, or can no longer succeed, the shot
   ends. Otherwise it goes back to step 1.

## Shots against the exact value

Start with the pentagon code, whose exact value is known:

```python
>>> import graphsim
>>> import math

>>> pentagon = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0)
>>> decoder = graphsim.LossDecoder(pentagon, "Z", method="register")
>>> eta = 0.8
>>> ok = decoder.sample_shots(eta, 100_000, seed=1)
>>> ok.shape, ok.dtype
((100000,), dtype('bool'))
>>> p = ok.mean()
>>> error = math.sqrt(p * (1 - p) / len(ok))
>>> exact = decoder.success_probability(eta)
>>> round(exact, 4), bool(abs(p - exact) < 4 * error)
(0.8704, True)
```

{py:obj}`sample_shots(transmission, shots, seed=...) <graphsim.LossDecoder.sample_shots>`
returns one bool per shot. The standard error of the estimate is
$\sqrt{p(1-p)/N}$, about $\pm 0.001$ for $10^5$ shots here. The transmission is
one float, or one per code qubit.

## A code too large to enumerate

A 60-qubit code has $2^{59}$ logical operators per Pauli, far too many to list.
The register method never lists them, and a shot takes well under a
millisecond:

```python
>>> n = 61
>>> edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + 7) % n) for i in range(0, n, 2)]
>>> big = graphsim.GraphCode.from_edges(edges, input=0)
>>> big.n
60
>>> z = graphsim.LossDecoder(big, "Z", method="register")
>>> rate = z.sample_shots(0.9, 2_000, seed=1).mean()
>>> bool(0.9 < rate <= 1.0)
True
```

To find a threshold, sweep the loss and compare the logical success rate with
$\eta$. Where the code does better than a bare qubit, the rate is above $\eta$.

## Where next

- [Reproducible batches and sinter](/loss-sampling/batches.md).
