# Correcting Pauli errors

A photon that arrives can still give a wrong outcome, and nothing announces it.
With `pauli=`, {py:class}`graphsim.LossDecoder` corrects such errors while it
decodes loss, for logical $X$, $Y$ and $Z$ measurements. This follows Sec. III and
App. A of {cite:t}`bell2023`.

```python
>>> import graphsim

>>> edges = [(a, a ^ b) for a in range(8) for b in (1, 2, 4) if a < a ^ b]
>>> cube = graphsim.GraphCode.from_edges(edges, input=0)  # equivalent to the Steane code
>>> lam = 0.01
>>> decoder = graphsim.LossDecoder(cube, "Z", transmission=0.9, pauli=(lam, lam, lam))
```

`pauli` is $(p_x, p_y, p_z)$ for every code qubit, or a list with one per code
qubit. An outcome is flipped by the two Paulis that anticommute with its basis, so
an $X$ outcome is wrong with probability $p_y + p_z$. The paper's error rate
$\lambda$ is `(lam, lam, lam)`, which flips each outcome with probability $2\lambda$.

## How it works

Without Pauli noise a decoding stops once a logical operator is measured. With it,
the decoder goes on and measures qubits that complete *checks*: stabilizers that lie
on the measured qubits in the measured bases. The value of a check is known in
advance, so a wrong value reveals a flip.

```python
>>> state = decoder.sample(1.0, seed=0)  # every qubit arrives
>>> len(state.measured), state.logical_operator().count("_") + state.logical_operator().count("I")
(7, 4)
```

The logical operator takes three qubits, and the other four are measured for the
checks. {py:obj}`logical_outcome <graphsim.LossDecoder.State.logical_outcome>`
then gives the likelier logical value given all the results, and
{py:obj}`error_probability <graphsim.LossDecoder.State.error_probability>` the
chance that it is wrong all the same. Here one result is flipped and corrected:

```python
>>> register = cube.register.copy()  # the input is entangled with the code
>>> state, results = decoder.run(register, [False] * 8)
>>> value = state.logical_outcome(results)
>>> results[0] ^= 1
>>> state.logical_outcome(results) == value
True
>>> state.error_probability(results) < 0.2
True
```

The correction is exact maximum likelihood for the results at hand. It costs at most
about $2^{m/2}$ operations for $m$ measured qubits.

What to measure is chosen by `method`:

- `"greedy"` and `"enumerate"` secure the logical operator first, exactly as without
  Pauli noise, and then complete the checks that say most about its value.
- `"optimal"` maximizes the chance that the outcome is there and right, over every
  adaptive policy that chooses from which qubits were lost.

## Fault probability

A measurement fails if it is lost or wrong.
{py:obj}`fault_probability <graphsim.LossDecoder.fault_probability>` gives the
exact chance for small codes, and
{py:obj}`sample_faults <graphsim.LossDecoder.sample_faults>` samples it for others
(0 right, 1 lost, 2 wrong):

```python
>>> round(decoder.fault_probability(), 4), round(1 - decoder.success_probability(), 4)
(0.0401, 0.0068)
>>> faults = decoder.sample_faults(0.9, 20_000, seed=1)
>>> bool(abs((faults > 0).mean() - decoder.fault_probability()) < 0.01)
True
```

The cube code beats a bare qubit up to $\lambda = 3.2\%$ without loss, as in
Fig. 6(b) of the paper. With both, it does so below the contour marked 1, as in
Fig. 6(d):

![Left: wrong logical outcomes against the Pauli error rate for the cube code. Right: logical fault probability divided by that of a bare qubit, against loss and Pauli error rate](/images/loss-decoding/cube-pauli-errors.png)

To correct more, encode every qubit again: see [Concatenated codes](/loss-decoding/concatenated.md).

## Limits

- The arbitrary basis takes no Pauli noise yet.
- The next measurement depends on which qubits were lost, not on the results so far.
- The heuristic choice of checks is not always optimal.
