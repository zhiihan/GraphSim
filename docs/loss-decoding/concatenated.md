# Concatenated codes

Encode every code qubit in another code, and again, and a logical measurement
fails less and less often, as long as loss and errors are below a threshold.
{py:class}`graphsim.ConcatenatedCode` holds one graph code per layer, the outermost
first, and {py:class}`graphsim.ConcatenatedDecoder` measures logical $X$, $Y$ or $Z$.
This follows Sec. IV B of {cite:t}`bell2023`.

```python
>>> import graphsim

>>> edges = [(a, a ^ b) for a in range(8) for b in (1, 2, 4) if a < a ^ b]
>>> cube = graphsim.GraphCode.from_edges(edges, input=0)
>>> code = graphsim.ConcatenatedCode([cube, cube, cube])
>>> code
graphsim.ConcatenatedCode(n=343, layers=[7, 7, 7])
>>> lam = 0.02
>>> decoder = graphsim.ConcatenatedDecoder(
...     code, "Z", transmission=0.8, pauli=(lam, lam, lam)
... )
```

## How it works

A {py:class}`graphsim.LossDecoder` runs on every block. When the outermost one asks
for a qubit in some basis, the block below measures that logical Pauli, and so on
down to the physical qubits. A block that fails is a lost qubit to the layer above.

A block that succeeds passes up its corrected outcome and how likely that is wrong.
`messages` chooses what that is:

- `"shot"` (the default) is the probability given the block's results in this very
  shot, so a block whose checks disagree is trusted less. This is the message
  passing of {cite:t}`poulin2006`.
- `"average"` is the block's average error rate, as in Bell et al.

![Logical failure against loss and against the Pauli error rate, for one to four layers of the cube code: thresholds at 50% loss, 3.2% errors with average messages and 5.4% with messages of single shots](/images/loss-decoding/cube-concatenated.png)

The first two panels reproduce Fig. 7(c) and (d) of the paper. The third shows
what the confidence of single shots adds. It matters more with loss as well: at 20%
loss the threshold in $\lambda$ is about 1.0% with averages and between 3.4% and 3.8%
with single shots.

## Failure rates

{py:obj}`sample_faults <graphsim.ConcatenatedDecoder.sample_faults>` simulates every
physical qubit the decoder asks for (0 right, 1 lost, 2 wrong):

```python
>>> faults = decoder.sample_faults(5_000, seed=1)
>>> bool(0.01 < (faults > 0).mean() < 0.025)
True
```

{py:obj}`success_probability <graphsim.ConcatenatedDecoder.success_probability>` is
exact, and with `messages="average"` so is
{py:obj}`fault_probability <graphsim.ConcatenatedDecoder.fault_probability>`:

```python
>>> averages = graphsim.ConcatenatedDecoder(
...     code, "Z", transmission=0.8, pauli=(lam, lam, lam), messages="average"
... )
>>> round(averages.fault_probability(), 2)
0.23
```

## Decoding measurements

{py:obj}`decode <graphsim.ConcatenatedDecoder.decode>` calls your function for each
physical qubit it wants. The function returns the outcome bit, or `None` if the
qubit is lost. {py:obj}`flatten <graphsim.ConcatenatedCode.flatten>` gives the whole
code as one {py:class}`graphsim.GraphCode`, where physical qubit $i$ is vertex
$i + 1$:

```python
>>> pentagon = graphsim.GraphCode.from_edges(
...     [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0
... )
>>> small = graphsim.ConcatenatedCode([pentagon, pentagon])
>>> flat = small.flatten()
>>> flat.n, flat.distance()
(16, 4)
>>> circuit = graphsim.Circuit("X 0")  # the logical state |1>
>>> circuit += flat.encoder_circuit()
>>> register = circuit.simulate_shot(seed=0).register
>>> def measure(i, basis):
...     return None if i == 3 else register.measure(i + 1, basis)
>>> decoder = graphsim.ConcatenatedDecoder(small, "Z", transmission=0.9)
>>> decoder.decode(measure)
graphsim.ConcatenatedDecoder.Result(success=True, outcome=1, error_probability=0.0)
```

## Limits

- The bases are $X$, $Y$ and $Z$; there is no arbitrary basis yet.
- Every physical qubit has the same noise.
- A block that fails in one basis counts as lost in all of them, as in the paper,
  even if another logical Pauli could still be measured.
- The decision tree of a block is walked in every layer but the outermost, so those
  layers need small codes, up to about 14 qubits. The number of layers is not limited.
