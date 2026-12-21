# The idea and the pentagon code

Photon loss erases a qubit and says which one, but only when you try to measure
it. {py:class}`graphsim.LossDecoder` measures a logical qubit of a code with that
kind of loss, following Sec. II of {cite:t}`bell2023` (the reference
implementation is [LTdecode](https://github.com/tomjbell/LTdecode)). It is
written in C++. This page uses `method="enumerate"`, the paper's policy, which
lists every logical operator and costs time exponential in the number of code
qubits (see [Notes and limits](/reference/loss-decoder-notes.md)): 7 code qubits
take milliseconds. The default, `method="greedy"`, decodes larger codes without
enumerating, and `method="optimal"` gives the best possible policy for small ones (see
[Choosing a method](/loss-decoding/methods.md)). It continues [Graph codes](/codes/graph-codes.md), which builds the codes
used here.

## How it works

The decoder measures code qubits one at a time and chooses the next from which
earlier attempts succeeded. Its choices depend only on those outcomes, so the
decision tree can be walked exactly and the success probability is a polynomial
in the probability $\eta$ that a qubit is not lost. The `basis` says what is
measured:

| `basis` | Measures | Strategies |
| --- | --- | --- |
| `"X"`, `"Y"`, `"Z"` | a logical Pauli of logical qubit `logical` (Algorithm 1) | the logical operators, $\bar A$ times each stabilizer |
| `"arbitrary"` | the logical qubit in any basis, for $k = 1$ (Algorithm 2) | a target qubit and a Pauli pattern that teleports onto it |

For a Pauli, a logical operator is still possible while it is the identity on
every lost qubit and, on every measured qubit, the identity or the Pauli that
was measured. The measurement succeeds as soon as one lies entirely on measured
qubits (its eigenvalue is the product of the outcomes) and fails when none is
left. The next qubit to measure comes from the lightest operator that is left,
with ties going to the one with the fewest qubits still to measure.

For an arbitrary basis the logical qubit is teleported onto a target code qubit,
which is measured in that basis. A *strategy* is a pattern of Pauli measurements
on the other code qubits: the product of two stabilizers of the register (the
code with its input) that anticommute on the input and on the target and commute
everywhere else. The target is measured first; if it is lost, the decoder
switches target, and it switches strategy as other qubits are lost.

## The pentagon code

The pentagon code of Fig. 4 is the 5-cycle with one vertex as the input, a
$[[4, 1]]$ code. A Pauli is measured with probability
$\bar\eta = 2\eta^2 - \eta^4$ (the same for $X$, $Y$ and $Z$) and an arbitrary
basis with $\bar\eta = 4\eta^3 - 3\eta^4$:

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
>>> pauli = graphsim.LossDecoder(pentagon, "Z", method="enumerate")
>>> pauli.outcome_counts()  # {(measurements, losses): leaves that succeed}
{(2, 0): 1, (2, 1): 1, (3, 1): 1}
>>> arbitrary = graphsim.LossDecoder(pentagon, "arbitrary", method="enumerate")
>>> arbitrary.outcome_counts()
{(3, 0): 1, (3, 1): 3}
>>> eta = 0.8
>>> round(pauli.success_probability(eta), 6), round(2 * eta**2 - eta**4, 6)
(0.8704, 0.8704)
>>> round(arbitrary.success_probability(eta), 6), round(4 * eta**3 - 3 * eta**4, 6)
(0.8192, 0.8192)
```

The break-even loss is where the logical loss rate equals the physical one;
below it the code beats a bare qubit. The two decoders break even at different
losses, 38% for a Pauli and 23% for an arbitrary basis, as in the paper:

```python
>>> round(pauli.break_even_loss(), 4)  # (3 - sqrt(5)) / 2
0.382
>>> round(arbitrary.break_even_loss(), 4)
0.2324
```

Plotting the logical loss against the physical loss shows where each curve
crosses the dashed line of a bare qubit:

![Logical loss against physical loss for the pentagon code, Pauli and arbitrary-basis decoders, with their break-even points](/images/loss-decoding/pentagon-break-even.png)

## Where next

- [Decoding step by step](/loss-decoding/step-by-step.md) asks the decoder what to measure next.
