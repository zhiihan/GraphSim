# Choosing a method

The decoder can decide by enumerating every logical operator, by linear algebra
on the stabilizer generators, or by dynamic programming over the best possible
policy.

```python
>>> import graphsim
```

(loss-methods)=


`method` chooses how the decoder decides what to measure:

| `method` | Decides by | Cost | Use it for |
| --- | --- | --- | --- |
| `"enumerate"` (default) | the paper's ranking of every logical operator or strategy | $2^n$ to build | reproducing the paper |
| `"register"` | linear algebra on the stabilizer generators, plus a heuristic search | polynomial per shot | codes too large to enumerate (up to 63 qubits) |
| `"optimal"` | dynamic programming over the measured and lost qubits | $5^n$ ($6^n$ arbitrary), at most 8 qubits | the best any adaptive policy can do |

The register method never lists the stabilizer group. Write $M$ for the qubits
measured so far, with their bases, and $L$ for those found lost. Whether some
logical operator lies on $M$ in the measured bases (success), and whether one
still avoids $L$ (still possible), are linear systems over GF(2) in the
generators, solved by elimination. In the arbitrary basis it looks for two
stabilizers of the register whose letters differ on the input and on the
target. Once their supports are measured, the input and the target are an
isolated Bell pair. Only the choice of the next operator is heuristic. The
elimination runs with the unmeasured qubits in a few seeded orders, which gives
operators whose unmeasured support cannot be shrunk. It keeps the one that the
fewest single losses would ruin, then the one with the fewest qubits left to
measure, and holds it until a loss hits it. The seeds come from $(M, L)$, so a
decoding is the same on every machine. In the arbitrary basis the search can
miss a strategy that exists, so it may give up early.

The optimal method uses the fact that the probability of success depends only
on $(M, L)$. It is the best over the next qubit $q$ and basis $b$ of

$$P(M, L) = \max_{q, b}\; \eta_q\, P(M + q{:}b,\ L) + (1 - \eta_q)\, P(M,\ L + q).$$

The policy depends on the transmission, so it needs one. Among equally good
choices it takes the one with the fewest expected attempts. Since it is optimal,
it is the yardstick for the other two. On a 5-qubit code the paper's ranking
falls well short of it, while the register heuristic reaches it:

```python
>>> reg = graphsim.GraphRegister(6)
>>> for v in range(6):
...     reg.H(v)
...
>>> for a, b in [(0, 3), (0, 4), (0, 5), (1, 4), (1, 5), (2, 3), (2, 5), (3, 4), (3, 5)]:
...     reg.CZ(a, b)
...
>>> code = graphsim.GraphCode(reg, inputs=[0])
>>> [round(graphsim.LossDecoder(code, "X", method=m).success_probability(0.8), 4) for m in ("enumerate", "register")]
[0.7168, 0.8192]
>>> round(graphsim.LossDecoder(code, "X", method="optimal", transmission=0.8).success_probability(), 4)
0.8192
```

The same code across a range of losses, for an $X$ measurement:

![Logical loss against physical loss for the enumerate, register and optimal methods on a five-qubit code](/images/loss-decoding/methods.png)

On random codes of at most 7 qubits, both heuristics are usually optimal, and
the register one is as close as the paper's or closer. The optimal arbitrary-basis
tolerance does not change under local complementation (App. D of {cite:t}`bell2023`),
which the tests check. Neither heuristic is invariant, because their tie-breaks
are not.


## Where next

- [Decoding lossy circuit shots](/loss-decoding/shots.md) runs a decoder on a simulated shot.
- [Sampling loss decoding](/loss-sampling/estimates.md) estimates success for large codes.
