# Loss-tolerant decoding

Photon loss erases a qubit and says which one, but only when you try to measure
it. {py:class}`graphsim.LossDecoder` measures a logical qubit of a code with that
kind of loss, following Sec. II of {cite:t}`bell2023` (the reference
implementation is [LTdecode](https://github.com/tomjbell/LTdecode)). It is
written in C++. By default it enumerates every logical operator, which costs
time exponential in the number of code qubits (see
[Notes and limits](#notes-and-limits)): 7 code qubits take milliseconds.
`method="register"` decodes larger codes without enumerating, and
`method="optimal"` gives the best possible policy for small ones (see
[Choosing a method](#choosing-a-method)). It continues [Graph codes](graphcode.md), which builds the codes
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
>>> pauli = graphsim.LossDecoder(pentagon, "Z")
>>> pauli.outcome_counts()  # {(measurements, losses): leaves that succeed}
{(2, 0): 1, (2, 1): 1, (3, 1): 1}
>>> arbitrary = graphsim.LossDecoder(pentagon, "arbitrary")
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

![Logical loss against physical loss for the pentagon code, Pauli and arbitrary-basis decoders, with their break-even points](images/loss-decoding/pentagon-break-even.png)

(loss-distance)=

## Code distance and loss distance

Two numbers count how many qubits a code can lose, and they answer different
questions:

- The **code distance** $d$, from {py:obj}`GraphCode.distance() <graphsim.GraphCode.distance>`,
  is the least weight of a logical operator: the $d$ of $[[n, k, d]]$. Any
  $d - 1$ erasures can be corrected, with any recovery operation you like.
- The **loss distance**, from {py:obj}`LossDecoder.loss_distance() <graphsim.LossDecoder.loss_distance>`,
  is the fewest losses that can make one decoder fail. That decoder measures
  one logical (a Pauli, or the arbitrary basis) with single-qubit measurements,
  chosen adaptively. Any `loss_distance() - 1` losses are tolerated, whichever
  qubits they hit. It depends on the basis and on the decoder's policy, not only
  on the code.

For the pentagon code the two agree: the code distance is 2, and so is the loss
distance in every basis. One lost qubit never defeats the decoder, but two can:

```python
>>> pentagon.distance()
2
>>> [graphsim.LossDecoder(pentagon, b).loss_distance() for b in ("X", "Y", "Z", "arbitrary")]
[2, 2, 2, 2]
```

That agreement is a feature of this small code. Neither number bounds the other. A
star graph has code distance 1, yet its logical $X$ survives the loss of all but
one qubit. The $[[5, 1, 3]]$ code has distance 3, yet every one of its logical
measurements can fail after two losses:

```python
>>> star = graphsim.GraphRegister(5)
>>> for v in range(5):
...     star.H(v)
...
>>> for v in range(1, 5):
...     star.CZ(0, v)
...
>>> star = graphsim.GraphCode(star, inputs=[0])
>>> star.distance(), [graphsim.LossDecoder(star, b).loss_distance() for b in "XYZ"]
(1, [4, 1, 1])

>>> five = graphsim.GraphCode.from_edges(
...     [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)], input=5
... )
>>> five.distance(), [graphsim.LossDecoder(five, b).loss_distance() for b in ("X", "Y", "Z", "arbitrary")]
(3, [2, 2, 2, 2])
```

`loss_distance` follows the decision tree along every path with at most $t$
losses, for $t = 0, 1, \ldots$, so it costs about $n^t$ decodings. That is cheap
when the answer is small, even for a large code with `method="register"`.
`max_losses` stops the search early: the call returns `None` once it knows the
decoder survives every pattern of that many losses.

## Decode as qubits are measured

{py:obj}`decode(outcomes) <graphsim.LossDecoder.decode>` says what to measure
next, given whether each earlier measurement succeeded (`True`) or its qubit was
lost (`False`), in the order they were asked for. Call it again with one more
outcome after each attempt:

```python
>>> pauli.decode([]).next
Attempt(qubit=1, basis='Z')
>>> d = pauli.decode([False])  # qubit 1 was lost
>>> d.lost, d.next
([1], Attempt(qubit=2, basis='Y'))
>>> d = pauli.decode([False, True, True])
>>> d.finished, d.success, d.logical_operator
(True, True, '+IYYI')
>>> arbitrary.decode([]).next  # the target comes first
Attempt(qubit=4, basis='arbitrary')
>>> arbitrary.decode([True, True, True]).strategy
Strategy(target=4, pattern={1: 'Z', 3: 'Z'}, checks=('ZIII', 'ZIZI'))
```

For a Pauli, `logical_operator` is the operator that was read out and
{py:obj}`logical_outcome(results) <graphsim.LossDecoder.Decoding.logical_outcome>` turns the
outcome bits of the successful measurements into the value of the logical Pauli,
signs included. For an arbitrary basis, `strategy` is the completed strategy
(signs and Pauli corrections are not tracked: the decoder decides what to
measure, not what to apply afterwards). {py:obj}`sample(transmission, seed) <graphsim.LossDecoder.sample>`
runs a whole decoding in which each attempt succeeds with the given probability.

`d.next` is a {py:class}`LossDecoder.Attempt <graphsim.LossDecoder.Attempt>`;
{py:obj}`instruction() <graphsim.LossDecoder.Attempt.instruction>` gives it as a
circuit instruction (`MX`, `MY` or `M`), or `None` for an arbitrary-basis target.
The decoder's result types live under {py:class}`~graphsim.LossDecoder`:
`LossDecoder.Attempt`, `LossDecoder.Strategy`, `LossDecoder.Decoding` and
`LossDecoder.Run`.

## Loss that differs per qubit

Every attempt is on a different qubit, so each successful leaf of the decision
tree is a set of qubits that were there and a set that were lost, and the
probability of success is a multilinear polynomial in the transmissions
$\eta_v$ of the code qubits:
$P = \sum_\text{leaves} \prod_{v\,\text{there}} \eta_v \prod_{v\,\text{lost}} (1 - \eta_v)$.
{py:obj}`success_leaves() <graphsim.LossDecoder.success_leaves>` lists the
leaves, {py:obj}`success_polynomial() <graphsim.LossDecoder.success_polynomial>`
expands the sum into monomials, and `success_probability` takes one
transmission per code qubit as well as a single one. With every $\eta_v = \eta$
it is the polynomial above:

```python
>>> pauli.success_polynomial()  # 2 eta^2 - eta^4, qubit by qubit
{(1, 2, 3, 4): -1, (1, 4): 1, (2, 3): 1}
>>> round(pauli.success_probability([0.9, 0.5, 0.5, 0.9]), 6)  # qubits 1, 2, 3, 4
0.8575
```

Given a transmission, the decoder may also choose by it. Its rankings prefer
the operator (or strategy) whose remaining qubits are most likely all there,
and for a Pauli, optionally try the least reliable qubit first. They are greedy
and not always better than the paper's choices, so the decoder walks the tree of
each policy at that transmission and keeps the best, the paper's on a tie (as
for a uniform transmission). {py:obj}`policy <graphsim.LossDecoder.policy>` says
which it kept, and `success_probability()` with no argument evaluates it at its
own transmission:

```python
>>> five = graphsim.GraphRegister(6)  # the [[5, 1, 3]] code again
>>> for v in range(6):
...     five.H(v)
...
>>> for i in range(5):
...     five.CZ(i, (i + 1) % 5)
...     five.CZ(5, i)
...
>>> five = graphsim.GraphCode(five, inputs=[5])
>>> eta = [0.5, 0.95, 0.6, 0.95, 0.7]
>>> aware = graphsim.LossDecoder(five, "Z", transmission=eta)
>>> aware.policy
'ranked, least reliable first'
>>> round(graphsim.LossDecoder(five, "Z").success_probability(eta), 4), round(aware.success_probability(), 4)
(0.6812, 0.8688)
```

(loss-shots)=

(loss-methods)=

## Choosing a method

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

![Logical loss against physical loss for the enumerate, register and optimal methods on a five-qubit code](images/loss-decoding/methods.png)

On random codes of at most 7 qubits, both heuristics are usually optimal, and
the register one is as close as the paper's or closer. The optimal arbitrary-basis
tolerance does not change under local complementation (App. D of {cite:t}`bell2023`),
which the tests check. Neither heuristic is invariant, because their tie-breaks
are not.

## Decode a lossy circuit shot

Once the code is prepared, only measurements follow; the decoder decides
their bases and their order. So a shot is a circuit of the encoder and
`HERALDED_ERASE`s (see {ref}`photon-loss`), and
{py:obj}`run(register, lost) <graphsim.LossDecoder.run>` measures the shot's
register as the decoder asks, skipping the qubits the shot lost. It returns a
{py:class}`LossDecoder.Run <graphsim.LossDecoder.Run>` with the decoding, the
measurement results, the logical value and the measurements made, as a
{py:class}`~graphsim.Circuit`:

```python
>>> c = graphsim.Circuit()                            # logical |0> on input 0
>>> c += pentagon.encoder_circuit()
>>> c.append("HERALDED_ERASE", [1], 1.0)              # qubit 1 is lost
>>> eta = [c.transmission()[q] for q in pentagon.qubits]
>>> z = graphsim.LossDecoder(pentagon, "Z", transmission=eta)
>>> shot = c.simulate_shot(seed=0)
>>> r = z.run(shot.register, shot.lost)
>>> r.success, r.logical_outcome, r.decoding.lost
(True, 0, [1])
>>> print(r.circuit)
MY 2
MY 3
```

Qubit 1 was lost, so it was not measured, and the decoder read $\bar Z$
from $Y_2 Y_3$ instead. To go one
attempt at a time, call {py:obj}`step <graphsim.LossDecoder.step>` and pass the
last `Run` back as `resume`. An arbitrary-basis target is not measured: `run`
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

## Notes and limits

- With `method="enumerate"` the arbitrary-basis decoder enumerates the $2^{n+1}$
  elements of the register's stabilizer group, and a Pauli decoder the
  $2^{n-k}$ logical operators, so each extra qubit at least doubles the time and
  memory. `method="register"` avoids this (see [Choosing a method](#choosing-a-method)). The only
  hard limit is 63 code qubits (qubit sets are 64-bit masks). The decision tree
  is walked once and cached, so `success_probability` is a polynomial
  evaluation. Walking it is exponential for every method, so for large codes
  estimate the success probability with `sample`.
- Strategies that factor into stabilizers on disjoint supports are skipped, as in
  LTdecode, and in the arbitrary basis ties between equally good strategies go to
  the last one in a fixed order. LTdecode's order depends on its dictionary
  insertion order, so on graphs with ties the success probability can differ
  slightly from LTdecode's.
- Only integer arithmetic is used for the tree and plain multiplication for the
  powers, and `sample` draws from a fixed generator, so results are the same on
  every machine.

## From JavaScript

The WebAssembly module has `LossDecoder` with method `"register"` only. The
calls that walk the whole decision tree (`success_probability`,
`success_polynomial`, `outcome_counts`, `break_even_loss`) and the ones only
`"enumerate"` has (`logical_operators`, `strategies`) are left out. Results
are plain objects, and `success` is `null` until decoding finishes.

```js
const code = gs.GraphCode.from_edges([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], 0);
const dec = new gs.LossDecoder(code, "Z");      // or (code, basis, logical, transmission)
dec.decode([]);              // {finished: false, success: null, next: {qubit, basis}, ...}
dec.decode([true, false]);   // after one success and one loss
dec.loss_distance();         // 2
dec.sample_shots(0.8, 1000, 7);   // Uint8Array, 1 where decoding succeeded
dec.sample_shot(0.8, 7, 12);      // shot 12 of that batch, as a decoding
dec.logical_outcome(outcomes, results);  // Pauli bases, after success
dec.delete();
code.delete();
```

`sample_shot` replaces Python's `LossDecoder.shot_seed`, whose 64-bit seeds a
JavaScript number cannot hold.
