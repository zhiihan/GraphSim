# Tutorial: loss-tolerant decoding

Photon loss erases a qubit and says which one, but only when you try to measure
it. {py:class}`graphsim.LossDecoder` measures a logical qubit of a code with that
kind of loss, following Sec. II of {cite:t}`bell2023` (the reference
implementation is [LTdecode](https://github.com/tomjbell/LTdecode)). It is
written in C++. Its cost is exponential in the number of code qubits (see
[Notes and limits](#notes-and-limits)), so keep codes small: 7 code qubits take
milliseconds. It continues [Graph codes](graphcode.md), which builds the codes
used here.

:::{admonition} In this tutorial
:class: note
1. [Build a decoder](#step-1-the-pentagon-code) for the pentagon code and read its success probability.
2. Tell the [code distance from the loss distance](#two-distances-code-distance-and-loss-distance), then [decode as qubits are measured](#step-2-decode-as-qubits-are-measured), one attempt at a time.
3. Give each qubit [its own loss rate](#step-3-loss-that-differs-per-qubit).
4. [Decode a lossy circuit shot](#step-4-decode-a-lossy-circuit-shot).
5. [Check a Pauli decoder against the state](#step-5-check-a-pauli-decoder-against-the-state).
:::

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

## Step 1: the pentagon code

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

## Two distances: code distance and loss distance

Two different numbers describe how well a code survives loss, and they are easy
to mix up.

- The **code distance** $d$ is the least weight of any logical operator, the $d$
  in $[[n, k, d]]$. It is a property of the code alone, and
  {py:obj}`GraphCode.distance() <graphsim.GraphCode.distance>` reports it. It
  tells how many erased qubits the whole encoded state survives: $d - 1$ erasures
  can always be corrected.
- The **loss distance** of a measurement is the largest number of lost qubits
  after which the decoder is still guaranteed to measure one particular logical
  operator, whichever qubits are lost. It belongs to the code and the `basis`,
  because the decoder only needs one representative of that Pauli to land on
  qubits that survived, and it adapts as qubits are lost. It can be larger than
  $d$, and it can differ between $X$, $Y$, $Z$ and `"arbitrary"`.

For the pentagon code both are 2 in every basis: the code has $d = 2$, and any one
lost qubit still leaves a way to measure. The check below gives each qubit a transmission of 0 (lost) or 1 (there). Two losses can already defeat it:

```python
>>> pentagon.distance()
2
>>> import itertools
>>> def always_succeeds(decoder, losses):
...     """True if the decoder wins whichever `losses` qubits are lost."""
...     for lost in itertools.combinations(pentagon.qubits, losses):
...         eta = [0.0 if q in lost else 1.0 for q in pentagon.qubits]
...         if decoder.success_probability(eta) < 1:
...             return False
...     return True
...
>>> [always_succeeds(pauli, k) for k in (1, 2)]
[True, False]
>>> [always_succeeds(arbitrary, k) for k in (1, 2)]
[True, False]
```

The agreement is a feature of this small code, not a rule. Use the code distance
to compare codes, and the loss distance, or better the success probability
polynomial of [step 3](#step-3-loss-that-differs-per-qubit), to compare decoders.
A `loss_distance(basis)` method on the decoder is planned, so this check will not
need to be written by hand.

## Step 2: decode as qubits are measured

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

## Step 3: loss that differs per qubit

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

## Step 4: decode a lossy circuit shot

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

## Step 5: check a Pauli decoder against the state

The tests also run the decoder against the state by hand. They
build the progenitor register, measure the qubits it asks for in the bases it
chooses (skipping the ones the channel loses), and compare. After a successful
decoding the input vertex is in an eigenstate of $Z$ for logical $X$, $X$ for
logical $Z$ and $Y$ for logical $Y$, with the eigenvalue that `logical_outcome`
read off the outcomes. This catches wrong operators and wrong signs, which the
success probability alone would not.

## Notes and limits

- The arbitrary-basis decoder enumerates the $2^{n+1}$ elements of the register's
  stabilizer group, and a Pauli decoder the $2^{n-k}$ logical operators, so each
  extra qubit at least doubles the time and memory. The only hard limit is 63
  code qubits (qubit sets are 64-bit masks); in practice the cost stops you well
  before that. The decision tree is walked once and
  cached, so `success_probability` is a polynomial evaluation. For larger Pauli
  codes the register could answer the success question without enumerating
  anything: the input is in an eigenstate of the Pauli after measuring the
  measured qubits (the C++ `GraphRegister::measure` reports whether an outcome
  was determined).
- Strategies that factor into stabilizers on disjoint supports are skipped, as in
  LTdecode, and in the arbitrary basis ties between equally good strategies go to
  the last one in a fixed order. LTdecode's order depends on its dictionary
  insertion order, so on graphs with ties the success probability can differ
  slightly from LTdecode's.
- Only integer arithmetic is used for the tree and plain multiplication for the
  powers, and `sample` draws from a fixed generator, so results are the same on
  every machine.
