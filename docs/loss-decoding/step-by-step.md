# Decoding step by step

The decoder doesn't measure a fixed set of qubits: it decides the next one from
what it has seen. This page walks one decoding, lets each qubit lose photons
at its own rate, and separates the code distance from the loss distance.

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
>>> arbitrary = graphsim.LossDecoder(pentagon, "arbitrary", method="enumerate")
```

## Decode as qubits are measured

A {py:class}`LossDecoder.State <graphsim.LossDecoder.State>` holds what has
happened so far. {py:obj}`next_action(state) <graphsim.LossDecoder.next_action>`
says what to measure next, or `None` when the decoder is done, and
{py:obj}`apply(action, arrived) <graphsim.LossDecoder.State.apply>` gives the
state after it, with the qubit measured (`True`) or lost (`False`):

```python
>>> s = pauli.initial_state()
>>> pauli.next_action(s)
Action(qubit=1, basis='Z')
>>> s = s.apply(pauli.next_action(s), False)  # qubit 1 was lost
>>> s.lost, pauli.next_action(s)
([1], Action(qubit=2, basis='Y'))
```

{py:obj}`decode(outcomes) <graphsim.LossDecoder.decode>` follows the decoder
through a list of outcomes and returns the state it ends in:

```python
>>> s = pauli.decode([False, True, True])
>>> s.success, s.logical_operator(), pauli.next_action(s)
(True, '+IYYI', None)
>>> arbitrary.next_action(arbitrary.initial_state())  # the target comes first
Action(qubit=4, basis='arbitrary')
>>> arbitrary.decode([True, True, True]).strategy()
Strategy(target=4, pattern={1: 'Z', 3: 'Z'}, checks=('ZIII', 'ZIZI'))
```

For a Pauli, `logical_operator()` is the operator that was read out and
{py:obj}`logical_outcome(results) <graphsim.LossDecoder.State.logical_outcome>` turns the
outcome bits of the successful measurements into the value of the logical Pauli,
signs included. For an arbitrary basis, `strategy()` is the completed strategy
(signs and Pauli corrections are not tracked: the decoder decides what to
measure, not what to apply afterwards). {py:obj}`sample(transmission, seed=seed) <graphsim.LossDecoder.sample>`
runs a whole decoding in which each qubit arrives with the given probability.

The next action is a {py:class}`LossDecoder.Action <graphsim.LossDecoder.Action>`;
{py:obj}`instruction() <graphsim.LossDecoder.Action.instruction>` gives it as a
circuit instruction (`MX`, `MY` or `M`), or `None` for an arbitrary-basis target.
You don't have to follow the decoder: see
[Choosing the actions yourself](/loss-decoding/state.md).

## Loss that differs per qubit

Every action is on a different qubit, so each successful leaf of the decision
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
>>> aware = graphsim.LossDecoder(five, "Z", transmission=eta, method="enumerate")
>>> aware.policy
'ranked, least reliable first'
>>> round(graphsim.LossDecoder(five, "Z", method="enumerate").success_probability(eta), 4), round(aware.success_probability(), 4)
(0.6812, 0.8688)
```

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
>>> [graphsim.LossDecoder(pentagon, b, method="enumerate").loss_distance() for b in ("X", "Y", "Z", "arbitrary")]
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
>>> star.distance(), [graphsim.LossDecoder(star, b, method="enumerate").loss_distance() for b in "XYZ"]
(1, [4, 1, 1])

>>> five = graphsim.GraphCode.from_edges(
...     [(i, (i + 1) % 5) for i in range(5)] + [(5, i) for i in range(5)], input=5
... )
>>> five.distance(), [graphsim.LossDecoder(five, b, method="enumerate").loss_distance() for b in ("X", "Y", "Z", "arbitrary")]
(3, [2, 2, 2, 2])
```

`loss_distance` follows the decision tree along every path with at most $t$
losses, for $t = 0, 1, \ldots$, so it costs about $n^t$ decodings. That is cheap
when the answer is small, even for a large code with `method="greedy"`.
`max_losses` stops the search early: the call returns `None` once it knows the
decoder survives every pattern of that many losses.

## Where next

- [Choosing a method](/loss-decoding/methods.md): enumerate, greedy or optimal.
