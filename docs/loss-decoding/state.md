# Choosing the attempts yourself

{py:obj}`decode(outcomes) <graphsim.LossDecoder.decode>` replays the decoder's
own choices. A {py:class}`LossDecoder.State <graphsim.LossDecoder.State>` lets
the caller choose instead: it holds which code qubits are lost and which are
measured in which basis, and each step returns a new State, so a decoding can
be copied and branched from any point. This is what a search, a rollout or a
learning agent needs.

```python
>>> import graphsim

>>> reg = graphsim.GraphRegister(5)
>>> for v in range(5):
...     reg.H(v)
...
>>> for v in range(5):
...     reg.CZ(v, (v + 1) % 5)
...
>>> pentagon = graphsim.GraphCode(reg, inputs=[0])  # code qubits 1, 2, 3, 4
>>> decoder = graphsim.LossDecoder(pentagon, "Z", method="greedy")
>>> s = decoder.initial_state()
```

Arrays and masks are indexed by position in `code.qubits`; attempts name the
vertex.

## Attempts worth making

{py:obj}`actions() <graphsim.LossDecoder.State.actions>` lists the attempts
after which, if the qubit arrives, some logical operator can still be
completed; {py:obj}`action_mask() <graphsim.LossDecoder.State.action_mask>` is
the same as a boolean array of shape (n, 4), columns X, Y, Z and arbitrary.
Both come from the GF(2) check the greedy method uses, so they are exact for a
Pauli and cost polynomial time.

```python
>>> s = s.measure(1, "Z", arrived=False)  # qubit 1 was lost
>>> s = s.measure(2, "Y")
>>> s.status()  # 0 not attempted, 1 lost, 2 X, 3 Y, 4 Z, 5 arbitrary
array([1, 3, 0, 0], dtype=uint8)
>>> s.possible(), s.success(), s.terminal()
(True, False, False)
>>> s.actions()  # only +IYYI is left: qubit 3 must be Y, qubit 4 is free
[Attempt(qubit=3, basis='Y'), Attempt(qubit=4, basis='X'), Attempt(qubit=4, basis='Y'), Attempt(qubit=4, basis='Z')]
```

A lost qubit is the same whatever basis was tried. For the arbitrary basis,
{py:obj}`possible() <graphsim.LossDecoder.State.possible>` and the mask are a
linear relaxation: `False` means no strategy is left, `True` that one may be.

## Built-in policies

{py:obj}`policy_action() <graphsim.LossDecoder.State.policy_action>` says what
a built-in policy would attempt next: the decoder's own, or `"greedy"`,
`"optimal"` (with a transmission) or `"enumerate"`, by name. Following the
decoder's own from {py:obj}`initial_state() <graphsim.LossDecoder.initial_state>`
is exactly the decoding `decode` replays; `decode`, `sample`, `sample_shots`
and `run` all go through the same steps.

```python
>>> s = decoder.initial_state()
>>> a = s.policy_action()
>>> a
Attempt(qubit=1, basis='Z')
>>> decoder.decode([]).next == a
True
>>> while (a := s.policy_action()) is not None:
...     s = s.apply(a, a.qubit != 1)  # every qubit but 1 arrives
...
>>> s.success(), s.logical_operator(), s.lost
(True, '+IYYI', [1])
```

A policy remembers the operator or strategy it is working on. It carries on
with it when the next step is the attempt `policy_action` returned; after any
other attempt it starts again from the state, so an agent can hand over to a
built-in policy at any point.

## Rounds

A round is a batch of attempts decided together from the outcomes before it.
{py:obj}`measure <graphsim.LossDecoder.State.measure>` and
{py:obj}`apply <graphsim.LossDecoder.State.apply>` make one attempt, a round
of its own; {py:obj}`step_round <graphsim.LossDecoder.State.step_round>` makes
several:

```python
>>> s = decoder.initial_state().step_round([(2, "Y", True), (3, "Y", True)])
>>> s.round, [(a.qubit, arrived, r) for a, arrived, r in s.history]
(1, [(2, True, 0), (3, True, 0)])
>>> s.success()
True
```

Loss does not depend on the round yet; the counter is there for a storage-loss
model in which a qubit that waits longer is more likely lost.

## For memo tables and learning

{py:obj}`key() <graphsim.LossDecoder.State.key>` is the state as four bit
masks (lost, arbitrary, and the X and Z parts of the Pauli measurements):
equal keys mean equal states, whatever the order of the attempts.
{py:obj}`observation() <graphsim.LossDecoder.State.observation>` gives numpy
arrays for a learning agent: the status of each qubit, the action mask, the
code's adjacency matrix, which code qubits neighbor the input, and the round.

```python
>>> obs = decoder.initial_state().measure(1, "Z").observation()
>>> sorted(obs)
['action_mask', 'adjacency', 'input_adjacency', 'round', 'status']
>>> obs["input_adjacency"]  # qubits 1 and 4 neighbor the input
array([1, 0, 0, 1], dtype=uint8)
```
