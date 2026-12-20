# Comparing states with canonical forms

A stabilizer state has many descriptions as a graph plus vertex operators
(VOPs). Local complementation with compensating VOPs ({py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>`)
changes the graph without changing the state, and which description GraphSim
ends up storing depends on the order of the operations. So two registers can
hold the same state and look different.

{cite:t}`hu2022` (Section III) define a *canonical form*: one description
per state. GraphSim can rewrite any register into it, which makes states easy to compare, count
and draw.

The picture shows what is going on: one state, three graphs. The first is how
GraphSim stored it after the gates, the second is the same state after a local
complementation, and the third is the canonical form that both of them rewrite to.

![One four-qubit state drawn as the stored graph, a locally complemented graph and the canonical form](/images/canonical/same-state.png)

## Compare two registers

| Method | Returns |
| --- | --- |
| {py:obj}`reduced_form() <graphsim.GraphRegister.reduced_form>`, {py:obj}`canonical_form() <graphsim.GraphRegister.canonical_form>` | a new register in that form; the original is unchanged |
| {py:obj}`is_reduced() <graphsim.GraphRegister.is_reduced>`, {py:obj}`is_canonical() <graphsim.GraphRegister.is_canonical>` | whether the register is already in that form |
| {py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` | a hashable `(VOP names, sorted edges)` tuple of the canonical form |
| {py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>` | the stabilizer group in Stim's canonical form |
| {py:obj}`copy() <graphsim.GraphRegister.copy>` | an independent copy of the register |
| {py:obj}`lc_equivalent(other) <graphsim.GraphRegister.lc_equivalent>`, {py:obj}`lc_operation(other) <graphsim.GraphRegister.lc_operation>` | whether local Cliffords turn the state into `other`'s, and which ones (or `None`) |

A GHZ state, as GraphSim stores it after the gates, is reduced but not
canonical: qubit 1 has an $H$ and a lower neighbor, qubit 0.

```python
>>> import graphsim

>>> gr = graphsim.GraphRegister(3)
>>> gr.H(0)
>>> gr.CX(0, 1)
>>> gr.CX(0, 2)
>>> gr.vop_list()
['IA', 'YC', 'YC']
>>> gr.adjacency_list()
[{1, 2}, {0}, {0}]
>>> gr.is_reduced()
True
>>> gr.is_canonical()
False

>>> c = gr.canonical_form()
>>> c.vop_list()  # H on qubits 0 and 1
['YC', 'YC', 'IA']
>>> c.adjacency_list()  # their neighbor is higher
[{2}, {2}, {0, 1}]
>>> c.is_canonical()
True
```

## Count states

Registers reached by different routes have the same canonical form when they
hold the same state:

```python
>>> other = gr.copy()
>>> other.invert_neighborhood(0)  # another graph for the same state
>>> other.adjacency_list() == gr.adjacency_list()
False
>>> other.canonical_key() == gr.canonical_key()
True
```

{py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` is hashable, so it can count the final states over the
shots of a circuit:

```python
>>> from collections import Counter

>>> circuit = graphsim.Circuit("H 0\nCX 0 1 0 2\nMX 0")
>>> counts = Counter(
...     circuit.simulate_shot(seed=s).register.canonical_key() for s in range(100)
... )
>>> counts
Counter({(('IA', 'YC', 'IA'), ((1, 2),)): 52,
         (('ZA', 'YC', 'ZA'), ((1, 2),)): 48})
```

Measuring qubit 0 of the GHZ state in $X$ leaves it in $|+\rangle$ or
$|-\rangle$ (`IA` or `ZA`) and qubits 1 and 2 in a Bell pair; the two keys are
the two outcomes.

## Canonical stabilizers

{py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>` gives the stabilizer generators in a form that is
unique to the state. It puts them in reduced row echelon form, with the
columns in the order $X_0, Z_0, X_1, Z_1, \dots$, as Stim's
`TableauSimulator.canonical_stabilizers()` does, so the two give the same list
for the same state. The format is that of {py:obj}`stabilizer_list() <graphsim.GraphRegister.stabilizer_list>`: a sign, then
one of `I`, `X`, `Y`, `Z` per qubit (Stim writes `_` for `I`).

```python
>>> gr.stabilizer_list()  # depends on the graph
['+XXX', '+ZZI', '+ZIZ']
>>> gr.canonical_stabilizers()  # depends only on the state
['+XXX', '+ZIZ', '+IZZ']
```

To compare with Stim:

```python
>>> import stim

>>> sim = stim.TableauSimulator()
>>> sim.h(0)
>>> sim.cx(0, 1, 0, 2)
>>> [str(p).replace("_", "I") for p in sim.canonical_stabilizers()]
['+XXX', '+ZIZ', '+IZZ']
```

{py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` costs $O(n d^2)$ for maximum degree $d$, and
{py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>` $O(n^3)$, so prefer the key for large registers.

## Where next

- [LC classes](/states/lc-classes.md) are the states that local Cliffords connect.
- [Canonical forms in detail](/reference/canonical-forms.md) defines the forms and says how they are computed and tested.
