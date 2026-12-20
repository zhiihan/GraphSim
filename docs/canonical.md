# Tutorial: comparing states with canonical forms

A stabilizer state has many descriptions as a graph plus vertex operators
(VOPs). Local complementation with compensating VOPs ({py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>`)
changes the graph without changing the state, and which description GraphSim
ends up storing depends on the order of the operations. So two registers can
hold the same state and look different.

{cite:t}`hu2022` (Section III) define a *canonical form*: one description
per state. GraphSim can rewrite any register into it, which makes states easy to compare, count
and draw.

:::{admonition} In this tutorial
:class: note
1. [Compare two registers](#step-1-compare-two-registers) that hold the same state.
2. [Count the states](#step-2-count-states) a circuit produces.
3. Read the [canonical stabilizers](#step-3-canonical-stabilizers) and test [local Clifford equivalence](#step-4-local-clifford-equivalence).

After that, the page defines the forms and explains how they are computed and tested.
:::

The picture shows what is going on: one state, three graphs. The first is how
GraphSim stored it after the gates, the second is the same state after a local
complementation, and the third is the canonical form that both of them rewrite to.

![One four-qubit state drawn as the stored graph, a locally complemented graph and the canonical form](images/canonical/same-state.png)

## Step 1: compare two registers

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

## Step 2: count states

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

## Step 3: canonical stabilizers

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

## Step 4: local Clifford equivalence

Two states can differ and still be related by local Cliffords, one per
qubit. {py:obj}`lc_equivalent() <graphsim.GraphRegister.lc_equivalent>` decides that, and
{py:obj}`lc_operation() <graphsim.GraphRegister.lc_operation>` returns the operations: applying
`VOP(v, ops[v])` to every qubit gives the other state, up to global phase. A
star and a triangle are equivalent (local complementation at the center turns
one into the other); a single edge with an isolated qubit is not:

```python
>>> def graph(n, edges):
...     reg = graphsim.GraphRegister(n)
...     for v in range(n):
...         reg.H(v)
...     for a, b in edges:
...         reg.CZ(a, b)
...     return reg
>>> star = graph(3, [(0, 1), (0, 2)])
>>> triangle = graph(3, [(0, 1), (0, 2), (1, 2)])
>>> star.lc_equivalent(triangle)
True
>>> [op.get_name() for op in star.lc_operation(triangle)]
['XD', 'IE', 'IE']
>>> star.lc_equivalent(graph(3, [(1, 2)]))
False
```

The test is Bouchet's, as written for graph states by Van den Nest, Dehaene and
De Moor ([Phys. Rev. A 70, 034302](https://arxiv.org/abs/quant-ph/0405023)): a
linear system over GF(2) in the $4n$ entries of the local Clifford, solved per
connected component, then a check of at most $O(n^2)$ candidate solutions. It
costs $O(n^4)$, about a millisecond at 40 qubits. Qubit labels are kept:
graphs that are equivalent only after relabelling the qubits (isomorphism) are
not recognized. `canonical_key()` cannot do this, since it identifies the
exact state.

## JavaScript

The WebAssembly module has the same methods except `canonical_key()`,
`lc_equivalent()` and `lc_operation()`. To
compare states there, compare `vop_list()` and `adjacency_list()` of the
canonical forms, or `canonical_stabilizers()`. `reduced_form()` and
`canonical_form()` return new registers to `delete()`.

```js
const c = gr.canonical_form();
JSON.stringify([c.vop_list(), c.adjacency_list()]);
c.delete();
```

## Reference: the forms

Write the state as $(C_0 \otimes C_1 \otimes \dots \otimes C_{n-1})|G\rangle$, with $C_i$ the VOP of qubit $i$.

**Reduced form** (Definition III.1). Every VOP is $C_i = c_i z_i$, where $z_i$
acts first, and:

- $c_i$ is $I$, $S$ or $H$, and $z_i$ is $I$ or $Z$;
- no edge joins two qubits whose $c$ is $H$.

So only six VOPs appear. In GraphSim's names:

| $c$ \ $z$ | $I$ | $Z$ |
| --- | --- | --- |
| $I$ | `IA` | `ZA` |
| $S$ | `YB` | `XB` |
| $H$ | `YC` | `XC` |

A state can have several reduced forms.

**Canonical form** (Definition III.2). Reduced form, and every neighbor of a
qubit whose $c$ is $H$ has a higher index.

The canonical form is unique (Theorem III.4): two registers hold the same
state, up to global phase, if and only if their canonical forms have the same
edges and the same VOPs. The number of $H$'s is also fixed by the state: a
state with $k$ $H$'s in reduced form has $2^{n-k}$ nonzero amplitudes in the
computational basis (Lemma III.3).

### Relation to stabilizer graphs

A reduced form is the same thing as a stabilizer graph of
{cite:t}`elliott2008`, restricted so that no hollow node has a loop and no
two hollow nodes share an edge. A stabilizer graph stands for $|+\rangle$ on
every qubit, CZ on every edge, then $Z$ (a minus sign), $S$ (a loop) and $H$
(a hollow node) on each qubit, in that order. That is the order of
$C_i = c_i z_i$, so the translation is one to one:

| Reduced form | Stabilizer graph |
| --- | --- |
| $c_i = H$ | hollow node |
| $c_i = S$ | loop |
| $z_i = Z$ | minus sign |
| no edge between two $H$'s | no edge between two hollow nodes |

Elliott, Eastin and Caves show that every stabilizer state has such a graph,
and Hu and Khesin take the reduced form from them, together with the rule
that removes an edge between two $H$'s (their Theorem III.11). What Hu and
Khesin add is the canonical form. Elliott, Eastin and Caves allow many graphs
for one state and give a test of whether two of them are equal; the index
condition above picks exactly one. So every canonical form is a stabilizer
graph, but most stabilizer graphs are not canonical.

## Reference: how they are computed

The rewrites only use {py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>` (local complementation with
compensating VOPs) and pivots, which are three of them: $x, y, x$ on an edge
$(x, y)$. GraphSim's own VOP tables keep track of every change, so the state is
exact at each step.

It is easiest to follow the VOPs up to Pauli operators. The 24 VOPs fall into
6 classes, $C$ times a Pauli, named $I$, $S$, $H$, $SH$, $HS$ and $HSH$. Up to
Paulis:

- {py:obj}`invert_neighborhood(v) <graphsim.GraphRegister.invert_neighborhood>` multiplies $v$'s VOP by $HSH$, and each neighbor's
  by $S$;
- a pivot on $(x, y)$ multiplies the VOPs of $x$ and $y$ by $H$, and leaves
  the rest.

{py:obj}`reduced_form() <graphsim.GraphRegister.reduced_form>` runs three steps. Each has a count that drops every time, so
each ends:

1. **$HS$ and $HSH$.** Invert about the qubit: $HS$ becomes $S$ and $HSH$
   becomes $I$. The neighbors gain an $S$, which keeps $I$ and $S$ within
   $\{I, S\}$ and keeps everything else out of it. So $\{I, S\}$ gains a qubit
   each time.
2. **$SH$.** If the qubit has a neighbor in $H$ or $SH$, pivot with the lowest
   one: the qubit becomes $S$ and the neighbor $I$ or $S$. Otherwise invert
   about the qubit: it becomes $H$, and its neighbors, all in $\{I, S\}$, stay
   there. Either way there is one $SH$ fewer.
3. **$H$ next to $H$.** Pivot on the edge: both become $I$.

{py:obj}`canonical_form() <graphsim.GraphRegister.canonical_form>` adds a step before the last one below. While some qubit $x$
with an $H$ has a neighbor below it, take the lowest such neighbor $y$. It is
$I$ or $S$, since the form is reduced. If it is $S$, invert about $x$ first:
$x$ becomes $SH$, $y$ becomes $I$, and $x$'s other neighbors stay in
$\{I, S\}$. Then pivot on $(x, y)$: the $H$ moves from $x$ to $y$, and $x$
becomes $I$ or $S$. The sum of the indices of the $H$ qubits drops each time.
The number of $H$'s is fixed by the state, so no edge between two $H$'s can
appear, and the form stays reduced.

Last, the Paulis left over are moved into $Z$'s. Each VOP is now $cP$ for a
Pauli $P = X^a Z^b$. On a graph state $X_v |G\rangle = Z_{N(v)} |G\rangle$, and
Paulis commute up to a global phase, so qubit $v$ gets $z = Z^{b + m}$, where
$m$ is the number of neighbors with an $X$.

Each rewrite toggles $O(d^2)$ edges for a maximum degree $d$, and the total is
$O(n d^2)$, as in the paper. Which qubit to rewrite is always chosen by index, so
the result is the same on every platform.

The paper also gives faster update rules for CZ gates (Section IV). GraphSim
does not use them; its gates work as before.

## Reference: how they are tested

`tests/test_canonical_form.py` runs the forms against
[Stim](https://github.com/quantumlib/Stim). Random circuits are drawn with
[Hypothesis](https://hypothesis.readthedocs.io/): single-qubit Cliffords, CZ,
CX, {py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>` and $X$, $Y$ and $Z$ measurements, run in GraphSim and in a
Stim `TableauSimulator` side by side, as in `tests/test_compare_stim.py`.

| Test | Checks |
| --- | --- |
| `test_forms_keep_the_state` | On random circuits of up to 12 qubits, {py:obj}`reduced_form() <graphsim.GraphRegister.reduced_form>` and {py:obj}`canonical_form() <graphsim.GraphRegister.canonical_form>` are in their forms and hold Stim's state, and {py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>` equals Stim's exactly |
| `test_forms_keep_the_state_large` | The same on 30 to 60 qubits and 500 to 1500 operations |
| `test_canonical_form_is_unique` | Random {py:obj}`invert_neighborhood <graphsim.GraphRegister.invert_neighborhood>` rewrites (same state, other graph) give the same canonical form |
| `test_copies_and_idempotent` | {py:obj}`reduced_form() <graphsim.GraphRegister.reduced_form>` and {py:obj}`canonical_form() <graphsim.GraphRegister.canonical_form>` keep the state, and a canonical register stays the same |
| `test_all_small_states` | Builds every stabilizer state on 1, 2 and 3 qubits (6, 60 and 1080): every canonical form is different, and every {py:obj}`canonical_stabilizers() <graphsim.GraphRegister.canonical_stabilizers>` matches Stim |
| `test_paper_figure_1` | The canonical state in Fig. 1 of the paper is recognised, and recovered from a rewritten graph |
| `test_reduced_vop_names` | The six reduced VOPs are `IA`, `ZA`, `YB`, `XB`, `YC`, `XC` |
| `test_large_register` | 2000 qubits finish quickly and keep their key |
| `test_histogram_of_shots` | Counting {py:obj}`simulate_shot <graphsim.Circuit.simulate_shot>` registers by {py:obj}`canonical_key() <graphsim.GraphRegister.canonical_key>` |
| `test_empty_register` | A register with no qubits |

Run them with:

```
uv run pytest tests/test_canonical_form.py
```

`wasm/test.mjs` checks the same for the WebAssembly build: the forms keep the
canonical stabilizers, and random rewrites give the same canonical form.
