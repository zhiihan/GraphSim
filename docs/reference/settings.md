# Settings

Library-wide settings. Fast CZ sets the starting value for new registers, and can
still be changed on each one. The text form applies to every register at once.

| Setting | Default | Python | JavaScript |
|---|---|---|---|
| Fast CZ | off | {py:func}`graphsim.set_default_fast_cphase(True) <graphsim.set_default_fast_cphase>` | `gs.set_default_fast_cphase(true)` |
| Text form | `"vop"` | {py:func}`graphsim.set_repr_mode("stabilizer") <graphsim.set_repr_mode>` or `"zx"` | none |

## Fast CZ (`fast_cphase`)

Uses the CZ update rules of {cite:t}`hu2022` (Section IV, Table I),
instead of always using the original GraphSim algorithm.

```python
>>> import graphsim

>>> graphsim.set_default_fast_cphase(True)  # every new register, Circuit shots too
>>> graphsim.default_fast_cphase()
True

>>> gr = graphsim.GraphRegister(100)
>>> gr.fast_cphase
True
>>> gr.fast_cphase = False                   # or change one register
```

```js
gs.set_default_fast_cphase(true);
const gr = new gs.GraphRegister(100);
gr.fast_cphase;                          // true
gr.fast_cphase = false;
```

**What it does.** A CZ conjugates $Z$ through each operand's vertex operator
(VOP). When one operand's VOP maps $Z$ to $\pm Z$, the rules only toggle edges
at that operand, in $O(d)$ for $d$ the operands' degree. The original algorithm
needs local complementations there, each $O(d^2)$. When both VOPs map $Z$ to
$X$ or $Y$, any method that toggles edges needs $\Omega(d^2)$ toggles in the
worst case (Theorem IV.2 of the paper), so
{py:obj}`CZ <graphsim.GraphRegister.CZ>` uses the original algorithm.

**What changes.** The state is the same either way, but the graph and VOPs
can differ. Code that reads the graph ({py:obj}`adjacency_list <graphsim.GraphRegister.adjacency_list>`, {py:obj}`vop_list <graphsim.GraphRegister.vop_list>`, the
graphsim-wasm drawing) or edits it ({py:obj}`toggle_edge <graphsim.GraphRegister.toggle_edge>`, {py:obj}`local_complement <graphsim.GraphRegister.local_complement>`)
can see a different result. That is why it is off by default.

**Which objects it reaches.**

- The library-wide setting applies to every {py:class}`GraphRegister <graphsim.GraphRegister>` created after the
  call, including the registers {py:obj}`Circuit.simulate_shot <graphsim.Circuit.simulate_shot>` and the compiled
  samplers simulate on.
- Registers that already exist keep their own setting.
- Copies, merged registers ({py:obj}`merge <graphsim.GraphRegister.merge>`, `+`) and registers grown by a gate past
  their end keep the setting of the register they came from.

**Speed.** In the [comparison with Stim](/states/comparing-with-stim.md),
it made circuits up to 3.5 times faster, with the largest gains on large, dense graphs.

## Text form (`repr_mode`)

Chooses what Python shows when it prints a {py:class}`GraphRegister <graphsim.GraphRegister>`:
the stored graph with its vertex operators (`"vop"`, the default), the
[stabilizer graph](/reference/canonical-forms.md#relation-to-stabilizer-graphs)
(`"stabilizer"`), or that graph as a ZX diagram (`"zx"`). These are the three
modes of {py:func}`graphsim.draw <graphsim.draw>`.

```python
>>> gr = graphsim.GraphRegister(3)
>>> gr.H(0)
>>> gr.CX(0, 1)
>>> gr.CX(0, 2)
>>> gr.Z(0)
>>> gr
<GraphRegister>
Adjacency List:
Vertex 0: VOp ZA, neighbors 1 2
Vertex 1: VOp YC, neighbors 0
Vertex 2: VOp YC, neighbors 0

>>> graphsim.set_repr_mode("stabilizer")
>>> graphsim.repr_mode()
'stabilizer'
>>> gr
<GraphRegister>
Stabilizer Graph:
Vertex 0: solid, minus, neighbors 1 2
Vertex 1: hollow, neighbors 0
Vertex 2: hollow, neighbors 0
```

Each vertex is `solid` or `hollow` ($H$), with a `loop` for $S$ and a `minus`
for $Z$. In `"zx"` mode the same graph is a ZX diagram: a solid node is a green $Z$
spider, a hollow one a red $X$ spider, and the loop ($\pi/2$) and minus sign ($\pi$)
add up to a phase:

```python
>>> graphsim.set_repr_mode("zx")
>>> gr
<GraphRegister>
ZX Diagram:
Vertex 0: green Z, phase pi, neighbors 1 2
Vertex 1: red X, phase 0, neighbors 0
Vertex 2: red X, phase 0, neighbors 0
```

Edges between two spiders of the same kind are Hadamard edges. Edges between a
$Z$ and an $X$ spider are plain wires.

The setting reaches registers that already exist, and changes only the
text, not the state or the stored graph.

{py:obj}`vop_graph() <graphsim.GraphRegister.vop_graph>`,
{py:obj}`stabilizer_graph() <graphsim.GraphRegister.stabilizer_graph>` and
{py:obj}`zx_graph() <graphsim.GraphRegister.zx_graph>` always show
their own form, whatever the setting:

```python
>>> gr.vop_graph()
<GraphRegister>
Adjacency List:
Vertex 0: VOp ZA, neighbors 1 2
Vertex 1: VOp YC, neighbors 0
Vertex 2: VOp YC, neighbors 0
>>> gr.stabilizer_graph().negative  # the parts are attributes too
[True, False, False]
>>> gr.zx_graph().phases  # in units of pi/2
[2, 0, 0]
```

If a vertex operator has no such drawing, the stabilizer graph is another graph
for the same state, found by local complementations on a copy, so its edges can
differ from {py:obj}`adjacency_list() <graphsim.GraphRegister.adjacency_list>`.
