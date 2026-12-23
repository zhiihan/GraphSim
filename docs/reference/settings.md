# Settings

Library-wide settings. Each one sets the starting value for new objects, and
can still be changed on each object.

| Setting | Default | Python | JavaScript |
|---|---|---|---|
| Fast CZ | off | {py:func}`graphsim.set_default_fast_cphase(True) <graphsim.set_default_fast_cphase>` | `gs.set_default_fast_cphase(true)` |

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

**Speed.** In the [comparison with Stim](/states/simulation.md#comparing-with-stim),
it made circuits on sparse graphs about 2 times faster, and circuits on dense graphs
2 to 6 times faster, with the larger gains on larger registers.
