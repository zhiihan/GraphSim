# Loading a code you already have

Any stabilizer state works as the register, VOPs included, so any stabilizer
code can be loaded: prepare the state in which each logical qubit is
Bell-paired with a reference qubit, with $H$ on the reference,
$(H \otimes E)|\Phi^+\rangle$, and mark the reference qubits as inputs. With Stim, that state comes straight from the
code's stabilizers and logical operators:

```python
>>> import graphsim
>>> import stim

>>> def register_for_code(stabilizers, logical_x, logical_z):
...     """(H ⊗ E)|Φ+> for a code: code qubits 0..n-1, references n..n+k-1."""
...     n, k = len(stim.PauliString(stabilizers[0])), len(logical_x)
...     gens = [stim.PauliString(s) + stim.PauliString(k) for s in stabilizers]
...     for i in range(k):
...         # Z on the reference goes with the logical X, and X with the logical
...         # Z, as for an input in |+> joined to the code qubits by CZs.
...         for logical, letter in ((logical_x[i], "Z"), (logical_z[i], "X")):
...             g = stim.PauliString(logical) + stim.PauliString(k)
...             g[n + i] = letter
...             gens.append(g)
...     circuit = stim.Tableau.from_stabilizers(gens).to_circuit()
...     reg = graphsim.Circuit(str(circuit)).simulate_shot(0).register
...     return reg, list(range(n, n + k))
...

>>> steane = ["XIXIXIX", "IXXIIXX", "IIIXXXX", "ZIZIZIZ", "IZZIIZZ", "IIIZZZZ"]
>>> reg, inputs = register_for_code(steane, ["XXXXXXX"], ["ZZZZZZZ"])
>>> code = graphsim.GraphCode(reg, inputs)
>>> code.n, code.k, code.distance()
(7, 1, 3)
>>> reg.adjacency_list()  # the graph GraphSim found for it
[{1, 3, 6}, {0, 4, 5}, {3, 6, 7}, {0, 2, 5}, {1, 6, 7}, {1, 3, 7}, {0, 2, 4}, {2, 4, 5}]
>>> reg.vop_list()  # and its VOPs
['IA', 'YC', 'IA', 'YC', 'IA', 'IA', 'YC', 'IA']
```

The register's graph and VOPs are then a graph-state form of the code, which
you can look at, simplify with local complementations, or put in canonical
form ({py:obj}`reg.canonical_form() <graphsim.GraphRegister.canonical_form>`) without changing the code.
