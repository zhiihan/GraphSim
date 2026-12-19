# Graph codes

`graphsim.GraphCode` turns a register into a quantum error-correcting code.
Mark $k$ of its $n + k$ vertices as *inputs*; the other $n$ are the *code
qubits*. This is the construction of Schlingemann and Werner
([quant-ph/0012111](https://arxiv.org/abs/quant-ph/0012111)): a graph with
input vertices defines an $[[n, k]]$ code.

```python
import graphsim

# The [[5,1,3]] code: a 5-cycle, and an input vertex joined to every vertex.
reg = graphsim.GraphRegister(6)
for v in range(6):
    reg.H(v)  # |+>
for i in range(5):
    reg.CZ(i, (i + 1) % 5)
    reg.CZ(5, i)

code = graphsim.GraphCode(reg, inputs=[5])
code.n, code.k          # (5, 1)
code.qubits             # [0, 1, 2, 3, 4]
code.stabilizers()      # ['+XIXZZ', '+ZIZYY', '+IXZZX', '+IZYYZ']
code.logical_x()        # ['-IIYZY']
code.logical_z()        # ['+IIZXZ']
code.distance()         # 3
code.min_weight_logical()  # '+IZIXX'
print(code.encoder_circuit())
```

Pauli strings are over the code qubits, in the order of `code.qubits`, with a
sign, like `GraphRegister.stabilizer_list()`. `GraphCode` copies the register,
so changing the register afterwards doesn't change the code.

## How the code is read off the register

The register holds a stabilizer state on $n + k$ qubits. When the inputs are
maximally entangled with the code qubits, the state is

$$
|\psi\rangle = (I_\text{in} \otimes E)\,|\Phi^+\rangle^{\otimes k},
$$

where $|\Phi^+\rangle = (|00\rangle + |11\rangle)/\sqrt 2$ and $E$ is an
isometry that encodes $k$ qubits into the $n$ code qubits. Since
$(P \otimes I)|\Phi^+\rangle = (I \otimes P^T)|\Phi^+\rangle$, the
stabilizer of $|\psi\rangle$ contains

- $I_\text{in} \otimes S$ for every stabilizer $S$ of the code, and
- $X_i \otimes \bar X_i$ and $Z_i \otimes \bar Z_i$, where
  $\bar X_i = E X_i E^\dagger$ and $\bar Z_i = E Z_i E^\dagger$ are the logical
  operators of logical qubit $i$.

`GraphCode` row-reduces the stabilizer generators on the input columns (input
by input, $X$ before $Z$). The rows that are the identity on the inputs give
the $n - k$ stabilizers, which are then put in canonical (reduced row echelon)
form, qubit by qubit, $X$ before $Z$. The row that is $X_i$ (or $Z_i$) on input
$i$ and the identity on the other inputs gives $\bar X_i$ (or $\bar Z_i$),
reduced by the stabilizers' pivots so that it doesn't depend on which graph
represents the state. Signs are kept throughout.

The inputs are maximally entangled with the code qubits exactly when the
input columns have full rank $2k$. Otherwise there is a stabilizer element on
the inputs alone, no isometry $E$ exists, and `GraphCode` raises `ValueError`
naming that element.

Any stabilizer state can be loaded this way, VOPs included, so every
stabilizer code is a `GraphCode` for some register: prepare
$(I \otimes E)|\Phi^+\rangle$ with a circuit and mark the reference qubits as
inputs. On a plain graph state (no VOPs) this is exactly Schlingemann and
Werner's graph code.

## Distance

`code.distance()` is the least weight of a logical operator that is not a
stabilizer: a Pauli on the code qubits that commutes with every stabilizer but
not with every logical operator. The search is exact. It uses whichever of two
methods is cheaper:

- by weight: try every Pauli of weight $1, 2, \dots$, which costs
  $\binom{n}{w} 3^w$ for weight $w$ and is fast when the distance is small, even
  for large $n$;
- by walking the group: step through all $2^{n+k}$ products of the
  stabilizers and logical operators in Gray-code order, which suits small
  codes of larger distance.

`distance(max_weight=w)` stops after weight $w$ and returns `None` if every
logical operator is heavier. `min_weight_logical()` returns one logical
operator of least weight (with sign +).

## Encoder circuit

`code.encoder_circuit()` returns a `graphsim.Circuit` (valid Stim) that
encodes $k$ qubits with the graph, as in measurement-based quantum computing:

1. Logical qubit $i$ starts on qubit `inputs[i]`. If that vertex has a VOP
   $U$, apply $U^T$ to it.
2. Reset the code qubits to $|+\rangle$ (`RX`).
3. Apply `CZ` along every edge of the graph.
4. Measure the inputs in $X$ (`MX`).
5. Outcome 1 on input $i$ applied $Z_i$ to the logical state before
   encoding, which is the logical $Z$ of the bare graph afterwards. Undo it
   with classical feedback (`CZ rec[-k] q`, `CX rec[-k] q`, `CY rec[-k] q`).
6. Apply the code qubits' VOPs.

Afterwards the code qubits hold $E|\phi\rangle$: $X_i$ and $Z_i$ of the input
state have become `logical_x()[i]` and `logical_z()[i]`, signs included. The
tests check this in both Stim and GraphSim by encoding halves of Bell pairs.
