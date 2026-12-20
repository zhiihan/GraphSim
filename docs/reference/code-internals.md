# Graph code internals

How [GraphCode](/codes/graph-codes.md) reads a code off a register and finds its distance.

## How the code is read off the register

The register holds a stabilizer state on $n + k$ qubits. When the inputs are
maximally entangled with the code qubits, the state is

$$
|\psi\rangle = (H^{\otimes k}_\text{in} \otimes E)\,|\Phi^+\rangle^{\otimes k},
$$

where $|\Phi^+\rangle = (|00\rangle + |11\rangle)/\sqrt 2$ and $E$ is an
isometry that encodes $k$ qubits into the $n$ code qubits. The $H$ makes each
input look like a $|+\rangle$ joined to the code qubits by CZs: for a graph
state, $|\psi\rangle = (|{+}\rangle_\text{in}|0_L\rangle + |{-}\rangle_\text{in}|1_L\rangle)/\sqrt 2$
with $|0_L\rangle \propto (1 + Z_{N(\text{in})})|G\rangle$, as in Hwang and Heo.
Since $(P \otimes I)|\Phi^+\rangle = (I \otimes P^T)|\Phi^+\rangle$ and
$H X H = Z$, the stabilizer of $|\psi\rangle$ contains

- $I_\text{in} \otimes S$ for every stabilizer $S$ of the code, and
- $Z_i \otimes \bar X_i$ and $X_i \otimes \bar Z_i$, where
  $\bar X_i = E X_i E^\dagger$ and $\bar Z_i = E Z_i E^\dagger$ are the logical
  operators of logical qubit $i$.

{py:class}`GraphCode <graphsim.GraphCode>` row-reduces the stabilizer generators on the input columns (input
by input, $X$ before $Z$). The rows that are the identity on the inputs give
the $n - k$ stabilizers, which are then put in canonical (reduced row echelon)
form, qubit by qubit, $X$ before $Z$. Any element that is $Z_i$ (or $X_i$) on
input $i$ and the identity on the other inputs gives $\bar X_i$ (or
$\bar Z_i$) on the code qubits; they differ only by stabilizers. {py:class}`GraphCode <graphsim.GraphCode>`
picks the ones the graph gives: the register's generator for input $i$,
$U K_i U^\dagger$ ($U$ the VOPs), for $\bar Z_i$, and the lightest generator of
a code-qubit neighbor of input $i$ for $\bar X_i$. When a generator also acts
on other inputs (an edge between inputs) or acts on input $i$ with the wrong
Pauli (a VOP on the input), it is multiplied by the reduced rows to fix its
part on the inputs. With no VOPs and no edges between inputs, nothing needs
fixing, and $\bar Z_i = Z_{N(i)}$ exactly. Signs are kept throughout.

The inputs are maximally entangled with the code qubits exactly when the
input columns have full rank $2k$. Otherwise there is a stabilizer element on
the inputs alone, no isometry $E$ exists, and {py:class}`GraphCode <graphsim.GraphCode>` raises `ValueError`
naming that element.

Any stabilizer state can be loaded this way, VOPs included, so every
stabilizer code is a {py:class}`GraphCode <graphsim.GraphCode>` for some register: prepare
$(H \otimes E)|\Phi^+\rangle$ with a circuit and mark the reference qubits as
inputs. On a plain graph state (no VOPs) this is exactly Schlingemann and
Werner's graph code.

## How the distance is found

{py:obj}`code.distance() <graphsim.GraphCode.distance>` is the least weight of a logical operator that is not a
stabilizer: a Pauli on the code qubits that commutes with every stabilizer but
not with every logical operator. The search is exact. It uses whichever of two
methods is cheaper:

- by weight: try every Pauli of weight $1, 2, \dots$, which costs
  $\binom{n}{w} 3^w$ for weight $w$ and is fast when the distance is small, even
  for large $n$;
- by walking the group: step through all $2^{n+k}$ products of the
  stabilizers and logical operators in Gray-code order, which suits small
  codes of larger distance.

{py:obj}`distance(max_weight=w) <graphsim.GraphCode.distance>` stops after weight $w$ and returns `None` if every
logical operator is heavier. {py:obj}`min_weight_logical() <graphsim.GraphCode.min_weight_logical>` returns one logical
operator of least weight (with sign +).
