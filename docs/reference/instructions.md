# Supported instructions

{func}`graphsim.supported_gates` lists them. Anything else, including Stim
instructions GraphSim doesn't support yet, raises `ValueError`. So does a qubit index
or a `rec[-k]` lookback above 67,108,863 ($2^{26} - 1$); Stim's own limit is $2^{24} - 1$.

| Group | Instructions | Targets |
| --- | --- | --- |
| Single-qubit gates | `I X Y Z H S S_DAG SQRT_X SQRT_X_DAG SQRT_Y SQRT_Y_DAG H_XY H_YZ H_NXY H_NXZ H_NYZ C_XYZ C_ZYX C_NXYZ C_XNYZ C_XYNZ C_NZYX C_ZNYX C_ZYNX` | qubits |
| Two-qubit gates | `CX CY CZ SWAP` | pairs of qubits; `rec[-k]` as a control for classical feedback |
| Measurement | `M MX MY`, measure-and-reset `MR MRX MRY` | qubits, `!` allowed |
| Reset | `R RX RY` | qubits |
| Pauli products | `MXX MYY MZZ` (pairs), `MPP` (any product) | qubits or `X0*Y1*Z2`, `!` allowed |
| Pauli noise | `X_ERROR Y_ERROR Z_ERROR DEPOLARIZE1 PAULI_CHANNEL_1` | qubits |
| Two-qubit noise | `DEPOLARIZE2 PAULI_CHANNEL_2` | pairs of qubits |
| Correlated noise | `E` (`CORRELATED_ERROR`), `ELSE_CORRELATED_ERROR` | Paulis, e.g. `X0 Z1` |
| Heralded noise | `HERALDED_ERASE HERALDED_PAULI_CHANNEL_1` | qubits |
| Annotations | `DETECTOR OBSERVABLE_INCLUDE QUBIT_COORDS SHIFT_COORDS TICK` | `rec[-k]` |
| Blocks | `REPEAT n { ... }` | |

Arguments follow Stim:

- `M(p)`, `MX(p)`, `MR(p)`, `MXX(p)`, `MPP(p)`: flip the recorded result with
  probability $p$. The state is not affected.
- `X_ERROR(p)`: apply $X$ with probability $p$. Likewise for `Y_ERROR` and
  `Z_ERROR`.
- `DEPOLARIZE1(p)`: apply $X$, $Y$ or $Z$, each with probability $p/3$.
- `PAULI_CHANNEL_1(px, py, pz)`: apply $X$, $Y$ or $Z$ with probabilities
  $p_x$, $p_y$ and $p_z$.
- `DEPOLARIZE2(p)`: apply each of the 15 non-identity two-qubit Paulis with
  probability $p/15$.
- `PAULI_CHANNEL_2(pix, piy, piz, pxi, pxx, ..., pzz)`: 15 probabilities, in
  the order $IX$, $IY$, $IZ$, $XI$, $XX$, $XY$, $XZ$, $YI$, $YX$, $YY$, $YZ$,
  $ZI$, $ZX$, $ZY$, $ZZ$.
- `E(p) X0 Z1`: apply the whole product with probability $p$.
  `ELSE_CORRELATED_ERROR(q) ...` right after it applies its product with
  probability $q$, but only if no earlier error in the chain fired.
- `HERALDED_ERASE(p)`: with probability $p$, the qubit is lost: it becomes
  fully mixed. Either way, record a herald bit saying whether it happened.
  See {ref}`photon-loss` for how GraphSim carries this out.
- `HERALDED_PAULI_CHANNEL_1(pi, px, py, pz)`: the herald fires with
  probability $p_i + p_x + p_y + p_z$, and then applies $I$, $X$, $Y$ or $Z$
  according to those probabilities. The herald bit is recorded.
- `DETECTOR(x, y, t)`, `QUBIT_COORDS(x, y)`, `SHIFT_COORDS(...)`: the
  coordinates are kept and printed. They don't affect the simulation.
- `OBSERVABLE_INCLUDE(k)`: add the targets' parity to logical observable $k$.
- `CX rec[-k] q`, `CY rec[-k] q`, `CZ rec[-k] q`: classical feedback, as in
  Stim. Apply $X$, $Y$ or $Z$ to qubit $q$ if the recorded result is 1. The
  record target must be the control (first of the pair), except for `CZ`,
  where either side can be. `SWAP` takes no record targets.

Every herald bit takes a place in the measurement record, so `rec[-k]` and
{py:obj}`num_measurements <graphsim.Circuit.num_measurements>` count them, as in Stim.

Two restrictions go beyond Stim's:

- An `MPP` product may not repeat a qubit (`X0*Z0` is rejected).
- `ELSE_CORRELATED_ERROR` must directly follow `E` or another
  `ELSE_CORRELATED_ERROR`.
