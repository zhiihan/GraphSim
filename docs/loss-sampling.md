# Sampling loss decoding

The exact numbers in the loss-decoding pages come from walking the decoder's
whole decision tree, which doubles in size with every code qubit. For a code
with dozens of qubits, sample instead. Run many shots, each of them one adaptive
decoding in which every attempted qubit is lost at random. The fraction that
succeeds estimates the success probability. With `method="register"` a shot
costs polynomial time, so this works up to the decoder's limit of 63 code
qubits.

One shot is a loop:

1. The decoder picks the next qubit and basis from what it has seen so far.
2. A coin with probability $\eta_q$ decides whether qubit $q$ is there.
3. If the logical measurement has succeeded, or can no longer succeed, the shot
   ends. Otherwise it goes back to step 1.

## Shots against the exact value

Start with the pentagon code, whose exact value is known:

```python
>>> import graphsim
>>> import math

>>> pentagon = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0)
>>> decoder = graphsim.LossDecoder(pentagon, "Z", method="register")
>>> eta = 0.8
>>> ok = decoder.sample_shots(eta, 100_000, seed=1)
>>> ok.shape, ok.dtype
((100000,), dtype('bool'))
>>> p = ok.mean()
>>> error = math.sqrt(p * (1 - p) / len(ok))
>>> exact = decoder.success_probability(eta)
>>> round(exact, 4), bool(abs(p - exact) < 4 * error)
(0.8704, True)
```

{py:obj}`sample_shots(transmission, shots, seed=...) <graphsim.LossDecoder.sample_shots>`
returns one bool per shot. The standard error of the estimate is
$\sqrt{p(1-p)/N}$, about $\pm 0.001$ for $10^5$ shots here. The transmission is
one float, or one per code qubit.

## A code too large to enumerate

A 60-qubit code has $2^{59}$ logical operators per Pauli, far too many to list.
The register method never lists them, and a shot takes well under a
millisecond:

```python
>>> n = 61
>>> edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + 7) % n) for i in range(0, n, 2)]
>>> big = graphsim.GraphCode.from_edges(edges, input=0)
>>> big.n
60
>>> z = graphsim.LossDecoder(big, "Z", method="register")
>>> rate = z.sample_shots(0.9, 2_000, seed=1).mean()
>>> bool(0.9 < rate <= 1.0)
True
```

To find a threshold, sweep the loss and compare the logical success rate with
$\eta$. Where the code does better than a bare qubit, the rate is above $\eta$.

## Reproducible batches

Shot $i$ of `sample_shots(..., seed=s)` uses its own seed,
{py:obj}`LossDecoder.shot_seed(s, i) <graphsim.LossDecoder.shot_seed>`. So a run
split into batches with `first_shot` gives exactly the same shots, on every
machine:

```python
>>> import numpy as np
>>> whole = decoder.sample_shots(eta, 300, seed=5)
>>> parts = [decoder.sample_shots(eta, 100, seed=5, first_shot=i) for i in (0, 100, 200)]
>>> bool(np.array_equal(whole, np.concatenate(parts)))
True
```

## With sinter

{py:mod}`graphsim_sinter` runs loss decoding as sinter tasks, so
`sinter.collect` or {py:func}`graphsim_sinter.adaptive_collect` can spread the
shots over worker processes, stop at a target number of errors and save the
stats. An *error* is a shot whose decoding failed, so sinter's error rate is the
logical loss rate.

- {py:func}`graphsim_sinter.loss_task` makes a task. Its circuit prepares the
  code's register and then applies `HERALDED_ERASE` to the code qubits, so the
  circuit carries the whole noise model. Its metadata records the input vertex.
- {py:class}`graphsim_sinter.LossSampler` is the `sinter.Sampler` that decodes
  such a task, for one basis and one method.
- {py:func}`graphsim_sinter.loss_decoders` names samplers for
  `custom_decoders`, for example `"graphsim+loss-register:Z"`.

One compiled sampler, run by hand:

```python
>>> import graphsim_sinter as gs
>>> task = gs.loss_task(pentagon, 0.2, json_metadata={"code": "pentagon"})
>>> task.json_metadata
{'input': 0, 'n': 4, 'loss': 0.2, 'code': 'pentagon'}
>>> stats = gs.LossSampler("Z", seed=1).compiled_sampler_for_task(task).sample(20_000)
>>> abs((1 - stats.errors / stats.shots) - 0.8704) < 0.01
True
```

A sweep with sinter. sinter starts worker processes, so run it from a script
with a main guard:

% skip: next

```python
import sinter
import graphsim
import graphsim_sinter as gs

def main():
    code = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0)
    tasks = [gs.loss_task(code, loss) for loss in (0.05, 0.1, 0.2, 0.3, 0.4)]
    stats = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["graphsim+loss-register:Z", "graphsim+loss-register:arbitrary"],
        custom_decoders=gs.loss_decoders(("Z", "arbitrary")),
        max_shots=100_000,
        max_errors=1_000,
    )
    for s in sorted(stats, key=lambda s: (s.decoder, s.json_metadata["loss"])):
        print(s.decoder, s.json_metadata["loss"], s.errors / s.shots)

if __name__ == "__main__":
    main()
```

Notes:

- `LossSampler` takes loss only. A task circuit with other noise is refused,
  because a failed shot would then mean something else.
- Leave `seed` as `None` under sinter, so every worker draws different shots.
  `adaptive_collect(seed=...)` gives each worker its own stream, as it does for
  {py:class}`~graphsim_sinter.GraphSimSampler`.
- `method="optimal"` and `"enumerate"` work too, for small codes. For them each
  shot is a lookup in a policy that is built once.
