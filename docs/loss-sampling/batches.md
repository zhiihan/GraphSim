# Reproducible batches and sinter

Large sampling runs are worth repeating exactly, and spreading across cores.

```python
>>> import graphsim

>>> pentagon = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0)
>>> decoder = graphsim.LossDecoder(pentagon, "Z", method="register")
>>> eta = 0.8
```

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
