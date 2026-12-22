# Decoding with sinter

[Sinter](https://pypi.org/project/sinter/), Stim's tool for collecting
logical error rates, samples with Stim by default.
{py:mod}`graphsim.circuit` samples with GraphSim instead and decodes with any
sinter decoder. It is installed with graphsim, together with sinter, Stim and rich.
The `extra` extra adds pymatching, sinter's usual decoder (and matplotlib, for `graphsim.draw`):

```bash
pip install "graphstatesim[extra]"
```

`graphsim.circuit` is the Stim-style QEC side of GraphSim<!-- hidden:  (the adaptive
loss and fusion decoders are at the top level) -->. Importing it loads sinter;
`import graphsim` alone does not. It has three pieces:

- `SinterAdapter(decoder)` is a `sinter.Sampler`. It draws bit-packed
  detection events with {meth}`~graphsim.Circuit.compile_detector_sampler`
  and hands them to the decoder, which sees only the detector error model
  (built by Stim from the same circuit) and the detection events, as with
  sinter's own sampler. The decoder is any name in
  `sinter.BUILT_IN_DECODERS` (`"pymatching"`, `"fusion_blossom"`, ...) or
  your own `sinter.Decoder`.
- `sinter_decoders(["pymatching", "fusion_blossom"])` names those samplers
  `"graphsim+pymatching"` and so on, for `sinter.collect` and sinter's command
  line (`--custom_decoders_module_function graphsim.circuit:sinter_decoders`).
- `collect(tasks, decoders=[...])` is a drop-in alternative to
  `sinter.collect` with progress bars, described below.

Postselection, discards, sinter's custom counts and decoders that only
implement `decode_via_files` all work.

```python
>>> import sinter
>>> import stim
>>> from graphsim.circuit import SinterAdapter, sinter_decoders

>>> circuit = stim.Circuit.generated(
...     "surface_code:rotated_memory_x",
...     distance=3,
...     rounds=3,
...     after_clifford_depolarization=0.005,
... )
>>> task = sinter.Task(circuit=circuit, json_metadata={"d": 3})
>>> stats = SinterAdapter("pymatching").compiled_sampler_for_task(task).sample(10_000)
>>> stats.shots
10000
>>> 0 < stats.errors < 1000
True

>>> stats = sinter.collect(
...     num_workers=2,
...     tasks=[task],
...     decoders=["graphsim+pymatching"],
...     custom_decoders=sinter_decoders(["pymatching"]),
...     max_shots=10_000,
... )
>>> stats[0].decoder
'graphsim+pymatching'
```

A decoder of your own goes in the same way, as
`SinterAdapter(MyDecoder())` or `sinter_decoders(extra={"mine": MyDecoder()})`.
Sinter runs the samplers in worker processes, which import them, so define
`MyDecoder` in a module rather than in the script or notebook you run, and
start the collection under `if __name__ == "__main__":`.

## Tasks

Sinter splits a study into *tasks*. A task is one question: what is the
logical error rate of this circuit, decoded this way? A threshold plot asks it
for every distance and noise rate, so it is a list of tasks. A
`sinter.Task` holds:

- the `circuit`, with its detectors and observables (sinter derives the
  detector error model from it);
- `json_metadata`, anything JSON you want back with the result, such as the
  distance and noise rate you used to build the circuit, so you can group the
  results afterwards;
- optionally a `decoder` name and `collection_options` of its own, for
  example `sinter.CollectionOptions(max_shots=..., max_errors=...)`, which
  override the limits you pass to `collect`.

To make one, build the circuit and wrap it. A sweep is a list of them. This one
has the distance-3 surface code at two noise rates:

```python
>>> def surface_code(d, p):
...     return stim.Circuit.generated(
...         "surface_code:rotated_memory_x",
...         distance=d,
...         rounds=d,
...         after_clifford_depolarization=p,
...     )
...
>>> tasks = [
...     sinter.Task(circuit=surface_code(3, p), json_metadata={"d": 3, "p": p})
...     for p in (0.001, 0.005)
... ]
>>> stats = sinter.collect(
...     num_workers=2,
...     tasks=tasks,
...     decoders=["graphsim+pymatching"],
...     custom_decoders=sinter_decoders(["pymatching"]),
...     max_shots=20_000,
...     max_errors=50,
... )
>>> by_p = {s.json_metadata["p"]: s for s in stats}  # one TaskStats per task
>>> by_p[0.001].shots >= 20_000  # rare errors: ran until max_shots
True
>>> by_p[0.005].errors >= 50 and by_p[0.005].shots < 20_000  # stopped at max_errors
True
```

This is how a task speeds up the calculation:

- **Tasks run in parallel.** Shots are independent, so `sinter.collect` gives
  each of its `num_workers` processes a task, and each one takes batches of
  shots until the task's limits are met. Four workers finish about four times
  as fast as one, until there are fewer tasks than workers.
- **A task stops when it is precise enough, not after a fixed number of
  shots.** A logical error rate measured from $k$ errors is uncertain by about
  $1/\sqrt{k}$ of itself, so `max_errors=100` gives a 10% error bar at any
  rate. A noisy circuit reaches 100 errors in a few thousand shots. A quiet one
  takes millions, and `max_shots` caps it. The shots go where the precision is
  hardest to get.
- **A task is compiled once.** A worker compiles the task's sampler the first
  time (one noiseless reference shot, see [how they work](/circuits/frame-samplers.md#how-they-work), and
  the decoder from the detector error model) and reuses it for every batch, so
  many short batches cost no more than a few long ones.
- **Results add up.** The stats of a task are just shots and errors, so
  more shots can be added later: `sinter.collect` with `save_resume_filepath`
  continues where an earlier run stopped, and
  [`collect`](#adaptive-collection-with-progress-bars) does the same with
  its `checkpoint_path`.

The slowest tasks (large distances, low noise) decide how long the whole run
takes, which is what `collect` is for.

## Adaptive collection with progress bars

`sinter.collect` gives each worker one task at a time. `collect`
hands out short batches (about `batch_seconds` of work each) instead, always
to the task with the most estimated work left per worker already on it.
Workers move between tasks, the slow tasks get the most of them, and all
tasks tend to finish together. It takes the same
tasks and limits, samples every task with GraphSim and returns
`sinter.TaskStats`, with the decoder recorded as `"graphsim+<name>"`.

This script sweeps rotated surface codes of distance 3, 5 and 7, saves the
stats in `sinter_threshold.csv` and prints the logical error rates. Save it
as a file and run it with `python`: the worker processes import it, so it
can't run from a notebook cell. Add `"fusion_blossom"` (with
`pip install fusion-blossom`) or your own decoder to `sinter_decoders` to compare
decoders.

% skip: next

```python
import sinter
import stim

from graphsim.circuit import collect


def tasks():
    for d in (3, 5, 7):
        for p in (0.002, 0.004, 0.006, 0.008):
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=d,
                rounds=d,
                after_clifford_depolarization=p,
                before_measure_flip_probability=p,
                after_reset_flip_probability=p,
                before_round_data_depolarization=p,
            )
            yield sinter.Task(circuit=circuit, json_metadata={"d": d, "p": p})


if __name__ == "__main__":  # worker processes import this file too
    stats = collect(
        list(tasks()),
        decoders=["pymatching"],
        max_shots=1_000_000,
        max_errors=2_000,
        checkpoint_path="sinter_threshold.csv",
    )
    for s in stats:
        d, p = s.json_metadata["d"], s.json_metadata["p"]
        print(f"d={d} p={p:.3f} {s.decoder:20} {s.errors:5} / {s.shots:8} = {s.errors / s.shots:.5f}")
```

`sinter plot --in sinter_threshold.csv --x_func "metadata['p']" --group_func "metadata['d']"`
then plots the threshold.

While it runs, it shows a live table, with column colours from btop's
panels. Tasks run in order: for each set of parameters, one task per
distance, smallest distance first. At most `num_workers` tasks are on screen,
and only those run. Each row has the task's place in run order (`task`, as `i/N`), `d` from its
`json_metadata` (blank if it has none), a bar, `x3` when three workers share
the task, logical errors, shots taken (`total`), the task's elapsed time, time
left, and the rest of its `json_metadata`, plus the decoder when there is more
than one. A finished task shows a green check for 250 ms, then leaves, and the
next task in order takes its place. The last row, `total`, has a bar of tasks done over tasks in all, the whole
run's shots, its elapsed time, its time left, and how many tasks are done.

The time left for the run assumes a task takes as long as the finished tasks
with the same `d` did on average. Before any task with that `d` has finished,
it uses the seconds per shot of the started tasks with that `d`. A bar counts
shots against an estimated total, so a task that stops at `max_errors` fills
its bar as it finishes.

![collect progress bars](/images/frame-sampler/adaptive-progress.svg)

The checkpoint is a sinter CSV, rewritten every 10 seconds, and again when
`collect` returns, fails or is interrupted with Ctrl+C. A killed process loses
at most the last 10 seconds. Run the same call again and it resumes from the
totals there, and `sinter plot` and `sinter.read_stats_from_csv_files` read it
as they are. By default `collect` starts one worker for each CPU the process
may use, following its CPU affinity and, on Linux, its cgroup quota. `seed` gives each
worker and task its own stream, but batches depend on timing, so a run is
not repeatable shot for shot.

These are logical error rates from `sinter.collect`, with 4,000,000 shots for
each sampler, for rotated surface codes with every noise parameter of
`stim.Circuit.generated` set to $p$ and decoded with pymatching:

| Code | $p$ | GraphSim + pymatching | Stim + pymatching |
|---|---|---|---|
| d = 3, 3 rounds | 0.003 | 0.00747 ± 0.00004 | 0.00741 ± 0.00004 |
| d = 3, 3 rounds | 0.006 | 0.02684 ± 0.00008 | 0.02678 ± 0.00008 |
| d = 5, 5 rounds | 0.003 | 0.00376 ± 0.00003 | 0.00376 ± 0.00003 |
| d = 5, 5 rounds | 0.006 | 0.02631 ± 0.00008 | 0.02644 ± 0.00008 |

Every pair agrees within 1.2 standard errors. With pymatching, decoding takes
most of the time, so both run at the same speed.
