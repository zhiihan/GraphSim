# Frame samplers

{meth}`~graphsim.Circuit.compile_sampler` and
{meth}`~graphsim.Circuit.compile_detector_sampler` return Pauli-frame samplers,
built the way Stim's are. They give the same distribution as
{meth}`~graphsim.Circuit.simulate_shot`, but they simulate only the noise on
top of one reference shot, so they run at about Stim's speed instead of one
full GraphSim shot per sample.

```python
>>> import graphsim
>>> import numpy as np

>>> c = graphsim.Circuit("""
...     H 0
...     CX 0 1
...     X_ERROR(0.1) 1
...     M 0 1
...     DETECTOR rec[-1] rec[-2]
... """)
>>> m = c.compile_sampler(seed=5).sample(100_000)
>>> m.shape
(100000, 2)
>>> float(m[:, 0].mean().round(2))  # random
0.5
>>> float((m[:, 0] ^ m[:, 1]).mean().round(2))  # flipped by the X_ERROR
0.1
>>> float(c.compile_detector_sampler(seed=5).sample(100_000).mean().round(2))
0.1
```

Use {meth}`~graphsim.Circuit.simulate_shot` when you want to look at a shot:
its graph state, its Pauli frame, which noise fired and which results it
flipped. The samplers keep only the measurement record, or the detection
events and observable flips.

The rest of the page covers [seeds](#seeds) and [sinter](#decode-with-sinter), then
[how the samplers work](#how-they-work), how they were
[checked against exact simulation and Stim](#checked-against-exact-simulation-and-stim) and their [speed](#speed).

## Seeds

Each block of 64 shots draws its random numbers from its own generator
(xoshiro256\*\*), seeded from the sampler's seed and the block's index. A block
reads only its own generator, in an order fixed by the circuit, and turns the
numbers into probabilities with exact IEEE arithmetic (no `log` or `exp`). So
a seed gives the same samples:

- on every machine and operating system, and in the WebAssembly build;
- for any batch size or SIMD width.

Stim promises the same samples only for the same machine, version and batch
size.

Each call to `sample` starts a new block, so ten calls of `sample(64)` give
the same rows as one `sample(640)`:

```python
>>> s = c.compile_sampler(seed=5)
>>> one_call = s.sample(640)
>>> s = c.compile_sampler(seed=5)
>>> ten_calls = np.concatenate([s.sample(64) for _ in range(10)])
>>> np.array_equal(one_call, ten_calls)
True
```

A call whose size isn't a multiple of 64 skips the rest of its last block.

The samplers make different draws from {meth}`~graphsim.Circuit.simulate_shot`.
The distribution is the same, but row $k$ of `compile_sampler(seed=s)` is not
the record of `simulate_shot(seed=k)`.

## Decode with sinter

[Sinter](https://pypi.org/project/sinter/), Stim's tool for collecting
logical error rates, samples with Stim by default. The
`graphsim_sinter` package samples with GraphSim instead and decodes with any
sinter decoder. It is installed with graphsim, together with sinter, Stim and rich.
The `extra` extra adds pymatching, sinter's usual decoder (and matplotlib, for `graphsim.draw`):

```bash
pip install "graphstatesim[extra]"
```

`graphsim_sinter` is a package next to `graphsim`, not inside it, so
`import graphsim` itself never imports sinter. It has three pieces:

- `GraphSimSampler(decoder)` is a `sinter.Sampler`. It draws bit-packed
  detection events with {meth}`~graphsim.Circuit.compile_detector_sampler`
  and hands them to the decoder, which sees only the detector error model
  (built by Stim from the same circuit) and the detection events, as with
  sinter's own sampler. The decoder is any name in
  `sinter.BUILT_IN_DECODERS` (`"pymatching"`, `"fusion_blossom"`, ...) or
  your own `sinter.Decoder`.
- `graphsim_decoders(["pymatching", "fusion_blossom"])` names those samplers
  `"graphsim+pymatching"` and so on, for `sinter.collect` and sinter's command
  line (`--custom_decoders_module_function graphsim_sinter:graphsim_decoders`).
- `adaptive_collect(tasks, decoders=[...])` is a drop-in alternative to
  `sinter.collect` with progress bars, described below.

Postselection, discards, sinter's custom counts and decoders that only
implement `decode_via_files` all work.

```python
>>> import sinter
>>> import stim
>>> from graphsim_sinter import GraphSimSampler, graphsim_decoders

>>> circuit = stim.Circuit.generated(
...     "surface_code:rotated_memory_x",
...     distance=3,
...     rounds=3,
...     after_clifford_depolarization=0.005,
... )
>>> task = sinter.Task(circuit=circuit, json_metadata={"d": 3})
>>> stats = GraphSimSampler("pymatching").compiled_sampler_for_task(task).sample(10_000)
>>> stats.shots
10000
>>> 0 < stats.errors < 1000
True

>>> stats = sinter.collect(
...     num_workers=2,
...     tasks=[task],
...     decoders=["graphsim+pymatching"],
...     custom_decoders=graphsim_decoders(["pymatching"]),
...     max_shots=10_000,
... )
>>> stats[0].decoder
'graphsim+pymatching'
```

A decoder of your own goes in the same way, as
`GraphSimSampler(MyDecoder())` or `graphsim_decoders(extra={"mine": MyDecoder()})`.
Sinter runs the samplers in worker processes, which import them, so define
`MyDecoder` in a module rather than in the script or notebook you run, and
start the collection under `if __name__ == "__main__":`.

### Tasks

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
...     custom_decoders=graphsim_decoders(["pymatching"]),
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
  time (one noiseless reference shot, see [how they work](#how-they-work), and
  the decoder from the detector error model) and reuses it for every batch, so
  many short batches cost no more than a few long ones.
- **Results add up.** The stats of a task are just shots and errors, so
  more shots can be added later: `sinter.collect` with `save_resume_filepath`
  continues where an earlier run stopped, and
  [`adaptive_collect`](#adaptive-collection-with-progress-bars) does the same with
  its `checkpoint_path`.

The slowest tasks (large distances, low noise) decide how long the whole run
takes, which is what `adaptive_collect` is for.

### Adaptive collection with progress bars

`sinter.collect` gives each worker one task at a time. `adaptive_collect`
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
`pip install fusion-blossom`) or your own decoder to `decoders` to compare
decoders.

% skip: next

```python
import sinter
import stim

from graphsim_sinter import adaptive_collect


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
    stats = adaptive_collect(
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

![adaptive_collect progress bars](images/frame-sampler/adaptive-progress.svg)

The checkpoint is a sinter CSV, rewritten after every batch. Run the same
call again and it resumes from the totals there, and `sinter plot` and
`sinter.read_stats_from_csv_files` read it as they are. `seed` gives each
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

## How they work

1. **One reference shot.** When the sampler is compiled, GraphSim runs the
   circuit once without noise, taking every random measurement outcome as 0.
   That gives a reference record.
2. **Frames, not states.** Each shot is a Pauli frame: an X bit and a Z bit
   per qubit, saying how the shot's state differs from the reference's. Gates
   update the bits (H swaps them, CX copies the control's X bit to the target
   and the target's Z bit to the control, and so on). A result is the
   reference result XOR whether the frame anticommutes with what was
   measured. No graph is touched.
3. **Random outcomes.** Frames start with a random Z on every qubit, which
   changes nothing since every qubit starts in $|0\rangle$. Each measurement
   and reset then adds its new stabilizer (Z after `M` or `R`, X after `MX`,
   the product after `MPP`) to a random half of the frames. This doesn't
   change any shot's state either, but carried through the gates it makes
   exactly the right later measurements random, and correlated as they should
   be.
4. **Noise.** Pauli channels, measurement flips, `E` and
   `ELSE_CORRELATED_ERROR`, `HERALDED_PAULI_CHANNEL_1` and `HERALDED_ERASE`
   XOR random bits into the frames. The {ref}`loss model <photon-loss>`
   (a $Z$ measurement with the result discarded, then a random Pauli) is the
   fully depolarizing channel, which in a frame is a uniformly random Pauli.
   Classical feedback (`CX rec[-1] 3`) XORs in wherever the result differs
   from the reference.
5. **Bit-packing.** 64 shots share each machine word, and a batch holds up to
   1024 shots, so one gate updates many shots in a few word operations, which
   compilers turn into SIMD instructions (including WebAssembly SIMD).

## Checked against exact simulation and Stim

`tests/test_frame_sampler.py` compares the samplers with exact per-shot
simulation and with Stim. It covers hand-picked noisy and feedback circuits,
plus 30 random circuits that use every instruction. It also pins one seed's
output with a checksum, and CI checks that checksum on Linux, macOS, Windows
and WebAssembly. The charts below come from
`benchmarks/frame_sampler_statistics.py`.

### Outcome patterns

This is a fusion with loss, fusion failure and distinguishability noise, like the
{ref}`fusion example <fusion-example>`, with
50,000 shots from each sampler. The largest gap between any two of them, over
all 16 outcome patterns, is 1.8 standard errors.

![Outcome-pattern frequencies of the fusion circuit from exact simulation, the frame sampler and Stim](images/frame-sampler/fusion-patterns.png)

### Detector rates and pairs

This is a rotated surface code with distance 5 and 5 rounds. Every noise
parameter of `stim.Circuit.generated` is set to 0.005, and each sampler takes
200,000 shots.

- **Detector rates.** All 120 match Stim's. The largest gap is 2.5 standard
  errors.
- **Logical observable.** It flips in 22.86% of shots with GraphSim and
  22.88% with Stim.
- **Pairs.** For all 7,260 pairs of detectors, the chance that both fire also
  matches. The largest gap is 4.4 standard errors. These pairs depend on how
  each error spreads through the circuit, so they test the frame propagation,
  not just the error rates.

A single gap of 2.5 or 4.4 standard errors would be rare, but these are the
largest of many gaps. A gap beyond $t$ standard errors happens with
probability $2Q(t)$ by chance, where $Q$ is the normal tail. With $n$
independent gaps, the largest stays below $t$ with probability
$(1 - 2Q(t))^n$. That puts the typical largest gap at about 2.8 for 121 gaps
and 3.9 for 7,260. A largest pair gap of 4.4 or more happens about 8% of the
time. The best check is to run Stim against itself. Over 12 pairs of Stim
runs with different seeds, the largest rate gap was 2.4 to 2.9 (median 2.6).
For 12 GraphSim runs against Stim it was 2.2 to 3.0 (median 2.7). Three Stim
runs against Stim gave largest pair gaps of 3.7 to 3.9, and three GraphSim
runs against Stim gave 3.8. On variance, 40 runs of 20,000 shots per sampler
spread each detector's rate by 1.02 times the binomial variance for GraphSim,
and 1.00 times for Stim.

![Detector firing rates and pairwise co-firing probabilities, frame sampler against Stim](images/frame-sampler/surface-code-rates-pairs.png)

### Correlation matrices

This is a distance 3 surface code with 3 rounds at noise 0.01, with 200,000
shots each. The detector correlation matrices from GraphSim and Stim look the
same. The largest entry of their difference is 0.011, about the same as
between two Stim runs with different seeds (0.012).

![Detector correlation matrices from the frame sampler and Stim, and their difference](images/frame-sampler/surface-code-correlations.png)

## Speed

These are milliseconds for 100,000 shots, best of 7, from
`benchmarks/frame_sampler_speed.py`. The circuits come from
`stim.Circuit.generated` at noise $10^{-3}$, run on one x86-64 core with
AVX-512, against Stim 1.15.

| Circuit | Qubits | Measurements | GraphSim | Stim | Stim, `bit_packed=True` | GraphSim detectors | Stim detectors |
|---|---|---|---|---|---|---|---|
| Repetition code, d = 25, 25 rounds | 49 | 625 | 146 | 466 | 151 | 116 | 450 |
| Rotated surface code, d = 5, 5 rounds | 64 | 145 | 40 | 86 | 39 | 23 | 66 |
| Rotated surface code, d = 11, 11 rounds | 274 | 1441 | 390 | 1096 | 418 | 308 | 1066 |
| Colour code, d = 7, 7 rounds | 55 | 163 | 42 | 152 | 52 | 31 | 110 |

- **Measurement records.** GraphSim returns unpacked bools, and so does Stim
  by default. Unpacking costs Stim more time than the sampling itself, so the
  fair comparison is Stim's `bit_packed=True` column, where the two run at
  about the same speed.
- **Detector samplers.** GraphSim's is 2 to 4 times faster than Stim's.
- **Before this change.** One GraphSim shot per sample took between 290 µs
  (repetition code) and 9 ms (d = 11) per shot. That made the d = 11 surface
  code about 2,400 times slower than it is now.
- **Compiling.** Compiling costs one GraphSim shot, 10 ms for the d = 11
  surface code. Stim's tableau reference shot is faster.

To run both scripts:

```console
uv run --with matplotlib python benchmarks/frame_sampler_statistics.py
uv run python benchmarks/frame_sampler_speed.py
```
