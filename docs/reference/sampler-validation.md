# Sampler validation and speed

## Checked against exact simulation and Stim

`tests/circuit/test_frame_sampler.py` compares the samplers with exact per-shot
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

![Outcome-pattern frequencies of the fusion circuit from exact simulation, the frame sampler and Stim](/images/frame-sampler/fusion-patterns.png)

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

![Detector firing rates and pairwise co-firing probabilities, frame sampler against Stim](/images/frame-sampler/surface-code-rates-pairs.png)

### Correlation matrices

This is a distance 3 surface code with 3 rounds at noise 0.01, with 200,000
shots each. The detector correlation matrices from GraphSim and Stim look the
same. The largest entry of their difference is 0.011, about the same as
between two Stim runs with different seeds (0.012).

![Detector correlation matrices from the frame sampler and Stim, and their difference](/images/frame-sampler/surface-code-correlations.png)


## Speed

These are milliseconds for 100,000 shots, best of 7, from
`benchmarks/frame_sampler_speed.py`. The circuits come from
`stim.Circuit.generated` at noise $10^{-3}$, run on one x86-64 core with
AVX-512, against Stim 1.15.

| Circuit | Qubits | Measurements | GraphSim | GraphSim, `bit_packed=True` | Stim | Stim, `bit_packed=True` | GraphSim detectors | Stim detectors |
|---|---|---|---|---|---|---|---|---|
| Repetition code, d = 25, 25 rounds | 49 | 625 | 47 | 38 | 619 | 133 | 50 | 650 |
| Rotated surface code, d = 5, 5 rounds | 64 | 145 | 15 | 13 | 122 | 33 | 14 | 83 |
| Rotated surface code, d = 11, 11 rounds | 274 | 1441 | 183 | 134 | 1274 | 367 | 165 | 1263 |
| Colour code, d = 7, 7 rounds | 55 | 163 | 21 | 18 | 139 | 47 | 20 | 87 |

- **Measurement records.** With `bit_packed=True` on both, GraphSim is about 2.5
  to 3.5 times faster than Stim. By default both return unpacked bools.
  Unpacking costs Stim more time than the sampling itself, so the packed columns
  are the fair comparison.
- **Detector samplers.** With unpacked output, GraphSim's is 4 to 13 times faster
  than Stim's. Much of that is again Stim's unpacking.
- **Before the frame sampler.** One GraphSim shot per sample took between 290 µs
  (repetition code) and 9 ms (d = 11) per shot. That made the d = 11 surface
  code thousands of times slower than it is now.
- **Compiling.** Compiling costs one GraphSim shot, 9 ms for the d = 11
  surface code. Stim's tableau reference shot is faster.

To run both scripts:

```console
uv run --with matplotlib python benchmarks/frame_sampler_statistics.py
uv run python benchmarks/frame_sampler_speed.py
```
