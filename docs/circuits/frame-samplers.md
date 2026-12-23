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

The rest of the page covers [seeds](#seeds) and [how the samplers work](#how-they-work).
[Decoding with sinter](/circuits/sinter.md) collects logical error rates, and
[sampler validation](/reference/sampler-validation.md) shows them checked against
exact simulation and Stim.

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

## Where next

- [Decoding with sinter](/circuits/sinter.md) collects logical error rates.
- [Sampler validation](/reference/sampler-validation.md) shows the samplers checked against exact simulation and Stim.
- [Comparing with Stim](/states/comparing-with-stim.md#frame-sampling) shows how fast they are.
