# Logical fusion

Fuse the logical qubits of two graph codes, a logical Bell measurement, from
probabilistic physical fusions between their code qubits, when photons can be
lost. {py:class}`~graphsim.FusionDecoder` decides which pairs to fuse, in which
basis, and which single qubits to measure, from what has happened so far. It
follows Section V of Bell, Pettersson and Paesani, PRX Quantum 4, 020328 (2023),
and reproduces their Fig. 9b.

## Fusions and their outcomes

A physical fusion of qubit `a` of code A with qubit `b` of code B measures two
parities, $P_a P_b$ and $Q_a Q_b$. With a local Clifford on each side before the
fusion, $(P_a, Q_a)$ and $(P_b, Q_b)$ can be any ordered pair of different
Paulis, $P, Q \in \{X, Y, Z\}$, so there are $6 \times 6 = 36$ bases, named
`"PaPb/QaQb"`:

```python
>>> import graphsim
>>> len(graphsim.FusionBasis.all())
36
>>> b = graphsim.FusionBasis("XZ/ZX")  # measures X_a Z_b and Z_a X_b
>>> b.partner("X"), b.partner("Y")
('Z', 'Y')
```

Each attempt whose photons all arrive

- succeeds and reads both parities,
- fails (probability `p_fail`) and reads, on each qubit separately, the
  failure basis chosen before the attempt: $P_a$ and $P_b$ (`'P'`) or $Q_a$ and
  $Q_b$ (`'Q'`); the other parity is lost,
- is erased (`p_erase`): nothing is learned,
- or flips (`p_flip`): both parities are read, but the one the failure basis
  does not read is wrong. Failure in $Z$ (reading $Z_a$ and $Z_b$) leaves only
  $X_a X_b$ able to flip, failure in $X$ only $Z_a Z_b$.

If either photon is lost, both qubits are gone. A single-qubit measurement
either succeeds or finds its qubit lost.

### Boosted fusions

Ancilla photons make a fusion fail less often. At boost level $k$ a fusion takes
$2^{k+1} - 2$ of them and, ideally, fails with probability $2^{-(k+1)}$. Every
ancilla must arrive too: one lost erases the fusion, and both code qubits are
gone. `boost=k` applies this to every fusion of a decoder:

```python
>>> pentagon = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 0)
>>> dec = graphsim.FusionDecoder(pentagon, boost=1, method="bell_fixed_pair")
>>> dec.p_fail
0.25
>>> s = dec.initial_state()
>>> [(t.history[-1][1], round(p, 4)) for p, t in dec.branches(s, dec.next_action(s), 0.9)]
[('success', 0.4921), ('fail', 0.164), ('erased', 0.1539), ('lost', 0.19)]
```

With transmission $\eta$ for every photon these are $\frac34\eta^4$,
$\frac14\eta^4$, $\eta^2 - \eta^4$ and $1 - \eta^2$. `p_fail`, `p_erase` and
`p_flip` are for attempts whose photons all arrive, ancillas included, so they
don't change with the loss. The ancillas are as lossy as the two photons being
fused, unless `ancilla_transmission` sets their own transmission.

With a list of levels the decoder chooses one for each fusion, and every fusion
in `actions()` comes once per level:

```python
>>> choose = graphsim.FusionDecoder(pentagon, boost=[0, 1], method="optimal", transmission=0.9, bases=["XX/ZZ", "YY/XX"])
>>> s = choose.initial_state()
>>> choose.next_action(s)
fuse(1, 1, XX/ZZ, failure XX, boost 1)
>>> choose.next_action(s.apply(choose.next_action(s), "lost"))
fuse(2, 2, XX/ZZ, failure XX)
```

How often the pentagon's logical fusion succeeds under `"optimal"`:

| Loss | No boosting | All boosted | Chosen per fusion |
| --- | --- | --- | --- |
| 0.05 | 0.826 | 0.873 | 0.874 |
| 0.07 | 0.776 | 0.804 | 0.811 |
| 0.09 | 0.725 | 0.731 | 0.745 |
| 0.12 | 0.649 | 0.622 | 0.656 |
| 0.15 | 0.573 | 0.517 | 0.577 |

`"greedy"` picks the level after which its best plan is most likely to work. It
can do worse than the better fixed level, mostly when it plans for flips.
`p_flip` can be a list too, one per level: with one number, a flip is as likely
per attempt at every level, so less likely per success when boosted.

## When the logical fusion has succeeded

The logical parity $X_a X_b$ (or $Z_a Z_b$) is known once the parity times some
stabilizer of the two codes is a product of what was measured. On a qubit
measured in $P$ that operator must be $I$ or $P$, on a lost or untouched qubit
$I$, and on a fused pair it must lie in $\mathrm{span}\{P_a P_b, Q_a Q_b\}$. Each
condition is one or two linear equations over $\mathrm{GF}(2)$ on the
coefficients of the stabilizer, so the question is a Gaussian elimination, as
for {doc}`loss decoding <../loss-decoding/methods>`. The logical fusion succeeds
when both parities are known.

## Stepping a decoding

A {py:class}`FusionDecoder.State <graphsim.FusionDecoder.State>` holds what has
happened. {py:obj}`next_action <graphsim.FusionDecoder.next_action>` says what
the decoder does next, and `apply` (or `fuse` and `measure`) gives the state
after an outcome. Qubits are named by vertex: a fusion takes a vertex of code A
and one of code B, a measurement a block (`'A'` or `'B'`) and a vertex.

```python
>>> pentagon = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 0)
>>> dec = graphsim.FusionDecoder(pentagon, p_fail=0.5, method="bell_fixed_pair")
>>> s = dec.initial_state()
>>> dec.next_action(s)
fuse(1, 1, XX/ZZ, failure XX)
>>> s = s.apply(dec.next_action(s), "fail")
>>> dec.next_action(s)
fuse(2, 2, XX/ZZ, failure XX)
>>> s = s.apply(dec.next_action(s), "success")
>>> while (a := dec.next_action(s)) is not None:
...     s = s.apply(a, True)  # every measurement finds its qubit
...
>>> s.success
True
>>> s.logical_operators()  # over the code qubits of A, then of B
('+XZIIXZII', '+IYYIIYYI')
>>> print(s.circuit())
MX 1 6
MPP X2*X7 Z2*Z7
MY 3 8
```

The circuit is valid Stim: a successful fusion is an `MPP` of its two parities,
a failed one a single-qubit measurement on each side. Code B's vertex `v` is
qubit `offset_b + v`, by default after code A's vertices.
{py:obj}`logical_outcomes(results) <graphsim.FusionDecoder.State.logical_outcomes>`
turns the measurement results into the two logical parities, signs included.
{py:obj}`actions() <graphsim.FusionDecoder.State.actions>` lists every legal
action, one per distinct pairing and failure for each pair of untouched qubits.

{py:obj}`decoder.branches(state, action) <graphsim.FusionDecoder.branches>` lists
what an action can lead to as (probability, State) pairs, at the decoder's
`p_fail`, `p_erase`, `p_flip` and transmission. With
{py:obj}`key() <graphsim.FusionDecoder.State.key>`, which is equal for equal
states whatever the order of the actions, and
{py:obj}`terminal <graphsim.FusionDecoder.State.terminal>`, that is all a search
or a learning agent needs:

```python
>>> s = dec.initial_state()
>>> [(round(p, 3), t.history[-1][1], t.lost) for p, t in dec.branches(s, dec.next_action(s), 0.9)]
[(0.405, 'success', []), (0.405, 'fail', []), (0.19, 'lost', [('A', 1), ('B', 1)])]
```

## Methods

- `"bell_fixed_pair"` is Bell et al.'s adaptive fusion: only qubit $i$ of A is
  fused with qubit $i$ of B (or the given `pairs`), in $XX/ZZ$, with failure in
  $X$, $Y$ or $Z$. It looks for the cheapest way to finish, one more fusion plus
  single-qubit measurements, fuses first and measures the rest, and plans again
  after every loss or failure.
- `"greedy"` searches every pair and every allowed basis, and ranks plans by the
  probability that they complete at the decoder's `transmission`.
- `"transversal"` is Bell et al.'s non-adaptive fusion: every pair is fused, with
  the failure basis of each chosen in advance to maximize the success
  probability at `transmission`.
- `"optimal"` is the best adaptive policy, by dynamic programming over the states
  of the decoding. It is exponential, so it takes at most 8 code qubits in the
  two codes together; restrict `bases` to keep it fast.

`bases` restricts the fusion bases (default: all 36 for greedy and optimal,
`["XX/ZZ", "YY/XX"]` for the other two, which lets a failure read $X$, $Y$ or
$Z$ on both qubits).

```python
>>> dec.success_probability(0.9)  # exact, by walking the decision tree
0.69984136...
>>> t = graphsim.FusionDecoder(pentagon, p_fail=0.5, method="transversal", transmission=0.9)
>>> round(t.success_probability(0.9), 4)
0.555
```

For the pentagon, `bell_fixed_pair`, `greedy` and `optimal` all reach the same
success probability.

## Flips

A flip does not change which parities are known, only whether their values are
right. No choice of fusions avoids flips altogether: $X_a X_b$ and $Z_a Z_b$
cannot both be read from parities that never flip, so every logical fusion
relies on at least one that can. The adaptive methods already rely on just one.

Flips can be caught, though. A stabilizer of the two codes that is a product of
measured operators must read $+1$, so it is a check on the flips in it.
{py:obj}`checks() <graphsim.FusionDecoder.State.checks>` lists them, and
`logical_outcomes` corrects the parities by the most likely flips given their
values. {py:obj}`confidence() <graphsim.FusionDecoder.State.confidence>` is the
probability that the result is then right. Here all four pairs of the pentagon
are fused, and one of them flips:

```python
>>> f = graphsim.FusionDecoder(pentagon, p_fail=0.25, p_flip=0.015, method="transversal", flip_weight=20)
>>> s = f.initial_state()
>>> while (a := f.next_action(s)) is not None:
...     s = s.apply(a, "success", flipped=a.a == 2)
...
>>> len(s.checks()), round(s.confidence(), 3)
(3, 1.0)
>>> s.accepted, s.logical_error
(True, False)
```

Checks need spare fusions, so the policy has to look for them. `flip_weight`
says how many correct logical fusions one wrong one costs. At 0, the default,
the methods plan for losses alone. At $w > 0$ they plan for
$P(\text{correct}) - w P(\text{wrong})$: they fuse qubits they would have
measured, go on after the parities are known while that adds checks, and reject
a result whose confidence is below $w / (1 + w)$
({py:obj}`accepted <graphsim.FusionDecoder.State.accepted>` is then False).
The policy does not react to the checks' values on the way, only at the end.

For $p_\text{fail} = 0.25$ and a flip in $2\%$ of the successful fusions, with
`bases=["XX/ZZ", "YY/XX"]`:

| Code, transmission | Method | `flip_weight` | Accepted | Wrong, of accepted |
| --- | --- | --- | --- | --- |
| pentagon, 1 | `bell_fixed_pair` | 0 | 0.996 | 2.0% |
| | `bell_fixed_pair` | 20 | 0.970 | 0.50% |
| | `transversal` or `optimal` | 20 | 0.987 | 0.16% |
| pentagon, 0.95 | `bell_fixed_pair` | 0 | 0.925 | 2.0% |
| | `bell_fixed_pair` | 20 | 0.892 | 0.78% |
| | `transversal` | 20 | 0.852 | 0.77% |
| | `optimal` | 20 | 0.897 | 0.54% |
| five-qubit code, 1 | `bell_fixed_pair` | 0 | 0.999 | 2.0% |
| | `transversal` | 20 | 0.995 | 0.07% |

- Without loss, use `"transversal"`: fusing everything costs nothing, and for the
  pentagon it is as good as `"optimal"`.
- With loss, extra fusions risk more photons. `"bell_fixed_pair"` and `"greedy"`
  look one step ahead, which is fast but short of `"optimal"`.
- With $2\%$ flips an unchecked fusion has confidence $0.98$, so a `flip_weight`
  above $49$ rejects every result that rests on one.

## Monte Carlo

{py:obj}`probabilities <graphsim.FusionDecoder.probabilities>` gives the exact
odds. What is neither `correct` nor `wrong` out of `success` was rejected.
{py:obj}`sample_shots <graphsim.FusionDecoder.sample_shots>` returns 0 (failed),
1 (correct), 2 (wrong) or 3 (rejected) per shot, reproducibly from the seed:

```python
>>> g = graphsim.FusionDecoder(pentagon, p_fail=0.5, p_flip=0.05, method="greedy", transmission=0.9)
>>> {k: round(v, 4) for k, v in g.probabilities(0.9).items()}
{'success': 0.6998, 'correct': 0.6299, 'wrong': 0.07, 'xx': 0.7066, 'zz': 0.7383}
>>> shots = g.sample_shots(0.9, 10000, seed=1)
>>> float((shots > 0).mean()), float((shots == 2).mean())
(0.7068, 0.0723)
```

## With sinter

{py:class}`graphsim.FusionTask` and {py:func}`graphsim.fusion_decoders` run
fusion decoding as sinter tasks, so `sinter.collect` or
{py:func}`graphsim.circuit.collect` can spread the shots over worker processes
and save the stats. An *error* is a shot without a correct logical fusion, and
the custom counts split it into `failed` (a parity was not measured) and
`wrong` (both were, but a flip made one wrong).

The task's circuit prepares both codes and applies `HERALDED_ERASE` for the
photon loss. The fusion error rates are not circuit noise, so they are in the
task's metadata.

```python
>>> task = graphsim.FusionTask(pentagon, p_fail=0.5, p_flip=0.05, loss=0.1)
>>> samplers = graphsim.fusion_decoders(seed=1)
>>> list(samplers)
['graphsim+fusion-greedy']
>>> stats = samplers["graphsim+fusion-greedy"].compiled_sampler_for_task(task).sample(10_000)
>>> stats.errors == stats.custom_counts["failed"] + stats.custom_counts["wrong"]
True
>>> abs(stats.errors / stats.shots - (1 - 0.6299)) < 0.02
True
```

A sweep with sinter, run from a script with a main guard:

% skip: next

```python
import sinter
import graphsim

def main():
    code = graphsim.GraphCode.from_edges([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], input=0)
    stats = sinter.collect(
        num_workers=4,
        tasks=[graphsim.FusionTask(code, p_fail=0.5, loss=x) for x in (0.01, 0.05, 0.1)],
        decoders=["graphsim+fusion-greedy"],
        custom_decoders=graphsim.fusion_decoders(),
        max_shots=100_000,
        max_errors=1_000,
    )
    for s in sorted(stats, key=lambda s: s.json_metadata["loss"]):
        print(s.json_metadata["loss"], s.errors / s.shots, s.custom_counts)

if __name__ == "__main__":
    main()
```

## Reproducing Bell et al. Fig. 9b

`benchmarks/fusion_bell_fig9b.py` fuses two copies of each graph code of their
Fig. 5(d) ($n = 4$ to $9$ code qubits) with $50\%$ fusions, where a fusion needs
both photons. Solid lines are `bell_fixed_pair`, dashed lines `transversal`
(re-optimized at every loss rate), and the dotted line is the best boosted
fusion. The adaptive curves agree with the published figure to within $0.02$ at
every point checked ($0.836$ against their $0.84$ for $n = 9$ at $10\%$ loss).

![Logical fusion success probability against physical loss, for n = 4 to 9](../images/fusion-decoding/fusion_fig9b.png)
