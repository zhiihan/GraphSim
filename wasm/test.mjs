// Tests for the WebAssembly build. Run after wasm/build.sh:  node wasm/test.mjs
//
// The stored graph must not depend on hash-set order (see
// tests/core/test_neighbor_order.py, which checks the Python build the same way):
// build the same graph state in two different edge orders, with differently
// sized neighbor sets, run the same random circuit, and require the same graph
// and vertex operators.
import createGraphSim from "./dist/graphsim.mjs";

const gs = await createGraphSim();
const CASES = 500;
let failures = 0;

// Small seeded generator (mulberry32), so a failure can be reproduced.
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomCase(random) {
  const int = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
  const pick = (xs) => xs[int(0, xs.length - 1)];
  const shuffle = (xs) => {
    xs = [...xs];
    for (let i = xs.length - 1; i > 0; i--) {
      const j = int(0, i);
      [xs[i], xs[j]] = [xs[j], xs[i]];
    }
    return xs;
  };
  const n = int(2, 16);
  const pair = () => {
    const a = int(0, n - 1);
    let b = int(0, n - 2);
    if (b >= a) b++;
    return [a, b];
  };

  const edges = [];
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) if (random() < 0.3) edges.push([a, b]);
  const other = shuffle(edges).map(([a, b]) => (random() < 0.5 ? [b, a] : [a, b]));
  const pad = shuffle([...Array(n).keys()]).slice(0, int(0, n));

  const single = ["H", "S", "X", "Z", "lc_rewrite", "local_complement"];
  const double = ["CZ", "CX", "add_edge", "del_edge", "toggle_edge"];
  const ops = [];
  for (let i = int(0, 80); i > 0; i--) {
    const r = random();
    if (r < 0.4) ops.push([pick(single), int(0, n - 1)]);
    else if (r < 0.8) ops.push([pick(double), ...pair()]);
    else ops.push(["measure", int(0, n - 1), int(0, 1), pick(["X", "Y", "Z"])]);
  }
  return { n, edges, other, pad, ops };
}

// |+>^n with a CZ on each edge. Each vertex in pad first gets an edge to every
// other vertex, added and removed again, which grows its neighbor set's bucket
// count without changing its contents.
function graphState(n, edges, pad) {
  const gr = new gs.GraphRegister(n);
  for (let q = 0; q < n; q++) gr.H(q);
  for (const v of pad)
    for (let w = 0; w < n; w++)
      if (w !== v) {
        gr.toggle_edge(v, w);
        gr.toggle_edge(v, w);
      }
  for (const [a, b] of edges) gr.CZ(a, b);
  return gr;
}

const sorted = (xs) => [...xs].sort((x, y) => x - y);
const snapshot = (gr) => JSON.stringify([gr.adjacency_list().map(sorted), gr.vop_list()]);

for (let seed = 0; seed < CASES; seed++) {
  const c = randomCase(rng(seed));
  const first = graphState(c.n, c.edges, []);
  const second = graphState(c.n, c.other, c.pad);
  for (const [name, ...args] of c.ops) {
    first[name](...args);
    second[name](...args);
  }
  const [a, b] = [snapshot(first), snapshot(second)];
  first.delete();
  second.delete();
  if (a !== b) {
    failures++;
    if (failures <= 5) console.error(`seed ${seed}: graphs differ\n  ${a}\n  ${b}`);
  }
}

// Measuring the center of a star in X picks the lowest-numbered leaf.
{
  const gr = graphState(6, [5, 3, 1, 4, 2].map((leaf) => [0, leaf]), []);
  gr.measure(0, 0, "X");
  const got = JSON.stringify(gr.adjacency_list().map(sorted));
  gr.delete();
  if (got !== "[[],[2,3,4,5],[1],[1],[1],[1]]") {
    failures++;
    console.error(`star X measurement gave ${got}`);
  }
}

// Errors must surface as JavaScript exceptions, not abort the module.
const gr = new gs.GraphRegister(2);
for (const bad of [() => gr.measure(9, -1, "Z"), () => gr.CZ(0, 0), () => gr.VOP(0, "QQ"), () => gr.measure(0, 2, "Z")]) {
  try {
    bad();
    failures++;
    console.error(`expected an error from ${bad}`);
  } catch (e) {
    if (!(e instanceof Error)) {
      failures++;
      console.error(`expected an Error, got ${e}`);
    }
  }
}
gr.delete();

// A seeded register repeats its random outcomes.
{
  const run = (seed) => {
    const gr = new gs.GraphRegister(4, seed);
    const out = [];
    for (let r = 0; r < 30; r++) {
      for (let q = 0; q < 4; q++) gr.H(q);
      for (let q = 0; q < 3; q++) gr.CZ(q, q + 1);
      out.push(gr.measure(r % 4, -1, "XYZ"[r % 3]));
    }
    gr.delete();
    return out.join("");
  };
  if (run(5) !== run(5)) {
    failures++;
    console.error("seeded registers gave different outcomes");
  }
  if (run(5) === run(6)) {
    failures++;
    console.error("different seeds gave the same outcomes");
  }
}

// fast_cphase: the O(d) CZ rules of arXiv:2109.10210. Same state, so with
// forced outcomes, every measurement gives the same result either way.
{
  const gr = new gs.GraphRegister(2);
  if (gr.fast_cphase !== false) {
    failures++;
    console.error("fast_cphase should default to false");
  }
  gr.fast_cphase = true;
  const copy = gr.copy();
  if (!copy.fast_cphase) {
    failures++;
    console.error("copy lost fast_cphase");
  }
  copy.delete();
  gr.delete();

  // The library-wide default reaches new registers, not existing ones.
  const before = new gs.GraphRegister(1);
  gs.set_default_fast_cphase(true);
  const after = new gs.GraphRegister(1);
  if (!gs.default_fast_cphase() || !after.fast_cphase || before.fast_cphase) {
    failures++;
    console.error("set_default_fast_cphase did not reach new registers only");
  }
  gs.set_default_fast_cphase(false);
  before.delete();
  after.delete();

  const gates = ["H", "S", "X", "Z", "lc_rewrite"];
  for (let seed = 0; seed < 200; seed++) {
    const random = rng(1000 + seed);
    const int = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
    const n = int(2, 12);
    const ops = [];
    for (let i = int(0, 120); i > 0; i--) {
      const r = random();
      const a = int(0, n - 1);
      let b = int(0, n - 2);
      if (b >= a) b++;
      if (r < 0.4) ops.push([gates[int(0, gates.length - 1)], a]);
      else if (r < 0.85) ops.push([random() < 0.5 ? "CZ" : "CX", a, b]);
      else ops.push(["measure", a, int(0, 1), "XYZ"[int(0, 2)]]);
    }
    for (let q = 0; q < n; q++) ops.push(["measure", q, int(0, 1), "XYZ"[int(0, 2)]]);
    const outcomes = [false, true].map((fast) => {
      const gr = new gs.GraphRegister(n);
      gr.fast_cphase = fast;
      const out = [];
      for (const [name, ...args] of ops) {
        const r = gr[name](...args);
        if (name === "measure") out.push(r);
      }
      gr.delete();
      return out.join("");
    });
    if (outcomes[0] !== outcomes[1]) {
      failures++;
      if (failures <= 5) console.error(`seed ${seed}: fast_cphase outcomes ${outcomes[1]} vs ${outcomes[0]}`);
    }
  }
}

function check(ok, msg) {
  if (!ok) {
    failures++;
    console.error(msg);
  }
}

// ---- Reduced and canonical forms (arXiv:2109.10210) ----
// A random state, rewritten at random with lc_rewrite (same state,
// other graph), must keep its canonical stabilizers and get the same
// canonical form. The Python tests check the same against Stim.
{
  const REDUCED = new Set(["IA", "ZA", "YB", "XB", "YC", "XC"]);
  for (let seed = 0; seed < 200; seed++) {
    const random = rng(1000 + seed);
    const c = randomCase(random);
    const gr = graphState(c.n, c.edges, []);
    for (const [name, ...args] of c.ops) {
      if (name !== "local_complement" && !name.endsWith("_edge")) gr[name](...args);
    }
    const stabs = JSON.stringify(gr.canonical_stabilizers());
    const other = gr.copy();
    for (let i = 0; i < 2 * c.n; i++) other.lc_rewrite(Math.floor(random() * c.n));
    const reduced = gr.reduced_form();
    const canon = gr.canonical_form();
    const otherCanon = other.canonical_form();
    const tag = `seed ${seed}`;
    check(reduced.is_reduced() && reduced.vop_list().every((v) => REDUCED.has(v)), `${tag}: not reduced`);
    check(canon.is_canonical() && otherCanon.is_canonical(), `${tag}: not canonical`);
    for (const r of [other, otherCanon, reduced, canon]) {
      check(JSON.stringify(r.canonical_stabilizers()) === stabs, `${tag}: state changed`);
    }
    check(snapshot(canon) === snapshot(otherCanon), `${tag}: canonical forms differ`);
    for (const r of [gr, other, otherCanon, reduced, canon]) r.delete();
  }
}

// ---- Circuit (Stim subset) ----

const REPETITION_CODE = `R 0 1 2 3 4
TICK
REPEAT 2 {
    CX 0 1 2 3
    CX 2 1 4 3
    MR 1 3
    DETECTOR(1, 0) rec[-2]
    DETECTOR(3, 0) rec[-1]
}
M 0 2 4
DETECTOR(1, 1) rec[-2] rec[-3] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-1]`;

{
  const c = new gs.Circuit(REPETITION_CODE);
  check(c.num_qubits() === 5, `num_qubits ${c.num_qubits()}`);
  check(c.num_measurements() === 7, `num_measurements ${c.num_measurements()}`);
  check(c.num_detectors() === 5, `num_detectors ${c.num_detectors()}`);
  check(c.num_observables() === 1, `num_observables ${c.num_observables()}`);
  const again = new gs.Circuit(c.str());
  check(again.equals(c), "str() does not round-trip");
  again.delete();

  // Noiseless: no detection events.
  const sampler = c.compile_detector_sampler(1);
  const rows = sampler.sample(10, { append_observables: true });
  check(rows.length === 10 && rows.every((r) => r.length === 6 && r.every((b) => b === 0)), "noiseless detectors fired");
  sampler.delete();
  c.delete();
}

{
  const c = new gs.Circuit();
  c.append("H", [0, 1]);
  c.append("DEPOLARIZE1", [0, 1], [0.3]);
  c.append("MPP", ["X0", "*", "X1", "Z0*Z1"]);
  c.append("M", ["!0", 1]);
  check(c.str() === "H 0 1\nDEPOLARIZE1(0.3) 0 1\nMPP X0*X1 Z0*Z1\nM !0 1", `append gave ${c.str()}`);

  // A seed fixes the shot.
  const a = c.simulate_shot(42);
  const b = c.simulate_shot(42);
  check(JSON.stringify(a.measurements) === JSON.stringify(b.measurements), "seeded shots differ");
  check(a.measurements.length === 4, "wrong record length");
  const reg = a.register();
  check(reg.num_qubits() === 2, "register has wrong size");
  reg.delete();
  a.delete();
  b.delete();
  const unseeded = c.simulate_shot();
  unseeded.delete();

  const m = c.compile_sampler(3);
  const shots = m.sample(5);
  check(shots.length === 5 && shots[0].length === 4, "sampler shape");
  m.delete();
  c.delete();
}

{
  // The Pauli-frame sampler gives the same samples as the native build for
  // the same seed: the checksum is the one in tests/circuit/test_frame_sampler.py
  // (sha256 of numpy.packbits of the rows).
  const { createHash } = await import("crypto");
  const c = new gs.Circuit(`H 0 2 4 6
CZ 0 1 2 3
HERALDED_ERASE(0.05) 1
HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1
Z_ERROR(0.05) 1
MPP X1*X2 Z1*Z2
X_ERROR(0.2) 4
M 4 6
CX rec[-2] 5 rec[-1] 7
DEPOLARIZE2(0.1) 5 7
E(0.1) X0 Z3
ELSE_CORRELATED_ERROR(0.2) Y3
MX(0.05) 0
M 3 5 7`);
  const s = c.compile_sampler(1234);
  const bits = s.sample(1000).flat().map(Number);
  const bytes = new Uint8Array(Math.ceil(bits.length / 8));
  bits.forEach((b, i) => {
    if (b) bytes[i >> 3] |= 0x80 >> (i & 7);
  });
  const digest = createHash("sha256").update(bytes).digest("hex");
  check(
    digest === "43f31f4046d9c39a62982a90a0fb96113db805507060f56052bc5940ffb7bdb4",
    `frame sampler checksum ${digest} differs from the native build's`,
  );
  s.delete();
  c.delete();
}

{
  // Certain errors are deterministic.
  const c = new gs.Circuit("X_ERROR(1) 0\nHERALDED_ERASE(1) 1\nM 0\nDETECTOR rec[-1]");
  const shot = c.simulate_shot(7);
  check(JSON.stringify(shot.measurements) === "[1,1]", `certain errors gave ${shot.measurements}`);
  check(JSON.stringify(shot.detectors) === "[1]", `certain detector gave ${shot.detectors}`);
  shot.delete();
  c.delete();
}

{
  // Loss: the lost qubit is cut out of the graph, its measurements are
  // erased, and errors lists what fired.
  const c = new gs.Circuit("H 0 1 2\nCZ 0 1 1 2\nHERALDED_ERASE(1) 1\nX_ERROR(1) 0\nMPP X1*X2 Z1*Z2\nM 0");
  const shot = c.simulate_shot(3);
  check(JSON.stringify(shot.erased) === "[0,1,1,0]", `erased gave ${JSON.stringify(shot.erased)}`);
  const errors = shot.errors;
  check(errors.length === 2, `expected 2 errors, got ${JSON.stringify(errors)}`);
  check(errors[0].gate === "HERALDED_ERASE" && errors[0].instruction === 2 && errors[0].measurement === 0,
        `loss event ${JSON.stringify(errors[0])}`);
  check(JSON.stringify(errors[1]) === '{"gate":"X_ERROR","instruction":3,"qubits":[0],"paulis":"X","measurement":null}',
        `X_ERROR event ${JSON.stringify(errors[1])}`);
  check(JSON.stringify(shot.flipped) === "[0,0,0,1]", `flipped gave ${JSON.stringify(shot.flipped)}`);
  check(shot.frame === "XII", `frame gave ${shot.frame}`);
  shot.delete();
  const cut = new gs.Circuit("H 0 1 2\nCZ 0 1 1 2\nHERALDED_ERASE(1) 1");
  const s2 = cut.simulate_shot(0);
  const reg = s2.register();
  check(JSON.stringify(reg.adjacency_list()) === "[[],[],[]]", `lost vertex not cut out: ${JSON.stringify(reg.adjacency_list())}`);
  reg.delete();
  s2.delete();
  cut.delete();
  c.delete();
}

for (const bad of ["NOT_A_GATE 0", "CX 0", "MPP X0*Z0", "X_ERROR(2) 0", "REPEAT 2 {\nH 0"]) {
  try {
    new gs.Circuit(bad).delete();
    check(false, `expected an error from ${JSON.stringify(bad)}`);
  } catch (e) {
    check(e instanceof Error, `expected an Error for ${JSON.stringify(bad)}, got ${e}`);
  }
}
{
  const c = new gs.Circuit("M 0\nDETECTOR rec[-2]");
  try {
    c.simulate_shot(0).delete();
    check(false, "expected a lookback error");
  } catch (e) {
    check(e instanceof Error, `expected an Error, got ${e}`);
  }
  c.delete();
}
check(gs.supported_gates().includes("HERALDED_PAULI_CHANNEL_1"), "supported_gates is missing gates");

// Classical feedback: the second qubit copies the first one's outcome.
{
  const c = new gs.Circuit("H 0\nM 0\nCX rec[-1] 1\nM 1");
  for (let seed = 0; seed < 8; seed++) {
    const shot = c.simulate_shot(seed);
    const m = shot.measurements;
    check(m[0] === m[1], `feedback: ${JSON.stringify(m)}`);
    shot.delete();
  }
  c.delete();
}

// GraphCode: the [[5,1,3]] graph code, a 5-cycle with an input joined to every vertex.
{
  const reg = new gs.GraphRegister(6);
  for (let v = 0; v < 6; v++) reg.H(v);
  for (let i = 0; i < 5; i++) {
    reg.CZ(i, (i + 1) % 5);
    reg.CZ(5, i);
  }
  const code = new gs.GraphCode(reg, [5]);
  check(code.n() === 5 && code.k() === 1, `GraphCode n, k: ${code.n()}, ${code.k()}`);
  check(JSON.stringify(code.inputs()) === "[5]" && JSON.stringify(code.qubits()) === "[0,1,2,3,4]", "GraphCode qubits");
  check(code.stabilizers().length === 4 && code.logical_x().length === 1, "GraphCode operators");
  check(code.distance() === 3 && code.distance(2) === null, `GraphCode distance ${code.distance()}`);
  check(JSON.stringify(code.logical_z()) === '["+ZZZZZ"]', `GraphCode logical_z ${code.logical_z()}`);
  check(JSON.stringify(code.canonical_logicals()) === '[["+IIZXZ"],["-IIYZY"]]',
        `GraphCode canonical_logicals ${JSON.stringify(code.canonical_logicals())}`);
  const w = code.min_weight_logical();
  check(w.replace(/[+I]/g, "").length === 3, `GraphCode min_weight_logical ${w}`);
  const enc = code.encoder_circuit();
  check(enc.str().includes("MX 5") && enc.str().includes("rec[-1]"), `encoder ${enc.str()}`);
  enc.delete();
  code.delete();
  try {
    new gs.GraphCode(reg, [7]).delete();
    check(false, "expected an error for an out-of-range input");
  } catch (e) {
    check(e instanceof Error && /out of range/.test(e.message), `expected an Error, got ${e}`);
  }
  reg.delete();
}

// GraphCode.from_edges: the pentagon (a 5-cycle, vertex 0 the input).
const PENTAGON = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]];
{
  const code = gs.GraphCode.from_edges(PENTAGON, 0);
  check(code.n() === 4 && code.k() === 1 && code.distance() === 2, `from_edges pentagon n=${code.n()}`);
  const wide = gs.GraphCode.from_edges([[0, 1]], 0, 3);
  check(wide.n() === 2, `from_edges numVertices: n=${wide.n()}`);
  wide.delete();
  try {
    gs.GraphCode.from_edges([[0, 0]], 0).delete();
    check(false, "expected an error for a self-loop");
  } catch (e) {
    check(e instanceof Error, `expected an Error, got ${e}`);
  }
  // from_circuit: the same graph state, prepared by a circuit.
  const c = new gs.Circuit("H 0 1 2 3 4\nCZ 0 1 1 2 2 3 3 4 4 0");
  const fromCircuit = gs.GraphCode.from_circuit(c, 0);
  check(JSON.stringify(fromCircuit.canonical_logicals()) === JSON.stringify(code.canonical_logicals()),
        "from_circuit and from_edges give the same code");
  fromCircuit.delete();
  gs.GraphCode.from_circuit(c, 0, 5).delete();
  c.delete();

  // LossDecoder (method "greedy"): walk the decision tree with decode(outcomes)
  // and sum the leaves, which gives the pentagon's success polynomials.
  const exact = (dec, eta) => {
    const walk = (outcomes) => {
      const d = dec.decode(outcomes);
      if (d.finished) return d.success ? 1 : 0;
      return eta * walk([...outcomes, true]) + (1 - eta) * walk([...outcomes, false]);
    };
    return walk([]);
  };
  const eta = 0.7;
  for (const basis of ["X", "Y", "Z", "arbitrary"]) {
    const dec = new gs.LossDecoder(code, basis);
    check(dec.method() === "greedy" && dec.basis() === basis && dec.transmission() === null, `LossDecoder ${basis}`);
    const want = basis === "arbitrary" ? 4 * eta ** 3 - 3 * eta ** 4 : 2 * eta ** 2 - eta ** 4;
    const got = exact(dec, eta);
    check(Math.abs(got - want) < 1e-12, `pentagon ${basis}: ${got} vs ${want}`);
    check(dec.loss_distance() === 2 && dec.loss_distance(1) === null, `loss_distance ${basis}: ${dec.loss_distance()}`);

    const start = dec.decode();
    check(!start.finished && start.success === null && start.next !== null, `decode() ${JSON.stringify(start)}`);
    const yes = [];
    let all = dec.decode(yes);
    while (!all.finished) all = dec.decode(yes.concat([true])), yes.push(true);
    check(all.finished && all.success, `decode all there: ${JSON.stringify(all)}`);
    if (basis === "arbitrary") {
      check(all.strategy !== null && all.logical_operator === null, "arbitrary strategy");
    } else {
      check(typeof all.logical_operator === "string", "Pauli logical operator");
      const bits = all.measured.map(() => 0);
      const v = dec.logical_outcome(yes, bits);
      check(v === 0 || v === 1, `logical_outcome ${v}`);
    }

    // Monte Carlo: reproducible in batches, shot i replayed by sample_shot.
    const shots = dec.sample_shots(eta, 300, 11);
    check(shots instanceof Uint8Array && shots.length === 300, "sample_shots type");
    const parts = [0, 100, 200].flatMap((first) => [...dec.sample_shots(eta, 100, 11, first)]);
    check(JSON.stringify([...shots]) === JSON.stringify(parts), "sample_shots batches");
    for (const i of [0, 7, 299]) {
      check(dec.sample_shot(eta, 11, i).success === Boolean(shots[i]), `sample_shot ${i}`);
    }
    const rate = shots.reduce((a, b) => a + b, 0) / shots.length;
    check(Math.abs(rate - want) < 0.1, `sample_shots rate ${rate} vs ${want}`);
    check(dec.sample_shots(1, 10, 0).every((b) => b === 1) && dec.sample_shots(0, 10, 0).every((b) => b === 0),
          "sample_shots at 0 and 1");
    dec.delete();
  }
  const ranked = new gs.LossDecoder(code, "Z", 0, [0.9, 0.5, 0.7, 0.6]);
  check(JSON.stringify(ranked.transmission()) === "[0.9,0.5,0.7,0.6]", "per-qubit transmission");
  ranked.sample([0.9, 0.5, 0.7, 0.6], 3);
  ranked.delete();
  for (const bad of [() => new gs.LossDecoder(code, "W"), () => new gs.LossDecoder(code, "Z", 0, [0.5])]) {
    try {
      bad().delete();
      check(false, "expected an error");
    } catch (e) {
      check(e instanceof Error, `expected an Error, got ${e}`);
    }
  }
  code.delete();
}

// LC equivalence: a local complementation keeps the LC class, and lc_operation
// gives the local Cliffords that undo it.
{
  const a = new gs.GraphRegister(5);
  for (let v = 0; v < 5; v++) a.H(v);
  for (const [x, y] of PENTAGON) a.CZ(x, y);
  const c = a.copy();
  c.local_complement(2);
  check(a.lc_equivalent(c), "LC: a local complementation keeps the class");
  const ops = a.lc_operation(c);
  check(Array.isArray(ops) && ops.length === 5 && ops.every((o) => /^[IXYZ][A-F]$/.test(o)), `lc_operation ${ops}`);
  const d = a.copy();
  ops.forEach((o, v) => d.VOP(v, o));
  check(JSON.stringify(d.canonical_stabilizers()) === JSON.stringify(c.canonical_stabilizers()),
        "applying lc_operation gives the other state");
  const line = new gs.GraphRegister(5);
  for (let v = 0; v < 5; v++) line.H(v);
  for (let v = 0; v < 4; v++) line.CZ(v, v + 1);
  check(!a.lc_equivalent(line) && a.lc_operation(line) === null, "LC: cycle and line differ");
  check(a.lc_sequence(line) === null, "lc_sequence: cycle and line differ");
  const seq = a.lc_sequence(c);
  check(Array.isArray(seq) && seq.length <= 10, `lc_sequence ${seq}`);
  const e = a.copy();
  for (const v of seq) e.local_complement(v);
  check(JSON.stringify(e.adjacency_list()) === JSON.stringify(c.adjacency_list()), "lc_sequence gives the other graph");
  e.delete();
  for (const r of [a, c, d, line]) r.delete();
}

// Split decomposition: a ring of five with a leaf is a star and a prime ring.
{
  const a = new gs.GraphRegister(6);
  for (const [x, y] of [...PENTAGON, [0, 5]]) a.add_edge(x, y);
  for (const method of [undefined, "incremental", "edge_tests"]) {
    const d = method ? a.split_decomposition(method) : a.split_decomposition();
    const nodes = d.nodes();
    check(d.num_qubits() === 6 && JSON.stringify(nodes.map((x) => [x.kind, x.vertices, x.center])) ===
          '[["star",[0,5,6],0],["prime",[1,2,3,4,7],null]]', `split nodes ${JSON.stringify(nodes)}`);
    check(JSON.stringify(nodes[0].edges) === "[[0,5],[0,6]]" && nodes[1].edges.length === 5, "split edges");
    check(JSON.stringify([d.marker_pairs(), d.splits()]) === "[[[6,7]],[[0,5]]]", "marker pairs and splits");
    check(!d.is_prime() && !d.is_distance_hereditary(), "neither prime nor distance-hereditary");
    const b = d.recompose();
    check(JSON.stringify(a.adjacency_list()) === JSON.stringify(b.adjacency_list()), "recompose gives the graph");
    b.delete();
    d.delete();
  }
  try {
    a.split_decomposition("other").delete();
    check(false, "expected an error");
  } catch (e) {
    check(e instanceof Error, `expected an Error, got ${e}`);
  }
  a.delete();
}

// These gates are products of H and S, applied left to right.
for (const [gate, word] of [["Y", "XZ"], ["S_DAG", "SSS"], ["SQRT_X", "HSH"], ["SQRT_X_DAG", "SHS"], ["SQRT_Y", "SSH"], ["SQRT_Y_DAG", "HSS"]]) {
  const a = new gs.GraphRegister(1), b = new gs.GraphRegister(1);
  a[gate](0);
  for (const g of word) b[g](0);
  check(a.vop_list()[0] === b.vop_list()[0], `${gate} is ${word}`);
  a.delete();
  b.delete();
}

if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log(`WebAssembly build: graph independent of insertion order in all ${CASES} random cases; Circuit, GraphCode, LossDecoder, LC and split decomposition checks passed`);
