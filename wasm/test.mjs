// Tests for the WebAssembly build. Run after wasm/build.sh:  node wasm/test.mjs
//
// The stored graph must not depend on hash-set order (see
// tests/test_neighbor_order.py, which checks the Python build the same way):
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

  const single = ["H", "S", "X", "Z", "invert_neighborhood", "local_complementation"];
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

if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log(`WebAssembly build: graph independent of insertion order in all ${CASES} random cases`);
