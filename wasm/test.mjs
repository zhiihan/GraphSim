// Checks the WebAssembly build against tests/fixtures/determinism.json, the
// same fixture the Python tests check, so both builds must give identical
// graphs. Run after wasm/build.sh:  node wasm/test.mjs
import { readFileSync } from "node:fs";
import createGraphSim from "./dist/graphsim.mjs";

const cases = JSON.parse(readFileSync(new URL("../tests/fixtures/determinism.json", import.meta.url)));
const gs = await createGraphSim();

let failures = 0;
cases.forEach((c, i) => {
  const gr = new gs.GraphRegister(c.n);
  for (let q = 0; q < c.n; q++) gr.H(q);
  for (const [name, ...args] of c.ops) gr[name](...args);
  const adjacency = gr.adjacency_list();
  const vops = gr.vop_list();
  gr.delete();
  if (JSON.stringify(adjacency) !== JSON.stringify(c.adjacency) || JSON.stringify(vops) !== JSON.stringify(c.vops)) {
    failures++;
    if (failures <= 5) console.error(`case ${i} differs:\n  expected ${JSON.stringify(c.adjacency)} ${JSON.stringify(c.vops)}\n  got      ${JSON.stringify(adjacency)} ${JSON.stringify(vops)}`);
  }
});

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
console.log(`WebAssembly build matches all ${cases.length} fixture cases`);
