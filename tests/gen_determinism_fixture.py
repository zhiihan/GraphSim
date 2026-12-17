"""Generate tests/fixtures/determinism.json.

Random circuits (gates, forced measurements, edge edits, local
complementations) and the exact graph and vertex operators they produce.
The same file is checked by the Python tests (test_determinism.py) and the
WebAssembly tests (wasm/test.mjs), so every build must give identical results,
not just equivalent states.

Only regenerate when a change to the simulator is meant to change results:

    uv run python tests/gen_determinism_fixture.py
"""

import json
import random
from pathlib import Path

import graphsim

OUT = Path(__file__).parent / "fixtures" / "determinism.json"

SINGLE = ["H", "S", "X", "Z", "invert_neighborhood", "local_complementation"]
PAIR = ["CZ", "CX", "add_edge", "del_edge", "toggle_edge"]


def random_circuit(rng: random.Random) -> tuple[int, list[list]]:
    n = rng.randint(2, 12)
    ops: list[list] = []
    for _ in range(rng.randint(5, 60)):
        r = rng.random()
        if r < 0.4:
            ops.append([rng.choice(SINGLE), rng.randrange(n)])
        elif r < 0.8:
            a, b = rng.sample(range(n), 2)
            ops.append([rng.choice(PAIR), a, b])
        else:
            ops.append(
                ["measure", rng.randrange(n), rng.randint(0, 1), rng.choice("XYZ")]
            )
    return n, ops


def run(n: int, ops: list[list]) -> graphsim.GraphRegister:
    gr = graphsim.GraphRegister(n)
    for q in range(n):
        gr.H(q)
    for op in ops:
        getattr(gr, op[0])(*op[1:])
    return gr


def main(count: int = 400, seed: int = 2026) -> None:
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        n, ops = random_circuit(rng)
        gr = run(n, ops)
        cases.append(
            {
                "n": n,
                "ops": ops,
                "adjacency": [sorted(a) for a in gr.adjacency_list()],
                "vops": gr.vop_list(),
            }
        )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(cases, separators=(",", ":")) + "\n")
    print(f"Wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
