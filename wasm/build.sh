#!/usr/bin/env bash
# Compile GraphSim to WebAssembly with Emscripten.
# Requires em++ on PATH (https://emscripten.org/docs/getting_started/).
# Output: wasm/dist/graphsim.mjs (ES module, .wasm embedded) and graphsim.d.mts.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/src"
OUT="$ROOT/wasm/dist"
mkdir -p "$OUT"
cd "$OUT"

# -DNDEBUG matches the Python wheels (release build, asserts off).
# -fexceptions lets the circuit parser's errors reach JavaScript as Errors.
# -msimd128 lets the compiler use WebAssembly SIMD for the bitset row XORs
# of local complementation (src/neighborset.h). Supported since Chrome 91,
# Firefox 89, Safari 16.4 and Node 16.4.
em++ -O3 -std=c++17 -DNDEBUG -fexceptions -msimd128 \
  -I "$SRC" \
  "$SRC/bindings_wasm.cpp" "$SRC/circuit.cpp" "$SRC/graphcode.cpp" "$SRC/graphsim.cpp" "$SRC/lc_equivalence.cpp" "$SRC/loccliff.cpp" "$SRC/loss_decoder.cpp" "$SRC/loss_linear.cpp" "$SRC/loss_state.cpp" "$SRC/stabilizer.cpp" \
  -lembind \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createGraphSim \
  -sSINGLE_FILE=1 -sALLOW_MEMORY_GROWTH=1 \
  -sENVIRONMENT=web,worker,node \
  --emit-tsd graphsim.d.mts \
  -o graphsim.mjs

echo "Built $OUT/graphsim.mjs"
