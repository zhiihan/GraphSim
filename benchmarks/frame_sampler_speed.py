"""Time GraphSim's Pauli-frame samplers against Stim's.

Prints the table in docs/reference/sampler-validation.md: milliseconds for 100,000 shots
(best of 7) on circuits from stim.Circuit.generated at noise 1e-3.

    uv run python benchmarks/frame_sampler_speed.py
"""

import time

import stim

import graphsim

SHOTS = 100_000
P = 1e-3
NOISE = {
    "after_clifford_depolarization": P,
    "before_measure_flip_probability": P,
    "after_reset_flip_probability": P,
}
CASES = {
    "Repetition code, d = 25, 25 rounds": stim.Circuit.generated(
        "repetition_code:memory", distance=25, rounds=25, **NOISE
    ),
    "Rotated surface code, d = 5, 5 rounds": stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        before_round_data_depolarization=P,
        **NOISE,
    ),
    "Rotated surface code, d = 11, 11 rounds": stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=11,
        rounds=11,
        before_round_data_depolarization=P,
        **NOISE,
    ),
    "Colour code, d = 7, 7 rounds": stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=7,
        rounds=7,
        before_round_data_depolarization=P,
        **NOISE,
    ),
}


def best_ms(f, reps=7):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


print(
    "| Circuit | Qubits | Measurements | GraphSim | GraphSim, `bit_packed=True` | Stim "
    "| Stim, `bit_packed=True` | GraphSim detectors | Stim detectors | GraphSim compile |"
)
print("|---|---|---|---|---|---|---|---|---|---|")


def row(name, sc):
    gc = graphsim.Circuit(str(sc))
    t0 = time.perf_counter()
    gs = gc.compile_sampler(seed=1)
    compile_ms = (time.perf_counter() - t0) * 1e3
    ss = sc.compile_sampler(seed=1)
    gd = gc.compile_detector_sampler(seed=1)
    sd = sc.compile_detector_sampler(seed=1)
    times = [
        best_ms(lambda: gs.sample(SHOTS)),
        best_ms(lambda: gs.sample(SHOTS, bit_packed=True)),
        best_ms(lambda: ss.sample(SHOTS)),
        best_ms(lambda: ss.sample(SHOTS, bit_packed=True)),
        best_ms(lambda: gd.sample(SHOTS)),
        best_ms(lambda: sd.sample(SHOTS)),
        compile_ms,
    ]
    cells = " | ".join(f"{t:.0f}" for t in times)
    return f"| {name} | {sc.num_qubits} | {sc.num_measurements} | {cells} |"


for name, sc in CASES.items():
    print(row(name, sc), flush=True)
