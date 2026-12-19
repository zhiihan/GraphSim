"""Surface code threshold, sampled with GraphSim and decoded with pymatching.

Compares GraphSim's sampler ("graphsim+pymatching") with sinter's usual Stim
sampler ("pymatching") on rotated surface codes of distance 3, 5 and 7.

    pip install graphstatesim sinter pymatching
    python examples/sinter_threshold.py

The samplers live in graphsim_sinter.py, a module next to this file, because
sinter's worker processes import them by module name.
"""

import graphsim_sinter
import sinter
import stim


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


def main():
    stats = sinter.collect(
        num_workers=4,
        tasks=tasks(),
        decoders=["graphsim+pymatching", "pymatching"],
        custom_decoders=graphsim_sinter.graphsim_decoders(["pymatching"]),
        max_shots=1_000_000,
        max_errors=2_000,
    )
    for s in sorted(
        stats, key=lambda s: (s.json_metadata["d"], s.json_metadata["p"], s.decoder)
    ):
        d, p = s.json_metadata["d"], s.json_metadata["p"]
        print(
            f"d={d} p={p:.3f} {s.decoder:20} {s.errors:5} / {s.shots:8} = {s.errors / s.shots:.5f}"
        )


if __name__ == "__main__":  # sinter's worker processes import this file too
    main()
