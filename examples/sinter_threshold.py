"""Surface code threshold, sampled with GraphSim and decoded with pymatching.

Runs rotated surface codes of distance 3, 5 and 7 through
graphsim_sinter.adaptive_collect, with progress bars, and prints the logical
error rates.

    pip install "graphstatesim[sinter]"
    python examples/sinter_threshold.py

Any sinter decoder works: add "fusion_blossom" (pip install fusion-blossom)
or your own sinter.Decoder to the decoders list.
"""

import sinter
import stim

from graphsim_sinter import adaptive_collect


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
    stats = adaptive_collect(
        list(tasks()),
        decoders=["pymatching"],
        max_shots=1_000_000,
        max_errors=2_000,
        checkpoint_path="sinter_threshold.csv",
    )
    for s in stats:
        d, p = s.json_metadata["d"], s.json_metadata["p"]
        print(
            f"d={d} p={p:.3f} {s.decoder:20} {s.errors:5} / {s.shots:8} = {s.errors / s.shots:.5f}"
        )


if __name__ == "__main__":  # worker processes import this file too
    main()
