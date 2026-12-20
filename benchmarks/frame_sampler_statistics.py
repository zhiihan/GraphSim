"""Compare the Pauli-frame sampler's statistics with exact simulation and Stim.

Draws the charts in docs/reference/sampler-validation.md and prints the numbers quoted there:

1. Outcome patterns of a noisy fusion circuit: exact per-shot simulation
   (Circuit.simulate_shot), the frame sampler and Stim.
2. Detector rates and pairwise co-firing on a noisy d = 5 surface code,
   against Stim.
3. Detector correlation matrices on a noisy d = 3 surface code, against
   Stim, with two independent Stim runs as the noise baseline.

Run from the repository root (takes about a minute):

    uv run --with matplotlib python benchmarks/frame_sampler_statistics.py [OUT_DIR]

OUT_DIR defaults to docs/images/frame-sampler.
"""

import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import stim
from matplotlib.colors import LinearSegmentedColormap

import graphsim

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images/frame-sampler")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": "#191919",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def patterns(rows):
    return Counter("".join("1" if b else "0" for b in r) for r in rows)


def max_z(a, b, n):
    """Largest gap between two pattern counts, in standard errors."""
    worst = 0.0
    for k in set(a) | set(b):
        p = (a[k] + b[k]) / (2 * n)
        sigma = math.sqrt(p * (1 - p) * 2 / n)
        worst = max(worst, abs(a[k] - b[k]) / n / sigma)
    return worst


def fusion_patterns(shots=50_000):
    text = (
        "H 0 2\nCZ 0 1 2 3\nHERALDED_ERASE(0.05) 1\n"
        "HERALDED_PAULI_CHANNEL_1(0.25, 0, 0, 0.25) 1\n"
        "Z_ERROR(0.05) 1\nMPP X1*X2 Z1*Z2\nMX 0\nM 3"
    )
    c = graphsim.Circuit(text)
    exact = patterns(c.simulate_shot(s).measurements for s in range(shots))
    frame = patterns(c.compile_sampler(seed=1).sample(shots))
    theirs = patterns(stim.Circuit(text).compile_sampler(seed=1).sample(shots))
    keys = sorted(set(exact) | set(frame) | set(theirs), key=lambda k: -exact[k])
    x = np.arange(len(keys))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    series = [
        (exact, "Exact (simulate_shot)", BLUE),
        (frame, "Frame sampler", ORANGE),
        (theirs, "Stim", AQUA),
    ]
    for i, (d, label, color) in enumerate(series):
        ax.bar(
            x + (i - 1) * w,
            [d[k] / shots for k in keys],
            w * 0.9,
            color=color,
            label=label,
        )
    ax.set_xticks(x, keys, rotation=60, family="monospace", fontsize=8)
    ax.set_ylabel("Fraction of shots")
    ax.set_xlabel("Outcome pattern (herald, herald, XX, ZZ, MX 0, M 3)")
    ax.set_title(
        f"Fusion with loss and distinguishability noise: all {len(keys)} outcome "
        f"patterns, {shots:,} shots each",
        loc="left",
        fontsize=10,
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fusion-patterns.png")
    plt.close(fig)
    print(
        f"Fusion: {len(keys)} patterns; largest gap in standard errors: "
        f"frame vs exact {max_z(frame, exact, shots):.1f}, "
        f"frame vs Stim {max_z(frame, theirs, shots):.1f}, "
        f"exact vs Stim {max_z(exact, theirs, shots):.1f}"
    )


def noisy_surface_code(distance, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p,
    )


def surface_code_rates_and_pairs(shots=200_000):
    sc = noisy_surface_code(5, 0.005)
    gs = graphsim.Circuit(str(sc)).compile_detector_sampler(seed=7)
    ours = gs.sample(shots, append_observables=True).astype(np.float32)
    theirs = sc.compile_detector_sampler(seed=7).sample(shots, append_observables=True)
    theirs = theirs.astype(np.float32)
    ra, rb = ours.mean(0), theirs.mean(0)
    upper = np.triu_indices(len(ra), 1)
    pa = (ours.T @ ours / shots)[upper]
    pb = (theirs.T @ theirs / shots)[upper]
    r = (ra + rb) / 2
    z_rate = np.abs(ra - rb) / np.sqrt(r * (1 - r) * 2 / shots)
    pm = (pa + pb) / 2
    cofire = pm > 0
    z_pair = np.abs(pa - pb)[cofire] / np.sqrt(pm * (1 - pm) * 2 / shots)[cofire]
    n_det = len(ra) - 1

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    ax = axs[0]
    lim = [0, max(ra.max(), rb.max()) * 1.05]
    ax.plot(lim, lim, color="#999999", lw=1, zorder=1)
    ax.scatter(
        rb[:-1],
        ra[:-1],
        s=14,
        color=BLUE,
        edgecolor="white",
        lw=0.5,
        zorder=2,
        label="Detector",
    )
    ax.scatter(
        rb[-1:],
        ra[-1:],
        s=40,
        color=ORANGE,
        edgecolor="white",
        lw=0.8,
        zorder=3,
        label="Logical observable",
    )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Stim: firing rate")
    ax.set_ylabel("GraphSim frame sampler: firing rate")
    ax.set_title(
        f"Detector rates ({n_det} detectors + observable)", loc="left", fontsize=10
    )
    ax.legend(frameon=False, loc="upper left")
    ax = axs[1]
    ax.plot([5e-4, 0.1], [5e-4, 0.1], color="#999999", lw=1, zorder=1)
    ax.scatter(pb[cofire], pa[cofire], s=4, color=BLUE, alpha=0.4, lw=0, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e-4, 0.1)
    ax.set_ylim(5e-4, 0.1)
    ax.set_aspect("equal")
    ax.set_xlabel("Stim: P(both fire)")
    ax.set_ylabel("GraphSim frame sampler: P(both fire)")
    ax.set_title(
        f"Pairs firing together ({cofire.sum():,} pairs that ever co-fire)",
        loc="left",
        fontsize=10,
    )
    fig.suptitle(
        f"Rotated surface code, d = 5, 5 rounds, noise 0.005, {shots:,} shots each",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "surface-code-rates-pairs.png")
    plt.close(fig)
    print(
        f"Surface code d=5: {n_det} detectors, largest rate gap {z_rate[:-1].max():.1f} SE; "
        f"observable {ra[-1]:.4f} (GraphSim) vs {rb[-1]:.4f} (Stim); "
        f"{cofire.sum()} co-firing pairs, largest gap {z_pair.max():.1f} SE"
    )


def correlations(sampler, shots):
    c = np.corrcoef(sampler.sample(shots).T.astype(float))
    np.fill_diagonal(c, np.nan)
    return c


def surface_code_correlations(shots=200_000):
    sc = noisy_surface_code(3, 0.01)
    ca = correlations(graphsim.Circuit(str(sc)).compile_detector_sampler(seed=3), shots)
    cb = correlations(sc.compile_detector_sampler(seed=3), shots)
    cc = correlations(sc.compile_detector_sampler(seed=4), shots)
    v = np.nanmax(np.abs(np.concatenate([ca.ravel(), cb.ravel()])))
    div = LinearSegmentedColormap.from_list("div", [ORANGE, "#f4f4f4", BLUE])
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), dpi=150)
    panels = [
        (ca, "GraphSim frame sampler"),
        (cb, "Stim"),
        (ca - cb, "Difference (GraphSim - Stim)"),
    ]
    for ax, (m, title) in zip(axs, panels, strict=True):
        im = ax.imshow(m, cmap=div, vmin=-v, vmax=v)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Detector")
        ax.set_ylabel("Detector")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label="Pearson correlation (diagonal blank)")
    fig.suptitle(
        f"Detector correlations, rotated surface code d = 3, 3 rounds, noise 0.01, {shots:,} shots each",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.savefig(OUT / "surface-code-correlations.png", bbox_inches="tight")
    plt.close(fig)
    print(
        f"Surface code d=3: {len(ca)} detectors, largest correlation {v:.3f}; "
        f"largest difference GraphSim vs Stim {np.nanmax(np.abs(ca - cb)):.4f}, "
        f"Stim vs Stim (other seed) {np.nanmax(np.abs(cb - cc)):.4f}"
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fusion_patterns()
    surface_code_rates_and_pairs()
    surface_code_correlations()
