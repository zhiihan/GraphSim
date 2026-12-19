"""Sample with GraphSim, decode with sinter.

Sinter normally samples with Stim, then decodes. GraphSimSampler is a
sinter.Sampler that samples detection events with GraphSim's Pauli-frame
detector sampler instead, then hands them to any sinter decoder: one of
sinter's built-in decoders by name ("pymatching", "fusion_blossom", ...) or
your own sinter.Decoder. The decoder sees only the circuit's detector error
model and the detection events, as with sinter's own sampler.

This file is not part of the graphsim package: it uses only graphsim's public
API, so copy it next to your own scripts, or put this folder on the path.

    import graphsim_sinter
    sinter.collect(
        tasks=...,
        decoders=["graphsim+pymatching"],
        custom_decoders=graphsim_sinter.graphsim_decoders(),
    )

A new decoder needs no change here: pass GraphSimSampler(MyDecoder()), or
graphsim_decoders(extra={"mine": MyDecoder()}), which names it "graphsim+mine".

From sinter's command line, with this folder on PYTHONPATH:

    sinter collect --circuits d3.stim --decoders graphsim+pymatching \\
        --custom_decoders_module_function graphsim_sinter:graphsim_decoders \\
        --processes 4 --max_shots 1000000 --save_resume_filepath stats.csv

Run this file for a small surface code threshold, against sinter's own
Stim sampler:

    pip install graphstatesim sinter pymatching
    python examples/graphsim_sinter.py
"""

from __future__ import annotations

import collections
import pathlib
import tempfile
import time
from collections.abc import Mapping

import numpy as np
import sinter
import stim

import graphsim

__all__ = ["DECODER_PREFIX", "GraphSimSampler", "graphsim_decoders"]

#: Prefix of the decoder names that graphsim_decoders gives sinter.
DECODER_PREFIX = "graphsim+"


def _resolve_decoder(decoder: str | sinter.Decoder) -> sinter.Decoder:
    if isinstance(decoder, str):
        try:
            return sinter.BUILT_IN_DECODERS[decoder]
        except KeyError:
            names = ", ".join(sorted(sinter.BUILT_IN_DECODERS))
            raise ValueError(
                f"Unknown sinter decoder {decoder!r}. Built in: {names}."
            ) from None
    if not isinstance(decoder, sinter.Decoder):
        raise TypeError(
            f"Expected a decoder name or a sinter.Decoder, got {type(decoder).__name__}."
        )
    return decoder


class GraphSimSampler(sinter.Sampler):
    """A sinter sampler: GraphSim's frame sampler, then a sinter decoder.

    Args:
        decoder: The name of one of sinter's built-in decoders (see
            ``sinter.BUILT_IN_DECODERS``), or any ``sinter.Decoder``.
        count_detection_events: Add ``detection_events`` and
            ``detectors_checked`` to the custom counts, as sinter's
            ``--count_detection_events`` does.
        count_observable_error_combos: Count which observables were
            mispredicted, as sinter's ``--count_observable_error_combos`` does.

    Each compiled sampler takes a fresh random seed, so sinter's worker
    processes never repeat each other's shots.
    """

    def __init__(
        self,
        decoder: str | sinter.Decoder = "pymatching",
        *,
        count_detection_events: bool = False,
        count_observable_error_combos: bool = False,
    ):
        self.decoder = _resolve_decoder(decoder)
        self.count_detection_events = count_detection_events
        self.count_observable_error_combos = count_observable_error_combos

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        return _CompiledGraphSimSampler(self, task)


def graphsim_decoders(
    names: tuple[str, ...] | list[str] = ("pymatching",),
    *,
    extra: Mapping[str, sinter.Decoder] | None = None,
    **options,
) -> dict[str, GraphSimSampler]:
    """Samplers to pass to ``sinter.collect(custom_decoders=...)``.

    Returns ``{"graphsim+<name>": GraphSimSampler(<decoder>)}`` for each
    built-in decoder in names and each decoder in extra, so tasks can pick
    them with ``decoders=["graphsim+pymatching"]``. Options are passed on to
    :class:`GraphSimSampler`.
    """
    out = {DECODER_PREFIX + name: GraphSimSampler(name, **options) for name in names}
    for name, decoder in (extra or {}).items():
        out[DECODER_PREFIX + name] = GraphSimSampler(decoder, **options)
    return out


class _FileDecoder(sinter.CompiledDecoder):
    """Runs a decoder that only implements decode_via_files."""

    def __init__(self, decoder: sinter.Decoder, dem):
        self.decoder = decoder
        self.dem = dem
        self.num_dets = dem.num_detectors
        self.num_obs = dem.num_observables

    def decode_shots_bit_packed(
        self, *, bit_packed_detection_event_data: np.ndarray
    ) -> np.ndarray:
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "tmp").mkdir()
            self.dem.to_file(d / "dem.dem")
            bit_packed_detection_event_data.tofile(d / "dets.b8")
            num_shots = bit_packed_detection_event_data.shape[0]
            self.decoder.decode_via_files(
                num_shots=num_shots,
                num_dets=self.num_dets,
                num_obs=self.num_obs,
                dem_path=d / "dem.dem",
                dets_b8_in_path=d / "dets.b8",
                obs_predictions_b8_out_path=d / "obs.b8",
                tmp_dir=d / "tmp",
            )
            num_bytes = (self.num_obs + 7) // 8
            predictions = np.fromfile(
                d / "obs.b8", dtype=np.uint8, count=num_shots * num_bytes
            )
            return predictions.reshape((num_shots, num_bytes))


def _detector_error_model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    # The same fallbacks sinter.collect uses when a task has no model.
    try:
        return circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
    except ValueError:
        try:
            return circuit.detector_error_model(approximate_disjoint_errors=True)
        except ValueError:
            return circuit.detector_error_model(
                approximate_disjoint_errors=True, flatten_loops=True
            )


class _CompiledGraphSimSampler(sinter.CompiledSampler):
    def __init__(self, parent: GraphSimSampler, task: sinter.Task):
        self.parent = parent
        self.task = task
        circuit = (
            task.circuit
            if task.circuit is not None
            else stim.Circuit.from_file(task.circuit_path)
        )
        self.sampler = graphsim.Circuit(str(circuit)).compile_detector_sampler()
        dem = task.detector_error_model
        if dem is None:
            dem = _detector_error_model(circuit)
        try:
            self.decoder = parent.decoder.compile_decoder_for_dem(dem=dem)
        except NotImplementedError:
            self.decoder = _FileDecoder(parent.decoder, dem)
        self.num_dets = circuit.num_detectors
        self.num_obs = circuit.num_observables

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()
        shots = max(1, suggested_shots)
        dets, obs = self.sampler.sample(
            shots, separate_observables=True, bit_packed=True
        )
        counts = collections.Counter()
        if self.parent.count_detection_events:
            counts["detectors_checked"] += self.num_dets * shots
            counts["detection_events"] += int(np.unpackbits(dets).sum())

        discards = 0
        if self.task.postselection_mask is not None:
            discard = np.any(dets & self.task.postselection_mask, axis=1)
            discards += int(np.count_nonzero(discard))
            dets, obs = dets[~discard], obs[~discard]

        predictions = self.decoder.decode_shots_bit_packed(
            bit_packed_detection_event_data=dets
        )
        predictions = np.asarray(predictions, dtype=np.uint8)
        if predictions.shape[0] != dets.shape[0] or predictions.shape[1] not in (
            obs.shape[1],
            obs.shape[1] + 1,
        ):
            raise ValueError(
                f"Decoder returned predictions of shape {predictions.shape}, not ({dets.shape[0]}, {obs.shape[1]})."
            )

        # As in sinter: an extra prediction byte that isn't 0 discards the shot.
        if predictions.shape[1] == obs.shape[1] + 1:
            keep = predictions[:, -1] == 0
            discards += int(np.count_nonzero(~keep))
            predictions, obs = predictions[keep, :-1], obs[keep]
        if self.task.postselected_observables_mask is not None:
            discard = np.any(
                (obs ^ predictions) & self.task.postselected_observables_mask, axis=1
            )
            discards += int(np.count_nonzero(discard))
            predictions, obs = predictions[~discard], obs[~discard]

        wrong = obs ^ predictions
        failed = np.any(wrong, axis=1)
        if self.parent.count_observable_error_combos:
            for row in wrong[failed]:
                mistakes = np.unpackbits(row, count=self.num_obs, bitorder="little")
                counts["obs_mistake_mask=" + "".join("_E"[b] for b in mistakes)] += 1

        return sinter.AnonTaskStats(
            shots=shots,
            errors=int(np.count_nonzero(failed)),
            discards=discards,
            seconds=time.monotonic() - t0,
            custom_counts=counts,
        )


def _surface_code_tasks():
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


if __name__ == "__main__":  # sinter starts worker processes
    stats = sinter.collect(
        num_workers=4,
        tasks=_surface_code_tasks(),
        decoders=["graphsim+pymatching", "pymatching"],  # "pymatching": Stim's sampler
        custom_decoders=graphsim_decoders(),
        max_shots=1_000_000,
        max_errors=2_000,
    )
    for s in sorted(
        stats, key=lambda s: (s.json_metadata["d"], s.json_metadata["p"], s.decoder)
    ):
        rate = s.errors / s.shots
        print(
            f"d={s.json_metadata['d']} p={s.json_metadata['p']:.3f} {s.decoder:20} "
            f"{s.errors:5} / {s.shots:8} = {rate:.5f}"
        )
