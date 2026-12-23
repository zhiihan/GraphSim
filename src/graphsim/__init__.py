from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from graphsim._core import (
    Circuit,
    CircuitInstruction,
    CircuitRepeatBlock,
    CompiledDetectorSampler,
    CompiledMeasurementSampler,
    ConcatenatedCode,
    ConcatenatedDecoder,
    FusionBasis,
    FusionDecoder,
    GateTarget,
    GraphCode,
    GraphRegister,
    LocCliffOp,
    LossDecoder,
    NoiseEvent,
    ShotResult,
    SplitDecomposition,
    SplitNode,
    StabilizerGraph,
    VopGraph,
    ZxGraph,
    __doc__,
    default_fast_cphase,
    repr_mode,
    set_default_fast_cphase,
    set_repr_mode,
    supported_gates,
    target_combiner,
    target_inv,
    target_pauli,
    target_rec,
    target_x,
    target_y,
    target_z,
)
from graphsim._draw import draw
from graphsim._graphs import graph_code_from_graph

try:
    __version__ = version("graphstatesim")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "unknown"

# The sinter adapters (sinter, stim and a decoder) load on first use, so
# ``import graphsim`` stays light. graphsim.circuit is the Stim-style QEC side.
_LOSS_SINTER_NAMES = ("LossTask", "loss_circuit", "loss_decoders")
_FUSION_SINTER_NAMES = ("FusionTask", "fusion_decoders")


def __getattr__(name: str):
    if name in _LOSS_SINTER_NAMES:
        from graphsim._sinter import _loss

        return getattr(_loss, name)
    if name in _FUSION_SINTER_NAMES:
        from graphsim._sinter import _fusion

        return getattr(_fusion, name)
    if name == "circuit":
        import graphsim.circuit

        return graphsim.circuit
    raise AttributeError(f"module 'graphsim' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_LOSS_SINTER_NAMES, *_FUSION_SINTER_NAMES, "circuit"])


__all__ = [
    *_LOSS_SINTER_NAMES,
    *_FUSION_SINTER_NAMES,
    "Circuit",
    "CircuitInstruction",
    "CircuitRepeatBlock",
    "CompiledDetectorSampler",
    "CompiledMeasurementSampler",
    "ConcatenatedCode",
    "ConcatenatedDecoder",
    "FusionBasis",
    "FusionDecoder",
    "GateTarget",
    "GraphCode",
    "GraphRegister",
    "LocCliffOp",
    "LossDecoder",
    "NoiseEvent",
    "ShotResult",
    "SplitDecomposition",
    "SplitNode",
    "StabilizerGraph",
    "VopGraph",
    "ZxGraph",
    "__doc__",
    "__version__",
    "default_fast_cphase",
    "draw",
    "graph_code_from_graph",
    "repr_mode",
    "set_default_fast_cphase",
    "set_repr_mode",
    "supported_gates",
    "target_combiner",
    "target_inv",
    "target_pauli",
    "target_rec",
    "target_x",
    "target_y",
    "target_z",
]
