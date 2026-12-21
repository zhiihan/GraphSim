from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from graphsim._core import (
    Circuit,
    CircuitInstruction,
    CircuitRepeatBlock,
    CompiledDetectorSampler,
    CompiledMeasurementSampler,
    FusionBasis,
    FusionDecoder,
    GateTarget,
    GraphCode,
    GraphRegister,
    LocCliffOp,
    LossDecoder,
    NoiseEvent,
    ShotResult,
    __doc__,
    default_fast_cphase,
    set_default_fast_cphase,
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

__all__ = [
    "Circuit",
    "CircuitInstruction",
    "CircuitRepeatBlock",
    "CompiledDetectorSampler",
    "CompiledMeasurementSampler",
    "FusionBasis",
    "FusionDecoder",
    "GateTarget",
    "GraphCode",
    "GraphRegister",
    "LocCliffOp",
    "LossDecoder",
    "NoiseEvent",
    "ShotResult",
    "__doc__",
    "__version__",
    "default_fast_cphase",
    "draw",
    "graph_code_from_graph",
    "set_default_fast_cphase",
    "supported_gates",
    "target_combiner",
    "target_inv",
    "target_pauli",
    "target_rec",
    "target_x",
    "target_y",
    "target_z",
]
