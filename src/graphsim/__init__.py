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

# The sinter integration (sinter, stim and a decoder) loads on first use, so
# ``import graphsim`` stays light.
_SINTER_NAMES = (
    "DECODER_PREFIX",
    "LOSS_PREFIX",
    "GraphSimSampler",
    "LossSampler",
    "adaptive_collect",
    "detector_error_model",
    "graphsim_decoders",
    "loss_circuit",
    "loss_decoders",
    "loss_task",
)


def __getattr__(name: str):
    if name in _SINTER_NAMES:
        from graphsim import _sinter

        return getattr(_sinter, name)
    raise AttributeError(f"module 'graphsim' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_SINTER_NAMES])


__all__ = [
    *_SINTER_NAMES,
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
