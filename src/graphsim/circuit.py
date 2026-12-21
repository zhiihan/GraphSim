"""Stim-style QEC with sinter: sample circuits with GraphSim, decode with any sinter decoder.

This is the non-adaptive side of GraphSim: a :class:`graphsim.Circuit` with
Pauli noise and detectors is sampled with GraphSim's Pauli-frame detector
sampler and decoded with a sinter decoder (``"pymatching"``,
``"fusion_blossom"``, or your own ``sinter.Decoder``). Importing it loads
sinter and stim; ``import graphsim`` alone does not.

* :class:`CircuitSampler` is a ``sinter.Sampler``: GraphSim's detector sampler plus
  the decoder you name.
* :func:`decoders` builds the ``custom_decoders`` mapping for
  ``sinter.collect`` (or sinter's command line,
  ``--custom_decoders_module_function graphsim.circuit:decoders``).
* :func:`collect` is a drop-in alternative to ``sinter.collect`` with an
  adaptive batch scheduler, rich progress bars and a resumable CSV checkpoint.
  It runs loss tasks (:class:`graphsim.Task`) too.
"""

from graphsim._sinter._adaptive import collect
from graphsim._sinter._sampler import (
    DECODER_PREFIX,
    CircuitSampler,
    decoders,
    detector_error_model,
)

__all__ = [
    "DECODER_PREFIX",
    "CircuitSampler",
    "collect",
    "decoders",
    "detector_error_model",
]
