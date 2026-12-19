"""Sample sinter tasks with GraphSim and decode them with any sinter decoder.

Install with ``pip install "graphstatesim[sinter]"``. This package sits next
to ``graphsim`` rather than inside it, so ``import graphsim`` never needs
sinter, stim or a decoder.

* :class:`GraphSimSampler` is a ``sinter.Sampler``: GraphSim's Pauli-frame
  detector sampler plus a decoder you name (``"pymatching"``,
  ``"fusion_blossom"``, any other sinter built-in, or your own
  ``sinter.Decoder``).
* :func:`graphsim_decoders` builds the ``custom_decoders`` mapping for
  ``sinter.collect``.
* :func:`adaptive_collect` is a drop-in alternative to ``sinter.collect``
  with an adaptive batch scheduler, rich progress bars and a resumable CSV
  checkpoint.
"""

from ._adaptive import adaptive_collect
from ._sampler import (
    DECODER_PREFIX,
    GraphSimSampler,
    detector_error_model,
    graphsim_decoders,
)

__all__ = [
    "DECODER_PREFIX",
    "GraphSimSampler",
    "adaptive_collect",
    "detector_error_model",
    "graphsim_decoders",
]
