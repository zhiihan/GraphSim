"""Sample sinter tasks with GraphSim and decode them with any sinter decoder.

sinter comes with graphstatesim, and ``pip install "graphstatesim[extra]"``
adds pymatching. Everything here is available as ``graphsim.<name>``; it loads
lazily, so ``import graphsim`` itself never loads sinter, stim or a decoder.

* :class:`GraphSimSampler` is a ``sinter.Sampler``: GraphSim's Pauli-frame
  detector sampler plus a decoder you name (``"pymatching"``,
  ``"fusion_blossom"``, any other sinter built-in, or your own
  ``sinter.Decoder``).
* :func:`graphsim_decoders` builds the ``custom_decoders`` mapping for
  ``sinter.collect``.
* :class:`LossSampler` is a ``sinter.Sampler`` for loss-tolerant decoding of
  a graph code: each shot is one adaptive :class:`graphsim.LossDecoder`
  decoding, and a failed decoding is an error. :func:`loss_task` makes its
  tasks and :func:`loss_decoders` its ``custom_decoders`` mapping.
* :func:`adaptive_collect` is a drop-in alternative to ``sinter.collect``
  with an adaptive batch scheduler, rich progress bars and a resumable CSV
  checkpoint.
"""

from ._adaptive import adaptive_collect
from ._loss import LOSS_PREFIX, LossSampler, loss_circuit, loss_decoders, loss_task
from ._sampler import (
    DECODER_PREFIX,
    GraphSimSampler,
    detector_error_model,
    graphsim_decoders,
)

__all__ = [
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
]
