"""Run the Python examples in the docs as doctests: ``uv run pytest docs``."""

from doctest import ELLIPSIS, NORMALIZE_WHITESPACE

from sybil import Sybil
from sybil.parsers.myst import PythonCodeBlockParser, SkipParser

import graphsim

# A local Sphinx build (sphinx-build docs docs/_build) holds copies of the pages.
collect_ignore = ["_build"]


def _reset_settings(namespace):
    # settings.md changes the settings of the whole library; put them back.
    graphsim.set_default_fast_cphase(False)
    graphsim.set_repr_mode("vop")


pytest_collect_file = Sybil(
    parsers=[
        PythonCodeBlockParser(doctest_optionflags=ELLIPSIS | NORMALIZE_WHITESPACE),
        SkipParser(),
    ],
    patterns=["*.md"],
    teardown=_reset_settings,
).pytest()
