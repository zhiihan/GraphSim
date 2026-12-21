"""Tests are grouped like the code: core/, circuit/ (Stim-style QEC) and adaptive/
(loss and fusion decoding). strategies.py is shared by all of them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
