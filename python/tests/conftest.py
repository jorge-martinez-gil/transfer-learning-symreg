"""Make ``tlsymreg`` importable when running the tests from a fresh checkout
without installing the package (e.g. ``pytest python/tests``)."""

import os
import sys

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
