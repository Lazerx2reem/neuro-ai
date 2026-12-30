"""Choose which implementation the tests import.

NEURO_IMPL=solution (the default) tests the reference; NEURO_IMPL=starter tests yours.
"""

import os
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = os.environ.get("NEURO_IMPL", "solution")

if IMPLEMENTATION not in ("solution", "starter"):
    raise pytest.UsageError(
        f"NEURO_IMPL must be 'solution' or 'starter', not {IMPLEMENTATION!r}"
    )

sys.path.insert(0, str(PROJECT / "support"))
sys.path.insert(0, str(PROJECT / IMPLEMENTATION))


def pytest_report_header():
    return f"brain_encoding: testing the {IMPLEMENTATION} implementation"
