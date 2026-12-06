"""Tests for the top-level godec package."""

import re
from importlib.metadata import version

import godec
from godec import decomposition


def test_version():
    """The package reports the same version as its installed metadata."""
    assert isinstance(godec.__version__, str)
    assert re.match(r"\d+\.\d+", godec.__version__)
    assert godec.__version__ == version("godec")


def test_public_api():
    """The main functions are importable from the top level."""
    assert sorted(godec.__all__) == [
        "__version__",
        "godec_fmri",
        "godec_greedy_semisoft",
        "godec_standard",
    ]
    assert godec.godec_fmri is decomposition.godec_fmri
    assert godec.godec_greedy_semisoft is decomposition.godec_greedy_semisoft
    assert godec.godec_standard is decomposition.godec_standard
