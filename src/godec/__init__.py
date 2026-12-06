"""GODEC: A Python implementation of the Go Decomposition algorithm for fMRI data."""

from .decomposition import godec_fmri, godec_greedy_semisoft, godec_standard

try:
    from ._version import __version__
except ImportError:  # pragma: no cover
    # The version file is written when the package is built or installed.
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "godec_fmri",
    "godec_greedy_semisoft",
    "godec_standard",
]
