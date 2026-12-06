"""The GODEC command-line interface."""

import argparse
import logging

from .. import __version__, decomposition
from ..utils import is_valid_file


def _get_parser():
    """Build the argument parser for the ``godec`` command.

    Returns
    -------
    parser : :obj:`argparse.ArgumentParser`
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="godec",
        description=(
            "Denoise an fMRI scan with Go Decomposition (GODEC). "
            "The scan is split into a low-rank piece, a sparse piece, and a noise piece, "
            "and each piece is written to a NIfTI file."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"godec {__version__}",
    )
    parser.add_argument(
        "-d",
        "--data",
        dest="in_file",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help="The 4D fMRI file to denoise with GODEC.",
        required=True,
    )
    parser.add_argument(
        "-m",
        "--mask",
        dest="mask",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help="A binary mask. Only voxels inside the mask are used.",
        required=True,
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        type=str,
        metavar="PATH",
        help="The folder to write output files to. It is created if it does not exist.",
        default=".",
    )
    parser.add_argument(
        "--prefix",
        dest="prefix",
        type=str,
        help="Text to put at the start of every output file name.",
        default="",
    )
    parser.add_argument(
        "--method",
        dest="method",
        help='The GODEC algorithm to use. The default is "greedy".',
        default="greedy",
        choices=["greedy", "standard"],
    )
    parser.add_argument(
        "-r",
        "--ranks",
        dest="ranks",
        metavar="INT",
        type=int,
        nargs="+",
        help=(
            "The rank(s) of the low-rank piece. GODEC is run once for each rank. The default is 4."
        ),
        default=[4],
    )
    parser.add_argument(
        "-k",
        "--increment",
        dest="rank_step_size",
        type=int,
        help=(
            "How much the rank grows at each step of the greedy method. "
            "Each rank must be a multiple of this value. The default is 2."
        ),
        default=2,
    )
    parser.add_argument(
        "-p",
        "--power",
        dest="iterated_power",
        type=int,
        help=(
            "The number of power iterations. "
            "Larger values are more accurate but slower. The default is 2."
        ),
        default=2,
    )
    parser.add_argument(
        "-w",
        "--wavelet",
        dest="wavelet",
        help="Apply a wavelet transform before GODEC, and undo it afterward.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "-n",
        "--norm_mode",
        dest="norm_mode",
        help=(
            "How to rescale each voxel before GODEC: variance normalization (vn), "
            "mean-centering (dm), or no rescaling (none). The default is vn."
        ),
        default="vn",
        choices=["vn", "dm", "none"],
    )
    parser.add_argument(
        "--seed",
        dest="rng",
        metavar="INT",
        type=int,
        help=(
            "A seed for the random number generator. "
            "Use the same seed to get the same result every time."
        ),
        default=None,
    )

    return parser


def _main(argv=None):
    """Run the ``godec`` command.

    Parameters
    ----------
    argv : :obj:`list` of :obj:`str` or None, optional
        The command-line arguments. If None, they are read from :data:`sys.argv`.
    """
    options = _get_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    decomposition.godec_fmri(**vars(options))


if __name__ == "__main__":
    _main()
