"""Miscellaneous utility functions for godec."""

import os

import numpy as np
import pywt


def is_valid_file(parser, arg):
    """Check that a command-line argument points to a file that exists.

    Parameters
    ----------
    parser : :obj:`argparse.ArgumentParser`
        The parser that is reading the argument.
        If the file does not exist, the parser's ``error`` method is called,
        which prints a message and exits the program.
    arg : :obj:`str` or None
        The path to check. ``None`` is allowed and is returned unchanged.

    Returns
    -------
    arg : :obj:`str` or None
        The same value that was passed in.
    """
    if (arg is not None) and (not os.path.isfile(arg)):
        parser.error(f"The file {arg} does not exist!")

    return arg


def dwtmat(mmix):
    """Apply a discrete wavelet transform to each row of a matrix.

    Each row is split into "approximation" coefficients (the slow, smooth part of the signal)
    and "detail" coefficients (the fast part), using a Daubechies 2 ("db2") wavelet.
    The two sets of coefficients are placed side by side in the output.

    Parameters
    ----------
    mmix : :obj:`numpy.ndarray` of shape (n_rows, n_columns)
        The matrix to transform. Each row is transformed separately.

    Returns
    -------
    mmix_wt : :obj:`numpy.ndarray` of shape (n_rows, n_coefficients)
        The wavelet coefficients. The approximation coefficients come first in each row,
        followed by the detail coefficients.
        ``n_coefficients`` is usually a little larger than ``n_columns``.
    cAlen : :obj:`int`
        The number of approximation coefficients in each row.
        Pass this value to :func:`~godec.utils.idwtmat` to undo the transform.

    See Also
    --------
    idwtmat : The inverse of this function.
    """
    approximation, detail = pywt.dwt(mmix, "db2", axis=-1)
    cAlen = approximation.shape[-1]
    mmix_wt = np.hstack((approximation, detail))
    return mmix_wt, cAlen


def idwtmat(mmix_wt, cAl, n_columns=None):
    """Apply an inverse discrete wavelet transform to each row of a matrix.

    This undoes :func:`~godec.utils.dwtmat`.

    Parameters
    ----------
    mmix_wt : :obj:`numpy.ndarray` of shape (n_rows, n_coefficients)
        Wavelet coefficients, as returned by :func:`~godec.utils.dwtmat`.
    cAl : :obj:`int`
        The number of approximation coefficients in each row,
        as returned by :func:`~godec.utils.dwtmat`.
    n_columns : :obj:`int` or None, optional
        The number of columns in the matrix that was given to :func:`~godec.utils.dwtmat`.
        If given, the output is cropped to this many columns, which removes the extra
        column described in the Notes.
        If None, the output is not cropped. Default is None.

    Returns
    -------
    mmix_iwt : :obj:`numpy.ndarray` of shape (n_rows, n_columns)
        The matrix in its original (for example, time) domain.
        If ``n_columns`` is None and the original matrix had an odd number of columns,
        this output has one extra column at the end.

    Raises
    ------
    ValueError
        If ``n_columns`` is not a number of columns that could have produced ``mmix_wt``.

    Notes
    -----
    The forward transform gives the same number of coefficients for a row with an odd number
    of columns as for a row with one more column, so the inverse transform cannot tell the two
    apart and always returns an even number of columns.
    For a matrix with an odd number of columns, this means one extra column at the end.
    The other columns match the original matrix, so the extra column can simply be removed,
    which is what ``n_columns`` does.
    See https://github.com/ME-ICA/godec/issues/4 and
    https://github.com/PyWavelets/pywt/issues/564 for more information.

    See Also
    --------
    dwtmat : The forward transform.
    """
    mmix_iwt = pywt.idwt(mmix_wt[:, :cAl], mmix_wt[:, cAl:], "db2", axis=-1)
    if n_columns is not None:
        n_columns_iwt = mmix_iwt.shape[-1]
        if n_columns not in (n_columns_iwt - 1, n_columns_iwt):
            raise ValueError(
                f"n_columns must be {n_columns_iwt - 1} or {n_columns_iwt} for these "
                f"coefficients, but {n_columns} was given."
            )

        mmix_iwt = mmix_iwt[:, :n_columns]

    return mmix_iwt


def wthresh(a, thresh):
    """Apply soft thresholding to an array.

    Soft thresholding shrinks every value toward zero by ``thresh``.
    Values that are closer to zero than ``thresh`` become exactly zero.
    This is how the greedy GODEC algorithm picks out the "sparse" part of the data:
    only values that stand out by more than the threshold survive.

    Parameters
    ----------
    a : :obj:`numpy.ndarray`
        The array to threshold.
    thresh : :obj:`float`
        The threshold. Must be zero or larger.

    Returns
    -------
    y : :obj:`numpy.ndarray`
        The thresholded array, with the same shape as ``a``.

    Examples
    --------
    >>> import numpy as np
    >>> from godec.utils import wthresh
    >>> wthresh(np.array([-3.0, 0.5, 3.0]), 1).tolist()
    [-2.0, 0.0, 2.0]
    """
    res = np.abs(a) - thresh
    res = (res + np.abs(res)) / 2
    y = np.sign(a) * res
    return y
