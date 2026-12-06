"""Core GODEC functions."""

import json
import logging
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from nilearn.masking import apply_mask, unmask
from scipy.linalg import qr
from scipy.sparse.linalg import svds

from . import references
from .due import due
from .utils import dwtmat, idwtmat, wthresh

LGR = logging.getLogger(__name__)


# godec_standard is adapted from https://github.com/andrewssobral/godec,
# Copyright (c) 2020 Andrews Sobral, which is distributed under the MIT License.
# The full license text is in LICENSES/MIT-andrewssobral-godec.txt.
@due.dcite(
    references.GODEC,
    description="Introduces the standard GODEC algorithm.",
)
def godec_standard(
    X,
    rank=2,
    card=None,
    iterated_power=1,
    max_iter=100,
    tol=0.001,
    rng=None,
):
    """Split a matrix into low-rank, sparse, and noise parts with the standard GODEC method.

    GODEC ("Go Decomposition") describes a data matrix as the sum of three pieces::

        X = low_rank + sparse + noise

    - The **low-rank** piece holds the patterns that are shared across many rows and columns.
      It can be built from only a few (``rank``) basic patterns.
    - The **sparse** piece holds a limited number (``card``) of large, isolated values,
      such as spikes or outliers.
    - The **noise** piece is whatever is left over.

    Parameters
    ----------
    X : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The data matrix to split up.
        If the matrix has fewer rows than columns, it is flipped (transposed) before the
        decomposition and the results are flipped back afterward,
        so the outputs always have the same shape as ``X``.
    rank : :obj:`int`, optional
        How many basic patterns the low-rank piece may use.
        Smaller values give a simpler low-rank piece. Must be 1 or larger.
        The default is 2.
    card : :obj:`int` or None, optional
        The largest number of non-zero values allowed in the sparse piece
        (its "cardinality"). Must be 0 or larger.
        If None, every element of ``X`` may be non-zero.
        In that case, the sparse piece soaks up everything that the low-rank piece does not
        explain, and the noise piece is all zeros.
        The default is None.
    iterated_power : :obj:`int`, optional
        How many "power iterations" to run when estimating the low-rank piece.
        Larger values are more accurate but slower. Must be 1 or larger.
        The default is 1.
    max_iter : :obj:`int`, optional
        The largest number of times to repeat the update steps. Must be 1 or larger.
        The default is 100.
    tol : :obj:`float`, optional
        The algorithm stops early when the root mean squared error between ``X`` and
        ``low_rank + sparse`` is at or below this value. Must be larger than 0.
        The default is 0.001.
    rng : None, :obj:`int`, or :obj:`numpy.random.Generator`, optional
        Controls the random numbers used by the algorithm.
        Pass an integer to get the same result every time the function is run.
        If None, the result will differ slightly from run to run.
        The default is None.

    Returns
    -------
    low_rank : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The low-rank piece. Called "L" in the original code and paper.
    sparse : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The sparse piece. Called "S" in the original code and paper.
    reconstruction : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The low-rank piece plus the sparse piece.
    noise : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        What is left of ``X`` after removing the reconstruction.
        Called "G" in the original code and paper.
    rmse : :obj:`numpy.ndarray` of shape (n_iterations,)
        The root mean squared error between ``X`` and the reconstruction,
        with one value for each iteration that was run.

    Raises
    ------
    ValueError
        If ``X`` is not two-dimensional, or if one of the settings is out of range.

    See Also
    --------
    godec_greedy_semisoft : A faster variant that chooses the sparse piece with a threshold.
    godec_fmri : Run GODEC on an fMRI file and write the results to disk.

    Notes
    -----
    This function is adapted from https://github.com/andrewssobral/godec,
    which is distributed under the MIT License (Copyright (c) 2020 Andrews Sobral).
    Variable names were changed for readability.

    The method is described in :footcite:t:`zhou2011godec`.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    Build a matrix from two shared patterns plus a few large spikes, then split it up.

    >>> import numpy as np
    >>> from godec import godec_standard
    >>> rng = np.random.default_rng(0)
    >>> patterns = rng.standard_normal((50, 2)) @ rng.standard_normal((2, 20))
    >>> spikes = np.zeros((50, 20))
    >>> spikes[rng.integers(50, size=10), rng.integers(20, size=10)] = 10
    >>> data = patterns + spikes
    >>> low_rank, sparse, reconstruction, noise, rmse = godec_standard(data, rank=2, rng=0)
    >>> low_rank.shape
    (50, 20)
    >>> int(np.linalg.matrix_rank(low_rank))
    2
    >>> bool(np.allclose(low_rank + sparse + noise, data))
    True
    """
    X = _check_matrix(X, "X")
    rank = _check_int(rank, "rank", minimum=1)
    iterated_power = _check_int(iterated_power, "iterated_power", minimum=1)
    max_iter = _check_int(max_iter, "max_iter", minimum=1)
    card = X.size if card is None else _check_int(card, "card", minimum=0)
    if tol <= 0:
        raise ValueError(f"tol must be larger than 0, but is {tol}.")

    rng = np.random.default_rng(rng)
    rmse = []

    data_transposed = False
    if X.shape[0] < X.shape[1]:
        LGR.info("Data were transposed prior to decomposition.")
        data_transposed = True
        X = X.T

    _, n_features = X.shape

    LGR.info("++Starting Go Decomposition")

    # Initialization of L and S
    low_rank = X.copy()
    sparse = np.zeros(X.shape)
    reconstruction = np.zeros(X.shape)

    for i_iter in range(max_iter):
        # Update of L
        Y2 = rng.standard_normal((n_features, rank))
        for _ in range(iterated_power):
            Y1 = low_rank.dot(Y2)
            Y2 = low_rank.T.dot(Y1)

        Q, _ = qr(Y2, mode="economic")
        low_rank_new = (low_rank.dot(Q)).dot(Q.T)

        # Update of S
        T = low_rank - low_rank_new + sparse
        low_rank = low_rank_new
        T_1d = T.reshape(-1)
        sparse_1d = sparse.reshape(-1)
        idx = np.abs(T_1d).argsort()[::-1]
        sparse_1d[idx[:card]] = T_1d[idx[:card]]
        sparse = sparse_1d.reshape(sparse.shape)

        # Reconstruction
        reconstruction = low_rank + sparse

        # Stopping criteria
        error = np.sqrt(np.mean((X - reconstruction) ** 2))
        rmse.append(error)

        LGR.debug(f"Iteration: {i_iter}, RMSE: {error}")

        if error <= tol:
            break

    LGR.debug(f"Finished at iteration {i_iter}")

    noise = X - reconstruction
    if data_transposed:
        low_rank = low_rank.T
        sparse = sparse.T
        reconstruction = reconstruction.T
        noise = noise.T

    rmse = np.array(rmse)

    return low_rank, sparse, reconstruction, noise, rmse


# godec_greedy_semisoft is translated from GreGoDec.m (Tianyi Zhou, 2013).
@due.dcite(
    references.GODEC,
    description="Introduces the semi-soft GODEC algorithm.",
)
@due.dcite(
    references.BILATERAL_SKETCH,
    description="Introduces the greedy bilateral smoothing method.",
)
def godec_greedy_semisoft(
    D,
    rank,
    tau=1,
    tol=1e-7,
    iterated_power=2,
    rank_step_size=2,
    rng=None,
):
    """Split a matrix into low-rank, sparse, and noise parts with the greedy semi-soft method.

    Like :func:`~godec.decomposition.godec_standard`, this function describes a data matrix as::

        D = low_rank + sparse + noise

    It differs in two ways:

    - It is **greedy**: the low-rank piece starts out very simple and is allowed to grow,
      ``rank_step_size`` patterns at a time, until it reaches ``rank``.
      This makes it fast on large matrices.
    - It is **semi-soft**: instead of keeping a fixed number of sparse values,
      it keeps every value that is larger than a threshold (``tau``),
      and shrinks those values toward zero by that threshold.

    This algorithm is also known as GreBsmo (Greedy Bilateral Smoothing).

    Parameters
    ----------
    D : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The data matrix to split up.
        If the matrix has fewer rows than columns, it is flipped (transposed) before the
        decomposition and the results are flipped back afterward,
        so the outputs always have the same shape as ``D``.
    rank : :obj:`int`
        The largest number of basic patterns the low-rank piece may use.
        Must be a multiple of ``rank_step_size``.
    tau : :obj:`float`, optional
        The threshold used to pick out the sparse piece.
        Values that differ from the low-rank piece by less than ``tau`` are treated as noise.
        Because the threshold is in the same units as the data,
        a sensible value depends on how the data are scaled.
        The default is 1, which suits data where each row has a standard deviation of 1.
    tol : :obj:`float`, optional
        The algorithm stops early when the relative error (see ``error`` below) drops below
        this value. The default is 1e-7.
    iterated_power : :obj:`int`, optional
        How many update steps to run each time the rank grows.
        Larger values are more accurate but slower. Must be 1 or larger.
        The default is 2.
    rank_step_size : :obj:`int`, optional
        How many patterns to add to the low-rank piece each time the rank grows.
        Must be 1 or larger. The default is 2.
    rng : None, :obj:`int`, or :obj:`numpy.random.Generator`, optional
        Controls the random numbers used by the algorithm.
        Pass an integer to get the same result every time the function is run.
        If None, the result will differ slightly from run to run.
        The default is None.

    Returns
    -------
    low_rank : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The low-rank piece. Called "L" in the original code and papers.
    sparse : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The sparse piece. Called "S" in the original code and papers.
    reconstruction : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        The low-rank piece plus the sparse piece.
    noise : :obj:`numpy.ndarray` of shape (n_samples, n_features)
        What is left of ``D`` after removing the reconstruction.
        Called "G" in the original code and papers.
    error : :obj:`numpy.ndarray` of shape (n_iterations,)
        The relative error at each step: the size of the leftover (``D - low_rank - sparse``)
        divided by the size of ``D``, where "size" is the spectral norm.

    Raises
    ------
    ValueError
        If ``D`` is not two-dimensional, or if one of the settings is out of range.

    See Also
    --------
    godec_standard : The original GODEC algorithm, which keeps a fixed number of sparse values.
    godec_fmri : Run GODEC on an fMRI file and write the results to disk.

    Notes
    -----
    This function was translated to Python from ``GreGoDec.m`` (Tianyi Zhou, 2013)
    and adapted somewhat.

    The methods are described in :footcite:t:`zhou2011godec` and
    :footcite:t:`zhou2013greedy`.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> import numpy as np
    >>> from godec import godec_greedy_semisoft
    >>> rng = np.random.default_rng(0)
    >>> data = rng.standard_normal((50, 2)) @ rng.standard_normal((2, 20))
    >>> low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(
    ...     data,
    ...     rank=2,
    ...     rank_step_size=1,
    ...     rng=0,
    ... )
    >>> low_rank.shape
    (50, 20)
    >>> bool(np.allclose(low_rank + sparse + noise, data))
    True
    """
    D = _check_matrix(D, "D")
    rank = _check_int(rank, "rank", minimum=1)
    iterated_power = _check_int(iterated_power, "iterated_power", minimum=1)
    rank_step_size = _check_int(rank_step_size, "rank_step_size", minimum=1)
    if rank % rank_step_size != 0:
        raise ValueError(f"rank ({rank}) must be divisible by rank_step_size ({rank_step_size}).")

    if tau < 0:
        raise ValueError(f"tau must be 0 or larger, but is {tau}.")

    rng = np.random.default_rng(rng)

    data_transposed = False
    if D.shape[0] < D.shape[1]:
        LGR.info("Data were transposed prior to decomposition.")
        data_transposed = True
        D = D.T

    n_samples, n_features = D.shape

    # To match MATLAB's norm on a matrix, you need an order of 2.
    norm_D = np.linalg.norm(D, ord=2)

    # initialization of L and S by discovering a low-rank sparse SVD and recombining
    n_rank_steps = rank // rank_step_size
    rank_steps = np.arange(rank_step_size, rank + rank_step_size, rank_step_size)

    error = np.zeros((n_rank_steps * iterated_power) + 1)

    # A random starting vector drawn from rng makes the partial SVD reproducible.
    X, s, Y = svds(D, rank_step_size, which="LM", v0=rng.standard_normal(n_features))
    s = np.diag(s)

    X = X.dot(s)
    low_rank = X.dot(Y)
    sparse = wthresh(D - low_rank, tau)
    T = D - low_rank - sparse

    error[0] = np.linalg.norm(T, ord=2) / norm_D
    iteration_counter = 0  # was named iii (very useful)
    error_counter = 0
    stop = False

    # Define some variables that shouldn't be touched before they're updated.
    X1 = Y1 = L1 = S1 = T1 = None

    for i_rank_step, rank_step in enumerate(rank_steps):
        # parameters for alf
        rrank = rank
        est_rank = 1
        rank_min = 1
        rk_jump = 10
        alf = 0
        increment = 1
        itr_rank = 0
        minitr_reduce_rank = 5
        maxitr_reduce_rank = 50
        if iteration_counter == iterated_power * (i_rank_step - 2) + 1:
            LGR.info(
                f"Changing iteration counter from {iteration_counter} to "
                f"{iteration_counter + iterated_power}"
            )
            iteration_counter = iteration_counter + iterated_power

        for j_iter in range(iterated_power):
            LGR.debug(f"rank_step: {rank_step}, iteration: {j_iter}, rrank: {rrank}, alf: {alf}")

            # Update of X
            X = low_rank.dot(Y.T)

            # The original MATLAB code has 3 outputs for qr(X, 0) (including E) when est_rank==1.
            # However, E is never used, so this doesn't seem to matter.
            X, R = qr(X, mode="economic")

            # Update of Y
            Y = X.T.dot(low_rank)
            low_rank = X.dot(Y)

            # Update of S
            T = D - low_rank
            sparse = wthresh(T, tau)

            # Error, stopping criteria
            T = T - sparse
            error_counter += 1

            error[error_counter] = np.linalg.norm(T, ord=2) / norm_D
            if error[error_counter] < tol:
                stop = True
                LGR.info("Error below tolerance. Stopping early.")
                break

            # adjust est_rank
            if est_rank == 1:
                # This was the subfunction rank_estimator_adaptive
                # if/else added because MATLAB will work with empty arrays without raising errors
                if R.size > 1:
                    dR = np.abs(np.diag(R))
                    # Like MATLAB, let divisions by zero produce inf or nan without complaint.
                    with np.errstate(divide="ignore", invalid="ignore"):
                        drops = dR[:-1] / dR[1:]
                        dmx = np.max(drops)
                        imx = np.argmax(drops)
                        rel_drp = (rank - 1) * dmx / (np.sum(drops) - dmx)
                else:
                    imx = 0
                    rel_drp = 0

                if (rel_drp > rk_jump and itr_rank > minitr_reduce_rank) or (
                    itr_rank > maxitr_reduce_rank
                ):
                    rrank = max(imx, int(np.floor(0.1 * rank)), rank_min)
                    # res and normz are not defined/set in the MATLAB code
                    # error[error_counter] = np.linalg.norm(res) / normz
                    est_rank = 0
                    itr_rank = 0

            if rrank != rank:
                rank = rrank
                if est_rank == 0:
                    alf = 0
                    LGR.warning("rrank != rank. Whatever that means.")
                    continue

            # adjust alf
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = error[error_counter] / error[error_counter - 1]

            if np.isinf(ratio):
                LGR.warning("Infinite error ratio.")
                ratio = 0

            if ratio >= 1.1:
                increment = np.maximum(0.1 * alf, 0.1 * increment)
                X = X1
                Y = Y1
                low_rank = L1
                sparse = S1
                T = T1
                error[error_counter] = error[error_counter - 1]
                alf = 0
            elif ratio > 0.7:
                increment = np.maximum(increment, 0.25 * alf)
                alf = alf + increment

            # Update of L
            X1 = X.copy()
            Y1 = Y.copy()
            L1 = low_rank.copy()
            S1 = sparse.copy()
            T1 = T.copy()

            low_rank = low_rank + ((1 + alf) * (T))

            # Add coreset
            if (j_iter > 7) and (
                np.mean(error[error_counter - 7 : error_counter]) / error[error_counter - 8] > 0.92
            ):
                iteration_counter = error_counter
                sf = X.shape[1]
                if Y.shape[0] - sf >= rank_step_size:
                    Y = Y[:sf, :]

                LGR.debug(
                    "Detecting average decrease in error of <= 8% over past 7 iterations, "
                    "indicating stabilization (I guess). Stopping early."
                )
                break

        if stop:
            LGR.info("Stopping early.")
            break

        # Coreset
        if i_rank_step < n_rank_steps - 1:
            v = rng.standard_normal((rank_step_size, n_samples)).dot(low_rank)
            Y = np.vstack([Y, v])

    # Remove unused elements from error vector
    error = np.trim_zeros(error, trim="b")

    low_rank = X.dot(Y)
    reconstruction = low_rank + sparse
    noise = D - reconstruction
    if data_transposed:
        low_rank = low_rank.T
        sparse = sparse.T
        reconstruction = reconstruction.T
        noise = noise.T

    return low_rank, sparse, reconstruction, noise, error


def godec_fmri(
    in_file,
    mask,
    out_dir=".",
    prefix="",
    method="greedy",
    ranks=(4,),
    norm_mode="vn",
    rank_step_size=2,
    iterated_power=2,
    wavelet=False,
    rng=None,
):
    """Run GODEC denoising on an fMRI scan and save the results as NIfTI files.

    This function does the following:

    1.  Reads the scan and keeps only the voxels inside the mask.
    2.  Optionally rescales each voxel's time series (see ``norm_mode``).
    3.  Optionally moves the data into the wavelet domain (see ``wavelet``).
    4.  Runs GODEC once for each requested rank, splitting the data into low-rank,
        sparse, and noise pieces.
    5.  Undoes steps 3 and 2, so the pieces are in the same units as the input.
    6.  Writes each piece to a NIfTI file in ``out_dir``.

    Parameters
    ----------
    in_file : :obj:`str`, :obj:`pathlib.Path`, or :obj:`nibabel.nifti1.Nifti1Image`
        The 4D fMRI scan to decompose, as a file name or an image that is already loaded.
    mask : :obj:`str`, :obj:`pathlib.Path`, or :obj:`nibabel.nifti1.Nifti1Image`
        A 3D mask image. Only voxels where the mask is non-zero are used.
        With ``norm_mode="vn"``, the mask should leave out voxels whose signal never changes.
    out_dir : :obj:`str` or :obj:`pathlib.Path`, optional
        The folder to write the output files to. It is created if it does not exist.
        The default is the current folder.
    prefix : :obj:`str`, optional
        Text to put at the start of every output file name.
        If the prefix does not end with an underscore, one is added.
        The default is no prefix.
    method : {"greedy", "standard"}, optional
        Which algorithm to use:
        "greedy" for :func:`~godec.decomposition.godec_greedy_semisoft` or
        "standard" for :func:`~godec.decomposition.godec_standard`.
        The default is "greedy".
    ranks : :obj:`int` or sequence of :obj:`int`, optional
        The rank(s) of the low-rank piece. GODEC is run once for each value,
        and a separate set of files is written for each one.
        The default is ``(4,)``.
    norm_mode : {"vn", "dm", "none"}, optional
        How to rescale each voxel's time series before the decomposition:

        - "vn" (variance normalization): subtract the mean and divide by the standard
          deviation.
        - "dm" (demeaning): subtract the mean.
        - "none": leave the data alone.

        The rescaling is undone before the outputs are saved.
        The default is "vn".
    rank_step_size : :obj:`int`, optional
        How many patterns to add each time the rank grows.
        Only used by the "greedy" method, where each rank must be a multiple of this value.
        The default is 2.
    iterated_power : :obj:`int`, optional
        How many power iterations (for "standard") or update steps (for "greedy") to run.
        Larger values are more accurate but slower.
        The default is 2.
    wavelet : :obj:`bool`, optional
        If True, apply a wavelet transform to each voxel's time series before the
        decomposition, and undo it afterward.
        The default is False.
    rng : None, :obj:`int`, or :obj:`numpy.random.Generator`, optional
        Controls the random numbers used by the algorithm.
        Pass an integer to get the same result every time the function is run.
        The default is None.

    Raises
    ------
    ValueError
        If ``method`` or ``norm_mode`` is not one of the allowed values.

    See Also
    --------
    godec_standard : The standard algorithm, for use on arrays.
    godec_greedy_semisoft : The greedy semi-soft algorithm, for use on arrays.

    Notes
    -----
    The following files are written to ``out_dir``, where ``<rank>`` is replaced by each
    requested rank:

    =============================================================  ========================
    File name                                                      Contents
    =============================================================  ========================
    ``dataset_description.json``                                   The settings that were
                                                                   used.
    ``[prefix_]desc-GODEC_rank-<rank>_lowrankts.nii.gz``           The low-rank piece.
    ``[prefix_]desc-GODEC_rank-<rank>_bold.nii.gz``                The sparse piece.
    ``[prefix_]desc-GODECReconstructed_rank-<rank>_bold.nii.gz``   The low-rank piece plus
                                                                   the sparse piece.
    ``[prefix_]desc-GODEC_rank-<rank>_errorts.nii.gz``             The noise piece.
    =============================================================  ========================

    The mean of each voxel is added back to the low-rank piece and the reconstruction,
    but not to the sparse and noise pieces.
    """
    if method not in ("greedy", "standard"):
        raise ValueError(f'method must be "greedy" or "standard", but is "{method}".')

    if norm_mode not in ("vn", "dm", "none"):
        raise ValueError(f'norm_mode must be "vn", "dm", or "none", but is "{norm_mode}".')

    ranks = [int(rank) for rank in np.atleast_1d(ranks)]
    rng = np.random.default_rng(rng)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if prefix and not prefix.endswith("_"):
        prefix = prefix + "_"

    masked_data = apply_mask(in_file, mask)

    # Transpose to match ME-ICA convention (SxT instead of TxS)
    masked_data = masked_data.T

    if norm_mode == "dm":
        # Demean
        rmu = masked_data.mean(-1)
        dnorm = masked_data - rmu[:, np.newaxis]
    elif norm_mode == "vn":
        rmu = masked_data.mean(-1)
        rstd = masked_data.std(-1)
        dnorm = (masked_data - rmu[:, np.newaxis]) / rstd[:, np.newaxis]
    else:
        dnorm = masked_data

    # GoDec
    godec_outputs = {}
    if wavelet:
        LGR.info("Wavelet transforming data")
        temp_data, cal = dwtmat(dnorm)
        n_volumes = dnorm.shape[1]
    else:
        temp_data = dnorm.copy()

    for rank in ranks:
        if method == "greedy":
            # GreGoDec
            lowrank, sparse, reconstruction, noise, _ = godec_greedy_semisoft(
                temp_data,
                rank=rank,
                tau=1,
                tol=1e-7,
                iterated_power=iterated_power,
                rank_step_size=rank_step_size,
                rng=rng,
            )
        else:
            lowrank, sparse, reconstruction, noise, _ = godec_standard(
                temp_data,
                rank=rank,
                card=None,
                iterated_power=iterated_power,
                tol=0.001,
                max_iter=500,
                rng=rng,
            )

        godec_outputs[rank] = {
            "lowrank": lowrank,
            "sparse": sparse,
            "reconstruction": reconstruction,
            "noise": noise,
        }

    if wavelet:
        LGR.info("Inverse wavelet transforming outputs")
        for rank, arrs in godec_outputs.items():
            for name, arr in arrs.items():
                # With an odd number of volumes, the inverse transform returns one extra volume,
                # which n_columns crops out.
                # See https://github.com/ME-ICA/godec/issues/4 for more information
                godec_outputs[rank][name] = idwtmat(arr, cal, n_columns=n_volumes)

    if norm_mode == "dm":
        for outputs in godec_outputs.values():
            # Just add mean back into low-rank matrix
            outputs["lowrank"] = outputs["lowrank"] + rmu[:, np.newaxis]
            outputs["reconstruction"] = outputs["reconstruction"] + rmu[:, np.newaxis]
    elif norm_mode == "vn":
        for outputs in godec_outputs.values():
            # Low-rank and reconstructed matrices get variance and mean added back in
            for name in ("lowrank", "reconstruction"):
                outputs[name] = (outputs[name] * rstd[:, np.newaxis]) + rmu[:, np.newaxis]

            # Other matrices are just rescaled by variance
            for name in ("sparse", "noise"):
                outputs[name] = outputs[name] * rstd[:, np.newaxis]

    try:
        godec_version = version("godec")
    except PackageNotFoundError:  # pragma: no cover
        godec_version = "unknown"

    metadata = {
        "Name": "Go Decomposition",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "GODEC",
                "Description": "Go decomposition applied to fMRI data.",
                "GODECSettings": {
                    "method": method,
                    "normalization": norm_mode,
                    "wavelet": wavelet,
                    "ranks": ranks,
                    "rank_step_size": rank_step_size,
                    "iterated_power": iterated_power,
                },
                "CodeURL": "https://github.com/ME-ICA/godec",
                "Version": godec_version,
            }
        ],
    }
    with open(out_dir / "dataset_description.json", "w") as fo:
        json.dump(metadata, fo, sort_keys=True, indent=4)

    for rank, outputs in godec_outputs.items():
        lowrank_img = unmask(outputs["lowrank"].T, mask)
        sparse_img = unmask(outputs["sparse"].T, mask)
        reconstruction_img = unmask(outputs["reconstruction"].T, mask)
        noise_img = unmask(outputs["noise"].T, mask)

        lowrank_img.to_filename(out_dir / f"{prefix}desc-GODEC_rank-{rank}_lowrankts.nii.gz")
        sparse_img.to_filename(out_dir / f"{prefix}desc-GODEC_rank-{rank}_bold.nii.gz")
        reconstruction_img.to_filename(
            out_dir / f"{prefix}desc-GODECReconstructed_rank-{rank}_bold.nii.gz"
        )
        noise_img.to_filename(out_dir / f"{prefix}desc-GODEC_rank-{rank}_errorts.nii.gz")


def _check_matrix(arr, name):
    """Convert an input to a two-dimensional floating-point array."""
    arr = np.asarray(arr)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(float)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array, but has {arr.ndim} dimensions.")

    return arr


def _check_int(value, name, minimum):
    """Check that a setting is an integer that is at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, but is {value!r}.")

    if value < minimum:
        raise ValueError(f"{name} must be {minimum} or larger, but is {value}.")

    return int(value)
