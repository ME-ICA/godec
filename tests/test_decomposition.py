"""Tests for the godec.decomposition module."""

import json

import nibabel as nib
import numpy as np
import pytest

import godec
from godec import decomposition

OUTPUT_PATTERNS = [
    "{prefix}desc-GODEC_rank-{rank}_bold.nii.gz",
    "{prefix}desc-GODEC_rank-{rank}_lowrankts.nii.gz",
    "{prefix}desc-GODEC_rank-{rank}_errorts.nii.gz",
    "{prefix}desc-GODECReconstructed_rank-{rank}_bold.nii.gz",
]


def _expected_files(ranks, prefix="TEST_"):
    out_files = ["dataset_description.json"]
    for rank in ranks:
        out_files += [pattern.format(prefix=prefix, rank=rank) for pattern in OUTPUT_PATTERNS]

    return out_files


# ---------------------------------------------------------------------------------------------
# godec_standard
# ---------------------------------------------------------------------------------------------
def test_godec_standard_recovers_known_parts(synthetic):
    """The standard method separates an exactly low-rank matrix from large spikes."""
    low_rank, sparse, reconstruction, noise, rmse = decomposition.godec_standard(
        synthetic["data"],
        rank=synthetic["rank"],
        card=synthetic["card"],
        iterated_power=2,
        max_iter=20,
        rng=0,
    )

    for arr in (low_rank, sparse, reconstruction, noise):
        assert arr.shape == synthetic["data"].shape

    # The pieces always add up to the data.
    np.testing.assert_allclose(low_rank + sparse, reconstruction)
    np.testing.assert_allclose(reconstruction + noise, synthetic["data"])

    # The low-rank piece has the requested rank and the sparse piece has few non-zero values.
    assert np.linalg.matrix_rank(low_rank) == synthetic["rank"]
    assert np.count_nonzero(sparse) <= synthetic["card"]

    # The largest sparse values are where the spikes were added.
    true_spikes = synthetic["sparse"] != 0
    assert np.mean(sparse[true_spikes] != 0) > 0.9

    assert rmse.ndim == 1
    assert 1 <= rmse.size <= 20
    assert np.all(np.isfinite(rmse))


def test_godec_standard_default_card_leaves_no_noise(synthetic):
    """With no limit on the sparse piece, low-rank plus sparse reproduces the data exactly."""
    low_rank, _, reconstruction, noise, rmse = decomposition.godec_standard(
        synthetic["data"],
        rank=2,
        rng=0,
    )
    np.testing.assert_allclose(reconstruction, synthetic["data"])
    np.testing.assert_allclose(noise, 0, atol=1e-10)
    assert np.linalg.matrix_rank(low_rank) == 2
    # The error is below the tolerance right away, so only one iteration is run.
    assert rmse.size == 1


def test_godec_standard_card_zero(synthetic):
    """A cardinality of zero gives an empty sparse piece."""
    low_rank, sparse, reconstruction, _, rmse = decomposition.godec_standard(
        synthetic["data"],
        rank=synthetic["rank"],
        card=0,
        max_iter=5,
        rng=0,
    )
    assert np.count_nonzero(sparse) == 0
    np.testing.assert_allclose(low_rank, reconstruction)
    assert rmse.size == 5


def test_godec_standard_wide_matrix(synthetic):
    """Matrices with more columns than rows give outputs in the original orientation."""
    wide_data = synthetic["data"].T
    assert wide_data.shape[0] < wide_data.shape[1]

    tall_out = decomposition.godec_standard(synthetic["data"], rank=3, card=50, max_iter=5, rng=0)
    wide_out = decomposition.godec_standard(wide_data, rank=3, card=50, max_iter=5, rng=0)

    for tall_arr, wide_arr in zip(tall_out[:4], wide_out[:4], strict=True):
        assert wide_arr.shape == wide_data.shape
        np.testing.assert_allclose(wide_arr, tall_arr.T)

    np.testing.assert_allclose(wide_out[4], tall_out[4])


def test_godec_standard_reproducible(synthetic):
    """The same seed gives the same result, and a Generator can be passed directly."""
    kwargs = {"rank": 2, "card": 50, "max_iter": 5}
    out1 = decomposition.godec_standard(synthetic["data"], rng=1, **kwargs)
    out2 = decomposition.godec_standard(synthetic["data"], rng=1, **kwargs)
    out3 = decomposition.godec_standard(
        synthetic["data"],
        rng=np.random.default_rng(1),
        **kwargs,
    )
    out4 = decomposition.godec_standard(synthetic["data"], rng=2, **kwargs)

    for arr1, arr2, arr3 in zip(out1, out2, out3, strict=True):
        np.testing.assert_array_equal(arr1, arr2)
        np.testing.assert_array_equal(arr1, arr3)

    assert not np.array_equal(out1[0], out4[0])


def test_godec_standard_does_not_modify_input(synthetic):
    """The input array is left untouched."""
    data = synthetic["data"]
    data_copy = data.copy()
    decomposition.godec_standard(data, rank=2, card=50, max_iter=3, rng=0)
    decomposition.godec_standard(data.T, rank=2, card=50, max_iter=3, rng=0)
    np.testing.assert_array_equal(data, data_copy)


def test_godec_standard_accepts_lists_and_integers():
    """Array-like and integer-valued inputs are converted to floating-point arrays."""
    data = [[1, 2, 3], [2, 4, 6], [3, 6, 9], [4, 8, 13]]
    low_rank, sparse, _, _, _ = decomposition.godec_standard(data, rank=1, rng=0)
    assert low_rank.shape == (4, 3)
    assert np.issubdtype(low_rank.dtype, np.floating)
    np.testing.assert_allclose(low_rank + sparse, data)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rank": 0}, "rank must be 1 or larger"),
        ({"rank": 2.5}, "rank must be an integer"),
        ({"rank": True}, "rank must be an integer"),
        ({"card": -1}, "card must be 0 or larger"),
        ({"iterated_power": 0}, "iterated_power must be 1 or larger"),
        ({"max_iter": 0}, "max_iter must be 1 or larger"),
        ({"tol": 0}, "tol must be larger than 0"),
    ],
)
def test_godec_standard_bad_settings(synthetic, kwargs, match):
    """Out-of-range settings raise informative errors."""
    with pytest.raises(ValueError, match=match):
        decomposition.godec_standard(synthetic["data"], **kwargs)


@pytest.mark.parametrize("shape", [(10,), (4, 5, 6)])
def test_godec_standard_bad_dimensions(shape):
    """Only two-dimensional inputs are accepted."""
    with pytest.raises(ValueError, match="X must be a two-dimensional array"):
        decomposition.godec_standard(np.ones(shape))


def test_godec_standard_fmri_data(testdata):
    """The standard method runs on real fMRI data."""
    out = decomposition.godec_standard(
        testdata["data_array"],
        rank=2,
        card=None,
        iterated_power=1,
        max_iter=100,
        tol=1e-3,
        rng=0,
    )
    assert len(out) == 5
    assert all(val.shape == testdata["data_array"].shape for val in out[:-1])


# ---------------------------------------------------------------------------------------------
# godec_greedy_semisoft
# ---------------------------------------------------------------------------------------------
def test_godec_greedy_semisoft_recovers_known_parts(synthetic):
    """The greedy method separates an exactly low-rank matrix from large spikes."""
    low_rank, sparse, reconstruction, noise, error = decomposition.godec_greedy_semisoft(
        synthetic["data"],
        rank=synthetic["rank"],
        tau=1,
        iterated_power=20,
        rank_step_size=synthetic["rank"],
        rng=0,
    )

    for arr in (low_rank, sparse, reconstruction, noise):
        assert arr.shape == synthetic["data"].shape

    # The pieces always add up to the data.
    np.testing.assert_allclose(low_rank + sparse, reconstruction)
    np.testing.assert_allclose(reconstruction + noise, synthetic["data"], atol=1e-10)

    assert np.linalg.matrix_rank(low_rank) <= synthetic["rank"]

    # The sparse piece picks out the spikes, and little else.
    true_spikes = synthetic["sparse"] != 0
    assert np.all(sparse[true_spikes] != 0)
    assert np.count_nonzero(sparse[~true_spikes]) < 0.01 * sparse.size

    # The low-rank piece is close to the true one.
    relative_error = np.linalg.norm(low_rank - synthetic["low_rank"]) / np.linalg.norm(
        synthetic["low_rank"]
    )
    assert relative_error < 0.1

    assert error.ndim == 1
    assert 1 <= error.size <= 20 + 1
    assert np.all(np.isfinite(error))
    assert error[-1] < error[0]


def test_godec_greedy_semisoft_sparse_is_soft_thresholded(synthetic):
    """No value survives in the sparse piece unless it exceeded the threshold."""
    tau = 5
    _, sparse, _, _, _ = decomposition.godec_greedy_semisoft(
        synthetic["data"],
        rank=2,
        tau=tau,
        rank_step_size=2,
        rng=0,
    )
    # A huge threshold leaves nothing in the sparse piece.
    _, empty_sparse, _, _, _ = decomposition.godec_greedy_semisoft(
        synthetic["data"],
        rank=2,
        tau=1e6,
        rank_step_size=2,
        rng=0,
    )
    assert np.count_nonzero(sparse) > 0
    assert np.count_nonzero(sparse) < sparse.size
    assert np.count_nonzero(empty_sparse) == 0


def test_godec_greedy_semisoft_stops_at_tolerance(synthetic):
    """An exactly low-rank matrix is fit almost perfectly, which stops the algorithm early."""
    low_rank, sparse, _, _, error = decomposition.godec_greedy_semisoft(
        synthetic["low_rank"],
        rank=synthetic["rank"],
        tau=1000,
        tol=1e-6,
        iterated_power=50,
        rank_step_size=synthetic["rank"],
        rng=0,
    )
    assert error.size < 51
    assert error[-1] < 1e-6
    assert np.count_nonzero(sparse) == 0
    np.testing.assert_allclose(low_rank, synthetic["low_rank"], atol=1e-6)


def test_godec_greedy_semisoft_wide_matrix(synthetic):
    """Matrices with more columns than rows give outputs in the original orientation."""
    wide_data = synthetic["data"].T
    kwargs = {"rank": 2, "tau": 5, "rank_step_size": 1, "rng": 0}

    tall_out = decomposition.godec_greedy_semisoft(synthetic["data"], **kwargs)
    wide_out = decomposition.godec_greedy_semisoft(wide_data, **kwargs)

    for tall_arr, wide_arr in zip(tall_out[:4], wide_out[:4], strict=True):
        assert wide_arr.shape == wide_data.shape
        np.testing.assert_allclose(wide_arr, tall_arr.T)


def test_godec_greedy_semisoft_reproducible(synthetic):
    """The same seed gives the same result."""
    kwargs = {"rank": 4, "tau": 5, "rank_step_size": 2, "iterated_power": 5}
    out1 = decomposition.godec_greedy_semisoft(synthetic["data"], rng=1, **kwargs)
    out2 = decomposition.godec_greedy_semisoft(synthetic["data"], rng=1, **kwargs)

    for arr1, arr2 in zip(out1, out2, strict=True):
        np.testing.assert_array_equal(arr1, arr2)


def test_godec_greedy_semisoft_does_not_modify_input(synthetic):
    """The input array is left untouched."""
    data = synthetic["data"]
    data_copy = data.copy()
    decomposition.godec_greedy_semisoft(data, rank=2, rng=0)
    np.testing.assert_array_equal(data, data_copy)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rank": 3, "rank_step_size": 2}, "must be divisible by rank_step_size"),
        ({"rank": 0}, "rank must be 1 or larger"),
        ({"rank": 2.0}, "rank must be an integer"),
        ({"rank": 2, "rank_step_size": 0}, "rank_step_size must be 1 or larger"),
        ({"rank": 2, "iterated_power": 0}, "iterated_power must be 1 or larger"),
        ({"rank": 2, "tau": -1}, "tau must be 0 or larger"),
    ],
)
def test_godec_greedy_semisoft_bad_settings(synthetic, kwargs, match):
    """Out-of-range settings raise informative errors."""
    with pytest.raises(ValueError, match=match):
        decomposition.godec_greedy_semisoft(synthetic["data"], **kwargs)


def test_godec_greedy_semisoft_bad_dimensions():
    """Only two-dimensional inputs are accepted."""
    with pytest.raises(ValueError, match="D must be a two-dimensional array"):
        decomposition.godec_greedy_semisoft(np.ones(10), rank=2)


@pytest.mark.parametrize(
    ("rank", "rank_step_size"),
    [(2, 1), (2, 2), (6, 2)],
)
def test_godec_greedy_semisoft_fmri_data(testdata, rank, rank_step_size):
    """The greedy method runs on real fMRI data."""
    out = decomposition.godec_greedy_semisoft(
        testdata["data_array"],
        rank=rank,
        tau=1,
        tol=1e-7,
        iterated_power=2,
        rank_step_size=rank_step_size,
        rng=0,
    )
    assert len(out) == 5
    assert all(val.shape == testdata["data_array"].shape for val in out[:-1])
    assert np.linalg.matrix_rank(out[0]) <= rank


# ---------------------------------------------------------------------------------------------
# godec_fmri
# ---------------------------------------------------------------------------------------------
def test_godec_fmri_greedy(testdata, tmp_path):
    """The fMRI workflow writes one set of files for each rank, on the input grid."""
    decomposition.godec_fmri(
        testdata["func"],
        testdata["mask"],
        out_dir=tmp_path,
        prefix="TEST",
        method="greedy",
        ranks=[2, 6],
        norm_mode="vn",
        iterated_power=2,
        rank_step_size=2,
        wavelet=False,
        rng=0,
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(_expected_files([2, 6]))

    orig_img = nib.load(testdata["func"])
    for out_file in tmp_path.glob("*.nii.gz"):
        test_img = nib.load(out_file)
        assert test_img.shape == orig_img.shape, out_file.name
        np.testing.assert_allclose(test_img.affine, orig_img.affine)
        assert np.all(np.isfinite(test_img.get_fdata())), out_file.name

    metadata = json.loads((tmp_path / "dataset_description.json").read_text())
    assert metadata["DatasetType"] == "derivative"
    generated_by = metadata["GeneratedBy"][0]
    assert generated_by["Version"] == godec.__version__
    assert generated_by["GODECSettings"] == {
        "method": "greedy",
        "normalization": "vn",
        "wavelet": False,
        "ranks": [2, 6],
        "rank_step_size": 2,
        "iterated_power": 2,
    }


@pytest.mark.parametrize("method", ["greedy", "standard"])
@pytest.mark.parametrize("norm_mode", ["vn", "dm", "none"])
@pytest.mark.parametrize("wavelet", [False, True])
def test_godec_fmri_outputs_add_up(testdata, tmp_path, method, norm_mode, wavelet):
    """For every combination of settings, the output files are consistent with each other."""
    decomposition.godec_fmri(
        testdata["func"],
        testdata["mask"],
        out_dir=tmp_path,
        prefix="TEST_",
        method=method,
        ranks=2,
        norm_mode=norm_mode,
        wavelet=wavelet,
        rng=0,
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(_expected_files([2]))

    mask = nib.load(testdata["mask"]).get_fdata().astype(bool)
    orig = nib.load(testdata["func"]).get_fdata()[mask]
    lowrank, sparse, noise, reconstruction = (
        nib.load(tmp_path / pattern.format(prefix="TEST_", rank=2)).get_fdata()[mask]
        for pattern in (
            "{prefix}desc-GODEC_rank-{rank}_lowrankts.nii.gz",
            "{prefix}desc-GODEC_rank-{rank}_bold.nii.gz",
            "{prefix}desc-GODEC_rank-{rank}_errorts.nii.gz",
            "{prefix}desc-GODECReconstructed_rank-{rank}_bold.nii.gz",
        )
    )
    assert lowrank.shape == orig.shape

    # Tolerances are scaled to the data, which are stored as 32-bit floats.
    atol = 1e-4 * np.abs(orig).max()
    np.testing.assert_allclose(lowrank + sparse, reconstruction, atol=atol)
    np.testing.assert_allclose(reconstruction + noise, orig, atol=atol)

    if norm_mode != "none":
        # The voxel-wise means are restored in the low-rank piece.
        np.testing.assert_allclose(
            reconstruction.mean(axis=1) + noise.mean(axis=1),
            orig.mean(axis=1),
            atol=atol,
        )


def test_godec_fmri_accepts_images_and_creates_out_dir(testdata, tmp_path):
    """Loaded images work as inputs, and missing output folders are created."""
    out_dir = tmp_path / "new" / "folder"
    decomposition.godec_fmri(
        nib.load(testdata["func"]),
        nib.load(testdata["mask"]),
        out_dir=str(out_dir),
        ranks=(2,),
        rng=0,
    )
    # Without a prefix, file names do not start with an underscore.
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(
        _expected_files([2], prefix="")
    )


def test_godec_fmri_reproducible(testdata, tmp_path):
    """The same seed gives the same files."""
    for run in ("run1", "run2"):
        decomposition.godec_fmri(
            testdata["func"],
            testdata["mask"],
            out_dir=tmp_path / run,
            ranks=[4],
            rng=7,
        )

    for out_file in (tmp_path / "run1").glob("*.nii.gz"):
        data1 = nib.load(out_file).get_fdata()
        data2 = nib.load(tmp_path / "run2" / out_file.name).get_fdata()
        np.testing.assert_array_equal(data1, data2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "fast"}, 'method must be "greedy" or "standard"'),
        ({"norm_mode": "zscore"}, 'norm_mode must be "vn", "dm", or "none"'),
    ],
)
def test_godec_fmri_bad_settings(testdata, tmp_path, kwargs, match):
    """Unknown methods and normalization modes raise errors before anything is written."""
    with pytest.raises(ValueError, match=match):
        decomposition.godec_fmri(testdata["func"], testdata["mask"], out_dir=tmp_path, **kwargs)

    assert not list(tmp_path.iterdir())
