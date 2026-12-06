"""Tests for the godec.utils module."""

import argparse

import numpy as np
import pytest
import pywt

from godec import utils


def test_is_valid_file(tmp_path):
    """Existing files and None are returned unchanged."""
    parser = argparse.ArgumentParser()
    existing_file = tmp_path / "file.txt"
    existing_file.write_text("contents")

    assert utils.is_valid_file(parser, str(existing_file)) == str(existing_file)
    assert utils.is_valid_file(parser, None) is None


def test_is_valid_file_missing(tmp_path, capsys):
    """A missing file makes the parser exit with an error message."""
    parser = argparse.ArgumentParser()
    missing_file = tmp_path / "missing.txt"

    with pytest.raises(SystemExit):
        utils.is_valid_file(parser, str(missing_file))

    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("values", "thresh", "expected"),
    [
        ([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], 1, [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
        ([-3.0, 0.5, 3.0], 0, [-3.0, 0.5, 3.0]),
        ([-3.0, 0.5, 3.0], 10, [0.0, 0.0, 0.0]),
    ],
)
def test_wthresh(values, thresh, expected):
    """Soft thresholding shrinks values toward zero and zeroes out the small ones."""
    out = utils.wthresh(np.array(values), thresh)
    np.testing.assert_allclose(out, expected)


def test_wthresh_matches_pywt():
    """Soft thresholding matches the PyWavelets implementation, and preserves shape."""
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((6, 7))
    out = utils.wthresh(arr, 0.5)
    assert out.shape == arr.shape
    np.testing.assert_allclose(out, pywt.threshold(arr, 0.5, mode="soft"))


@pytest.mark.parametrize("n_columns", [16, 17, 75])
def test_dwtmat(n_columns):
    """Each row holds the approximation and then the detail coefficients of that row."""
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((5, n_columns))

    arr_wt, n_approx = utils.dwtmat(arr)

    assert arr_wt.shape[0] == arr.shape[0]
    assert arr_wt.shape[1] == 2 * n_approx
    for i_row in range(arr.shape[0]):
        approximation, detail = pywt.dwt(arr[i_row], "db2")
        assert len(approximation) == n_approx
        np.testing.assert_allclose(arr_wt[i_row], np.hstack((approximation, detail)))


@pytest.mark.parametrize("n_columns", [16, 17, 75, 239, 240])
def test_dwtmat_idwtmat_round_trip(n_columns):
    """The inverse transform recovers the original data when it is told the original size."""
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((5, n_columns))

    arr_wt, n_approx = utils.dwtmat(arr)
    arr_iwt = utils.idwtmat(arr_wt, n_approx, n_columns=n_columns)

    assert arr_iwt.shape == arr.shape
    np.testing.assert_allclose(arr_iwt, arr, atol=1e-10)


@pytest.mark.parametrize("n_columns", [16, 17, 75, 239, 240])
def test_idwtmat_without_n_columns(n_columns):
    """Without the original size, odd-length inputs come back with one extra column."""
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((5, n_columns))

    arr_wt, n_approx = utils.dwtmat(arr)
    arr_iwt = utils.idwtmat(arr_wt, n_approx)

    assert arr_iwt.shape == (5, n_columns + (n_columns % 2))
    np.testing.assert_allclose(arr_iwt[:, :n_columns], arr, atol=1e-10)


@pytest.mark.parametrize("n_columns", [0, 16, 19, 20])
def test_idwtmat_bad_n_columns(n_columns):
    """A size that the coefficients could not have come from is an error."""
    rng = np.random.default_rng(0)
    arr_wt, n_approx = utils.dwtmat(rng.standard_normal((5, 17)))

    with pytest.raises(ValueError, match="n_columns must be 17 or 18"):
        utils.idwtmat(arr_wt, n_approx, n_columns=n_columns)
