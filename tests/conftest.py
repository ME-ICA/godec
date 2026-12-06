"""Fixtures shared by the godec tests."""

from pathlib import Path

import numpy as np
import pytest
from nilearn import masking

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def testdata():
    """Paths to, and masked data from, the downsampled fMRI test dataset."""
    func_file = DATA_DIR / (
        "sub-04570_task-rest_echo-2_space-scanner_desc-partialPreproc_res-5mm_bold.nii.gz"
    )
    mask_file = DATA_DIR / "sub-04570_task-rest_space-scanner_desc-brain_res-5mm_mask.nii.gz"
    data_array = masking.apply_mask(str(func_file), str(mask_file)).T
    return {
        "func": str(func_file),
        "mask": str(mask_file),
        "data_array": data_array,
    }


@pytest.fixture
def synthetic():
    """Create a tall matrix that is exactly rank 3, plus 50 large spikes."""
    rng = np.random.default_rng(42)
    n_samples, n_features, rank, card = 200, 40, 3, 50

    low_rank = rng.standard_normal((n_samples, rank)) @ rng.standard_normal((rank, n_features))

    sparse = np.zeros(n_samples * n_features)
    spike_idx = rng.choice(sparse.size, size=card, replace=False)
    sparse[spike_idx] = rng.choice([-20.0, 20.0], size=card)
    sparse = sparse.reshape(n_samples, n_features)

    return {
        "data": low_rank + sparse,
        "low_rank": low_rank,
        "sparse": sparse,
        "rank": rank,
        "card": card,
    }
