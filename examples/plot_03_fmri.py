"""
Denoise an fMRI scan
====================

This example runs GODEC on a small resting-state fMRI scan and looks at the pieces it
produces.

The scan comes from the ``tests/data`` folder of the
`godec repository <https://github.com/ME-ICA/godec>`_.
It was shrunk to large (5 mm) voxels so that it is quick to process.
"""

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from godec import godec_fmri

# %%
# Find the data
# -------------
# We need two files: the scan itself, and a mask that marks which voxels are inside the brain.
# This example expects to be run from the ``examples`` folder of the repository.
# To use your own data, point these two variables to your own files.
data_dir = Path.cwd().parent / "tests" / "data"

func_file = data_dir / (
    "sub-04570_task-rest_echo-2_space-scanner_desc-partialPreproc_res-5mm_bold.nii.gz"
)
mask_file = data_dir / "sub-04570_task-rest_space-scanner_desc-brain_res-5mm_mask.nii.gz"

func_img = nib.load(func_file)
print(f"The scan has {func_img.shape[3]} time points.")

# %%
# Run GODEC
# ---------
# :func:`~godec.decomposition.godec_fmri` does all of the work.
# It reads the scan, rescales each voxel, runs GODEC, and writes the pieces to a folder.
#
# We ask for a low-rank piece with a rank of 4, and use a temporary folder for the outputs.
out_dir = Path(tempfile.mkdtemp())

godec_fmri(
    func_file,
    mask_file,
    out_dir=out_dir,
    prefix="sub-04570",
    method="greedy",
    ranks=[4],
    norm_mode="vn",
    rng=0,
)

for path in sorted(out_dir.iterdir()):
    print(path.name)

# %%
# Look at the pieces
# ------------------
# A "carpet plot" shows a whole scan in one picture.
# Each row is a voxel, each column is a time point, and the shade shows the signal.
# We subtract each voxel's average and divide by its spread first,
# so that all voxels are on the same scale.
mask = nib.load(mask_file).get_fdata().astype(bool)

files = {
    "Original scan": func_file,
    "Low-rank piece": out_dir / "sub-04570_rank-4_desc-GODEC_lowrankts.nii.gz",
    "Sparse piece": out_dir / "sub-04570_rank-4_desc-GODEC_bold.nii.gz",
    "Noise piece": out_dir / "sub-04570_rank-4_desc-GODEC_errorts.nii.gz",
}
pieces = {name: nib.load(path).get_fdata()[mask] for name, path in files.items()}

voxel_spread = pieces["Original scan"].std(axis=1, keepdims=True)

fig, axes = plt.subplots(nrows=4, figsize=(8, 10), sharex=True, layout="constrained")
for ax, (name, piece) in zip(axes, pieces.items(), strict=True):
    carpet = (piece - piece.mean(axis=1, keepdims=True)) / voxel_spread
    ax.imshow(carpet, aspect="auto", cmap="gray", vmin=-2, vmax=2, interpolation="none")
    ax.set_title(name)
    ax.set_ylabel("Voxel")

axes[-1].set_xlabel("Time point")

# %%
# The low-rank piece shows vertical stripes.
# These are changes that happen across most of the brain at the same time,
# which often come from breathing or head motion rather than from brain activity.
# The sparse piece holds the larger, more local changes that are left once those widespread
# signals are removed.
#
# Check that the pieces add up
# ----------------------------
# Nothing is lost along the way: the three pieces sum to the original scan.
total = pieces["Low-rank piece"] + pieces["Sparse piece"] + pieces["Noise piece"]
largest_difference = np.abs(total - pieces["Original scan"]).max()
print(f"Largest difference from the original scan: {largest_difference:.4f}")
print(f"Largest value in the original scan: {pieces['Original scan'].max():.1f}")

# %%
# How much of the signal is in each piece?
# ----------------------------------------
# We can compare the size of the changes over time in each piece with those in the scan.
total_variance = pieces["Original scan"].var(axis=1).sum()
for name in ("Low-rank piece", "Sparse piece", "Noise piece"):
    share = pieces[name].var(axis=1).sum() / total_variance
    print(f"{name}: {share:.0%} of the scan's variance")

plt.show()
