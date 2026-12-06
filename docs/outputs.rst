Output files
============

:func:`~godec.decomposition.godec_fmri` and the ``godec`` command write their results to the
output folder.
GODEC is run once for each rank you ask for, and each run produces four images.
In the names below, ``<rank>`` stands for the rank,
and ``[prefix_]`` stands for the optional prefix.

``dataset_description.json``
    A small text file that records the version of ``godec`` and the settings that were used.

``[prefix_]rank-<rank>_desc-GODEC_lowrankts.nii.gz``
    The **low-rank** piece: the signals that are shared across many voxels.

``[prefix_]rank-<rank>_desc-GODEC_bold.nii.gz``
    The **sparse** piece: the larger, more local signals that the low-rank piece does not
    explain.

``[prefix_]rank-<rank>_desc-GODECReconstructed_bold.nii.gz``
    The **reconstruction**: the low-rank piece plus the sparse piece.

``[prefix_]rank-<rank>_desc-GODEC_errorts.nii.gz``
    The **noise** piece: what is left of the data after removing the reconstruction.

All four images have the same shape as the input scan.
Voxels outside of the mask are set to zero.


How the pieces relate to the input
----------------------------------

Inside the mask, the pieces add up to the input scan::

    input = low-rank + sparse + noise
          = reconstruction + noise

The average value of each voxel is kept in the low-rank piece (and so in the reconstruction).
The sparse and noise pieces vary around zero.
