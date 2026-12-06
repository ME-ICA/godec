What's new
==========

Unreleased
----------

Changed
~~~~~~~

- ``godec`` now needs Python 3.13 or newer, NumPy 2.2 or newer, SciPy 1.15 or newer,
  nilearn 0.12 or newer, and PyWavelets 1.9 or newer, following SPEC 0.
- The package is built with ``hatchling`` from a single ``pyproject.toml`` file,
  and the code lives in a ``src`` folder.
- The test data are no longer installed with the package.
- scikit-learn is no longer imported by ``godec`` itself.
- The ``rank`` entity now comes before ``desc`` in the names of the files that
  :func:`~godec.decomposition.godec_fmri` writes
  (for example, ``rank-2_desc-GODEC_bold.nii.gz`` instead of
  ``desc-GODEC_rank-2_bold.nii.gz``).

Added
~~~~~

- A ``rng`` argument on :func:`~godec.decomposition.godec_standard`,
  :func:`~godec.decomposition.godec_greedy_semisoft`, and
  :func:`~godec.decomposition.godec_fmri`, and a ``--seed`` option on the command line,
  for repeatable results.
  Because the functions now draw from their own random number generator,
  :func:`numpy.random.seed` no longer affects them.
- A ``--version`` option on the command line.
- The chosen method is now recorded in ``dataset_description.json``.
- Clear error messages for settings that are out of range.
- A ``n_columns`` argument on :func:`~godec.utils.idwtmat`, which crops the extra column
  that the inverse wavelet transform returns for data with an odd number of columns
  (`#4 <https://github.com/ME-ICA/godec/issues/4>`_).
- This documentation.

Fixed
~~~~~

- :func:`~godec.decomposition.godec_fmri` no longer starts file names with an underscore
  when no prefix is given.
- :func:`~godec.decomposition.godec_fmri` creates the output folder if it does not exist.
- :func:`~godec.decomposition.godec_fmri` raises an error for an unknown ``method`` or
  ``norm_mode`` instead of quietly falling back to another one.
