Using godec in Python
=====================

There are three main functions. All of them can be imported straight from ``godec``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Use it when...
   * - :func:`~godec.decomposition.godec_standard`
     - you have an array and want to set how many sparse values to keep.
   * - :func:`~godec.decomposition.godec_greedy_semisoft`
     - you have an array and want the faster, threshold-based method.
   * - :func:`~godec.decomposition.godec_fmri`
     - you have an fMRI file and want the results saved as NIfTI files.


Decomposing an array
--------------------

Both array functions take a two-dimensional array and return five arrays.

.. code-block:: python

    import numpy as np
    from godec import godec_standard

    # Make some example data: two shared patterns plus ten large spikes.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((500, 2)) @ rng.standard_normal((2, 50))
    data[rng.integers(500, size=10), rng.integers(50, size=10)] += 20

    low_rank, sparse, reconstruction, noise, rmse = godec_standard(
        data,
        rank=2,
        card=10,
        rng=0,
    )

The first four outputs have the same shape as ``data``,
and ``low_rank + sparse + noise`` always adds up to ``data``.
The last output tracks the error at each step of the algorithm.

The greedy method is called in the same way:

.. code-block:: python

    from godec import godec_greedy_semisoft

    low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(
        data,
        rank=2,
        tau=5,
        rng=0,
    )

.. note::

    The ``rank`` of the greedy method must be a multiple of ``rank_step_size``,
    which is 2 by default.
    For an odd rank, set ``rank_step_size=1``.


Getting the same result every time
----------------------------------

GODEC uses random numbers, so two runs give slightly different results.
To make a run repeatable, pass any whole number as ``rng``:

.. code-block:: python

    out1 = godec_standard(data, rank=2, card=10, rng=42)
    out2 = godec_standard(data, rank=2, card=10, rng=42)
    assert np.array_equal(out1[0], out2[0])


Decomposing an fMRI scan
------------------------

:func:`~godec.decomposition.godec_fmri` handles the reading, rescaling, and writing for you.
It needs a 4D fMRI image and a brain mask.

.. code-block:: python

    from godec import godec_fmri

    godec_fmri(
        "sub-01_task-rest_bold.nii.gz",
        "sub-01_task-rest_desc-brain_mask.nii.gz",
        out_dir="godec_results",
        prefix="sub-01_task-rest",
        method="greedy",
        ranks=[2, 4],
        norm_mode="vn",
    )

This runs GODEC twice (once with a rank of 2 and once with a rank of 4)
and writes the pieces to the ``godec_results`` folder.
See :doc:`outputs` for a description of each file.

Before the decomposition, each voxel's time series is rescaled.
The ``norm_mode`` argument controls how:

- ``"vn"`` (the default) subtracts the mean and divides by the standard deviation,
  so that every voxel counts equally.
- ``"dm"`` only subtracts the mean.
- ``"none"`` leaves the data alone.

The rescaling is undone before the files are saved,
so the outputs are in the same units as the input.

.. tip::

    With ``norm_mode="vn"``, make sure that the mask leaves out voxels whose signal never
    changes. Their standard deviation is zero, and dividing by zero produces invalid values.


Seeing what godec is doing
--------------------------

``godec`` reports its progress with Python's :mod:`logging` module.
Messages are hidden unless you ask for them:

.. code-block:: python

    import logging

    logging.basicConfig(level=logging.INFO)


Giving credit
-------------

If you use ``godec`` in your work, please cite the papers that introduced the algorithms.
They are listed on the :doc:`how_it_works` page.
If `duecredit <https://github.com/duecredit/duecredit>`_ is installed,
``godec`` registers these citations for you.
