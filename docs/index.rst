godec: Go Decomposition in Python
=================================

``godec`` splits a table of numbers (a matrix) into three simpler pieces:

- a **low-rank** piece, which holds the patterns that are shared across the whole matrix,
- a **sparse** piece, which holds a small number of large, isolated values, and
- a **noise** piece, which holds everything else.

This is called *Go Decomposition*, or GODEC :footcite:p:`zhou2011godec`.
The package works on any NumPy array,
and it also comes with tools for running GODEC on fMRI scans,
where it can be used to separate widespread signals from local ones.

.. code-block:: python

    import numpy as np
    from godec import godec_greedy_semisoft

    data = np.random.default_rng(0).standard_normal((100, 20))
    low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(data, rank=2)

New here? Start with :doc:`installation`, then read :doc:`how_it_works` and :doc:`usage`.

.. toctree::
   :maxdepth: 2
   :caption: Using godec

   installation
   how_it_works
   usage
   cli
   outputs
   auto_examples/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   changes
   contributing

References
----------

.. footbibliography::
