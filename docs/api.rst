API reference
=============

This page lists every function in ``godec``.
Click on a name for a full description of what the function does,
what to give it, and what it gives back.

.. currentmodule:: godec


Main functions
--------------

These are the functions most people need.
They can be imported straight from ``godec``,
for example ``from godec import godec_fmri``.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   decomposition.godec_standard
   decomposition.godec_greedy_semisoft
   decomposition.godec_fmri


Helper functions
----------------

These smaller building blocks are used by the main functions.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   utils.wthresh
   utils.dwtmat
   utils.idwtmat
   utils.is_valid_file
