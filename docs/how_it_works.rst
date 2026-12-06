How GODEC works
===============

This page explains the idea behind GODEC in plain language.
For the math, see the papers listed at the bottom of the page.


The big idea
------------

Picture a video from a security camera, with people walking past a wall.
Every frame is mostly the same wall.
On top of the wall, there are a few moving people, and there is a little camera grain.

GODEC pulls these three things apart.
It takes a matrix of data, :math:`X`, and writes it as a sum:

.. math::

    X = L + S + G

:math:`L`, the **low-rank** piece
    The part that is shared across the whole matrix: the wall.
    "Low-rank" means that it can be built from only a few basic patterns.
    The number of patterns is called the *rank*, and you choose it.

:math:`S`, the **sparse** piece
    A small number of large values that do not fit the shared patterns: the people.
    "Sparse" means that most of its values are exactly zero.

:math:`G`, the **noise** piece
    Whatever is left over: the camera grain.

In the video, each column of the matrix is one frame and each row is one pixel.
For fMRI data, each row is one voxel (a small cube of the brain)
and each column is one time point.
There, the low-rank piece holds signals that show up across much of the brain at once,
and the sparse piece holds signals that are more local.


How the algorithm finds the pieces
----------------------------------

GODEC goes back and forth between two simple steps:

1.  **Update the low-rank piece.**
    Take the data, remove the current sparse piece,
    and find the best description of what remains that uses only a few patterns.
2.  **Update the sparse piece.**
    Take the data, remove the new low-rank piece,
    and keep only the largest values of what remains.

These steps are repeated until the pieces stop changing, or until a limit is reached.

To stay fast on large matrices, the first step uses random numbers to make a quick, rough
sketch of the data instead of an exact (and slow) calculation.
This is why the result can differ slightly from run to run.
Pass a seed with the ``rng`` argument to get the same result every time.


The two flavors
---------------

``godec`` has two versions of the algorithm.

Standard GODEC (:func:`~godec.decomposition.godec_standard`)
    The original method :footcite:p:`zhou2011godec`.
    You choose the rank of the low-rank piece (``rank``)
    and the number of values that may be non-zero in the sparse piece (``card``).

Greedy semi-soft GODEC (:func:`~godec.decomposition.godec_greedy_semisoft`)
    A faster method, also called GreBsmo :footcite:p:`zhou2013greedy`.
    It is *greedy*: the low-rank piece starts simple and grows a few patterns at a time.
    It is *semi-soft*: rather than keeping a fixed number of sparse values,
    it keeps every value larger than a threshold (``tau``),
    and shrinks those values toward zero by that threshold.

Both functions return the same five things:
the low-rank piece, the sparse piece, their sum (the "reconstruction"),
the noise piece, and a record of how the error changed as the algorithm ran.


Choosing the settings
---------------------

``rank``
    Start small. A rank of 2 to 4 is typical for fMRI data.
    A larger rank moves more of the data into the low-rank piece.

``card`` (standard method)
    The number of values the sparse piece may hold.
    If you leave it out, there is no limit, so the sparse piece takes everything that the
    low-rank piece does not explain and no noise is left.

``tau`` (greedy method)
    The threshold for the sparse piece, in the same units as the data.
    A larger threshold gives a sparser sparse piece and more noise.
    The default of 1 is meant for data that were scaled so that each row has a standard
    deviation of 1.

``iterated_power``
    How hard the algorithm works on each update.
    Larger values are more accurate but slower.


References
----------

.. footbibliography::
