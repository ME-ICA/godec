Installation
============

``godec`` needs Python 3.13 or newer.

Install the latest version from GitHub with ``pip``:

.. code-block:: bash

    pip install git+https://github.com/ME-ICA/godec.git

To check that it worked, ask for the version number:

.. code-block:: bash

    godec --version


What gets installed
-------------------

``pip`` installs these packages for you if you do not have them:

=================  ===============  ==============================================
Package            Oldest version   What godec uses it for
=================  ===============  ==============================================
`NumPy`_           2.2              Arrays and linear algebra.
`SciPy`_           1.15             Matrix factorizations.
`nilearn`_         0.12             Reading and writing fMRI images.
`PyWavelets`_      1.9              The optional wavelet transform.
=================  ===============  ==============================================

.. _NumPy: https://numpy.org
.. _SciPy: https://scipy.org
.. _nilearn: https://nilearn.github.io
.. _PyWavelets: https://pywavelets.readthedocs.io


Which versions are supported
----------------------------

``godec`` follows `SPEC 0`_, a schedule shared by many scientific Python packages:

- a Python version is supported for three years after its release, and
- a version of one of the packages above is supported for two years after its release.

The tests are run with both the oldest and the newest supported versions.

.. _SPEC 0: https://scientific-python.org/specs/spec-0000/


Optional extras
---------------

If you use `duecredit`_ to keep track of the papers behind the software you run,
install it alongside ``godec``:

.. code-block:: bash

    pip install "godec[duecredit] @ git+https://github.com/ME-ICA/godec.git"

.. _duecredit: https://github.com/duecredit/duecredit


Installing for development
--------------------------

To work on ``godec`` itself, see :doc:`contributing`.
