Contributing
============

Bug reports, questions, and pull requests are welcome on
`GitHub <https://github.com/ME-ICA/godec>`_.


Setting up
----------

Get a copy of the code and install it in "editable" mode with the development tools:

.. code-block:: bash

    git clone https://github.com/ME-ICA/godec.git
    cd godec
    pip install -e ".[all]"
    pre-commit install

The last command makes ``git`` check the formatting of your changes each time you commit.


Running the tests
-----------------

The tests are written for `pytest <https://docs.pytest.org>`_.
To run them in your current environment:

.. code-block:: bash

    pytest

`tox <https://tox.wiki>`_ runs the tests in clean environments,
across several versions of Python and of the packages ``godec`` depends on.
The environments are built with `uv <https://docs.astral.sh/uv/>`_.

========================  ===============================================================
Command                   What it does
========================  ===============================================================
``tox -e py313-latest``   Tests with Python 3.13 and the package versions in ``uv.lock``.
``tox -e py313-min``      Tests with the oldest supported version of each package.
``tox -e py315-pypi``     Tests with the newest version of each package on PyPI.
``tox -e lint``           Checks the code style with ruff.
``tox -e docs``           Builds this documentation and fails on any warning.
``tox``                   Runs all of the above.
========================  ===============================================================


Code style
----------

Code is formatted and checked with `ruff <https://docs.astral.sh/ruff/>`_:

.. code-block:: bash

    ruff format .
    ruff check --fix .

Docstrings follow the `numpydoc <https://numpydoc.readthedocs.io>`_ style.
Please write them in plain language:
say what a function does and what each setting changes before going into technical detail.


Continuous integration
----------------------

Every pull request is checked by `GitHub Actions <https://github.com/ME-ICA/godec/actions>`_:

-   The **Tox** workflow runs the tests and the style checks.
-   The **Docs** workflow builds this documentation.
    To preview the pages changed by a pull request,
    download the ``docs-html`` artifact from the workflow run and open ``index.html``.
    When a pull request is merged into ``main``,
    the same workflow publishes the documentation to https://me-ica.github.io/godec/.


Updating the supported versions
-------------------------------

``godec`` follows `SPEC 0 <https://scientific-python.org/specs/spec-0000/>`_.
When a Python or package version reaches the end of its support window:

1.  Raise the minimum version in ``pyproject.toml`` (and the classifiers, for Python).
2.  Update the environment lists in ``tox.ini`` and ``.github/workflows/tox.yml``.
3.  Run ``uv lock --upgrade`` to refresh ``uv.lock``.
4.  Update the table in ``docs/installation.rst``.


Making a release
----------------

Version numbers come from ``git`` tags.
Publishing a release on GitHub builds the package and uploads it to PyPI.
