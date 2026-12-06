Using godec from the command line
=================================

Installing the package also installs a ``godec`` command,
which runs :func:`~godec.decomposition.godec_fmri` without any Python code.

For example, to denoise a scan with the greedy method at ranks 2 and 4:

.. code-block:: bash

    godec \
        --data sub-01_task-rest_bold.nii.gz \
        --mask sub-01_task-rest_desc-brain_mask.nii.gz \
        --out-dir godec_results \
        --prefix sub-01_task-rest \
        --ranks 2 4

See :doc:`outputs` for a description of the files this creates.


All options
-----------

.. argparse::
   :ref: godec.workflows.godec._get_parser
   :prog: godec
