Installation
============

Install from source
-------------------

Activate an isolated Python environment. For CPU execution, select the CPU
build for your system with the
`PyTorch installation selector <https://pytorch.org/get-started/locally/>`_.
Install that build first, then run the following from the source directory.

.. code-block:: bash

   python -m pip install .
   python -c "from rulforge.methods import DirectRegression; print(DirectRegression.__name__)"

You can then run the :doc:`quickstart` and :doc:`FD001 walkthrough <fd001>`
from any directory.

Package requirements and verified configurations
-------------------------------------------------

The package metadata accepts Python 3.7 and later to preserve experimental
installations. The proposed stable support policy starts at Python 3.11,
subject to release approval and CI evidence for each supported combination.

- The modern CPU matrix covers Python 3.9 with PyTorch 2.6.0 and
  Python 3.11 and 3.13 with PyTorch 2.15.0. Consult the CI results for the
  source revision you are using. The docs are built with Python 3.13.
- The legacy compatibility baseline is Linux, Python 3.7.12, PyTorch 1.0.1,
  NumPy 1.19.2, SciPy 1.6.2 and scikit-learn 1.0.2 on CPU.
- The runtime dependencies have lower bounds at that verified legacy
  combination. Each dependency's own platform and Python requirements
  further limit what pip can install. Other combinations require validation.
- For GPU execution, select a PyTorch build that supports the device and
  driver. The CPU matrix covers CPU execution.

The ``docs`` extra is for the modern Sphinx build. The ``test`` extra
supplies additional dependencies for repository tests. The experimental
``quantum`` extra uses TorchQuantum and requires a separately compatible
PyTorch environment. Classical configurations use the base package.

Preconfigured legacy environment
--------------------------------

Use the following only in an existing Python 3.7 environment with the
verified runtime dependencies, setuptools 65.6.3 and wheel 0.38.4 already
installed.

.. code-block:: bash

   python -m pip install --no-deps --no-build-isolation .
