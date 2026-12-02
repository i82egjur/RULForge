Installation
============

Install from source
-------------------

From the root of the RULForge checkout, create and activate a virtual
environment using an available Python interpreter. On Linux and macOS:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install .
   python -c "from rulforge.methods import DirectRegression; print(DirectRegression.__name__)"

Package requirements
--------------------

The package declares Python 3.7 or newer and depends on NumPy, SciPy,
PyTorch, and scikit-learn. The package metadata does not pin their versions.
Each dependency's own Python and platform requirements determine which
versions can be installed together.

The Quickstart examples run on CPU. For GPU use, select a PyTorch build
that supports your hardware and drivers.

Verified environment
--------------------

The current examples were verified on Linux with Python 3.13, PyTorch 2.15
(CPU), NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.9.1. The repository
also records earlier validation with Python 3.7.12 and PyTorch 1.0.1.
These are tested configurations. The declared Python range alone does not
specify a compatible dependency combination for every platform.

Continue to the :doc:`quickstart`.
