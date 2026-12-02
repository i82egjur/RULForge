Installation
============

Install from source
-------------------

Activate an isolated Python environment. For CPU execution, first install a
CPU PyTorch build for the environment. From the RULForge checkout run:

.. code-block:: bash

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

The ``docs``, ``test`` and ``quantum`` extras install documentation tools,
benchmark test dependencies, and TorchQuantum, respectively. The
TorchQuantum backend is experimental and has its own environment requirements.

Verified environment
--------------------

The legacy release regression suite ran on Linux with Python 3.7.12,
PyTorch 1.0.1, NumPy 1.19.2, SciPy 1.6.2 and scikit-learn 1.0.2 on CPU.
The build used setuptools 65.6.3 and wheel 0.38.4. GPU execution depends
on a compatible driver and remains to be verified for this release.
For the preconfigured legacy environment, preserve its installed versions
with ``python -m pip install --no-deps --no-build-isolation .``.

The candidate was also installed and exercised in an isolated Linux
Python 3.13 environment using PyTorch 2.15.0+cpu. The modern CI matrix
checks the other proposed Python and PyTorch combinations.

Continue to the :doc:`quickstart`.
