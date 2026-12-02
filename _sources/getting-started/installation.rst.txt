Installation
============

Install from source
-------------------

From the root of the RULForge checkout, create and activate a virtual
environment with the dependencies and build tools already available. For example, from a compatible environment:

.. code-block:: bash

   python -m pip install --no-deps --no-build-isolation .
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

The sequential release regression suite ran on Linux with Python 3.7.12,
PyTorch 1.0.1, NumPy 1.19.2, SciPy 1.6.2 and scikit-learn 1.0.2 on CPU.
The build used setuptools 65.6.3 and wheel 0.38.4. GPU execution depends
on a compatible driver and remains to be verified for this release.

Continue to the :doc:`quickstart`.
