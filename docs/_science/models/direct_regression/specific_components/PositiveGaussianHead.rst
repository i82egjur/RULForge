Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``Two (B, 1) tensors``. Gaussian mean and positive standard deviation.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.positive_gaussian import PositiveGaussianHead

   component = PositiveGaussianHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Conditional Gaussian regression </models/direct_regression/probabilistic/index>`.
