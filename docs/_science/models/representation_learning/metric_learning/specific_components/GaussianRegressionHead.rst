Computation and interfaces
--------------------------

The default head takes ``Two (B, input width) tensors with location and scale`` and returns ``Two (B,) tensors``. Gaussian mean and positive standard deviation.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.gaussian_head import GaussianRegressionHead

   component = GaussianRegressionHead(4).eval()
   with torch.no_grad():
       result = component(torch.zeros(2, 4), torch.ones(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
