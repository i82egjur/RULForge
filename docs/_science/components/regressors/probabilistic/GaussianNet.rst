Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``Two (B, output_dim) tensors with output_dim=1 for scalar RUL``. Gaussian mean and positive standard deviation.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.layers.distributions import GaussianNet

   component = GaussianNet(4, 1).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`SAMSVAE </models/representation_learning/generative/SAMSVAE>`.
