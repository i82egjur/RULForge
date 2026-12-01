Computation and interfaces
--------------------------

The default head takes ``(B, T, input width)`` and returns ``(B, 1)``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.regressors.deterministic.lstm import RULRegressor

   component = RULRegressor(latent_dim=4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
