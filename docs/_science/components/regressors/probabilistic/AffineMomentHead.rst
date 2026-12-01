Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``(B, 1)``. distribution_parameters also propagates diagonal Gaussian latent moments.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.regressors.probabilistic.affine_moments import AffineMomentHead

   component = AffineMomentHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`RVAE </models/representation_learning/generative/RVAE>`.
