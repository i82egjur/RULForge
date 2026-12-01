Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``Four (B, 1) tensors``. Normal-inverse-gamma gamma, nu, alpha, beta. The adversarial predictor exposes the point location through its evaluation adapter.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.evidential_head import EvidentialHead

   component = EvidentialHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
