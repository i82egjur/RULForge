Computation and interfaces
--------------------------

Input representation is ``conditional_noise``. Synthetic sensor windows (B, T, C) or (B, C, T) according to output layout. Noise (B, noise_dim) and conditioning RUL (B, 1).

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.conditional_generator import ConditionalGenerator

   component = ConditionalGenerator(4, 6, noise_dim=3).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 3), torch.ones(2, 1))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`SRGAN </models/representation_learning/generative/SRGAN>`.
