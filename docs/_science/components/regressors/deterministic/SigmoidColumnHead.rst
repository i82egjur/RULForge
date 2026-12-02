Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``(B, 1)``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.regressors.deterministic.sigmoid_column import SigmoidColumnHead

   component = SigmoidColumnHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`SRGAN </models/representation_learning/generative/SRGAN>`.
