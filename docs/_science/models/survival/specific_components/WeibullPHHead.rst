Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``(B, formulation width)``. Raw Weibull parameters, discrete logits or Cox scores.

Set ``input_dim`` to the width of the upstream feature vector. The output is ``(log risk, baseline log scale, baseline raw shape)`` per row, with the last two parameters shared across rows.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.survival.heads.weibull_ph import WeibullPHHead

   component = WeibullPHHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
