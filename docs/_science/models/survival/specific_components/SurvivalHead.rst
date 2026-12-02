Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``(B, formulation width)``. Raw Weibull parameters, discrete logits or Cox scores.

Set ``input_dim`` to the width of the upstream feature vector and ``output_dim`` to the number of raw parameters required by the survival likelihood.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.survival.heads.survival_head import SurvivalHead

   component = SurvivalHead(4, 2).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`CoxPH </models/survival/CoxPH>`, :doc:`DeepHit </models/survival/DeepHit>`, :doc:`WeibullRUL </models/survival/WeibullRUL>`, :doc:`DiscreteWeibullRUL </models/survival/DiscreteWeibullRUL>`.
