Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, T, hidden_dim) per weight draw``. Unrolls across the window. The enclosing predictor aggregates posterior draws. Flipout Gaussian weight posterior with KL available through kl_loss.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.variational.recurrent.bayesian_lstm import FlipoutLSTMEncoder

   windows = torch.randn(3, 8, 4)
   encoder = FlipoutLSTMEncoder(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Recurrent Flipout regression </models/direct_regression/probabilistic/FlipoutRegression>`.
