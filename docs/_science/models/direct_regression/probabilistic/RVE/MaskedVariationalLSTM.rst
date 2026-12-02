Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``Two (B, latent_dim) tensors``. Masks a time step when every channel equals -99. Diagonal Gaussian mean and log variance. Implicit mask for all-channel -99 at a time step.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.masked_gaussian import MaskedVariationalLSTM

   windows = torch.randn(3, 8, 4)
   encoder = MaskedVariationalLSTM(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`RVE </models/direct_regression/probabilistic/RVE>`.
