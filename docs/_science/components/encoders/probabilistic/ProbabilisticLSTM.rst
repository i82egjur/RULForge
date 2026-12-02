Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``Two (B, num_hidden2_lstm) tensors``. Optional prepared-input return is used by the reconstruction plan. Diffusion mode returns a diffusion coefficient in the second tensor. Diagonal Gaussian location and positive scale.

.. dropdown:: Configured variants

   * ``probabilistic_lstm`` uses the ``normal`` contract.
   * ``diffusion_lstm`` uses the ``diffusion`` contract.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.probabilistic.gaussian_recurrent import ProbabilisticLSTM

   windows = torch.randn(3, 8, 4)
   encoder = ProbabilisticLSTM(
       input_dim=4,
       seq_len=8,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`KoopmanVAE </models/representation_learning/metric_learning/KoopmanVAE>`, :doc:`RVAE </models/representation_learning/generative/RVAE>`.
