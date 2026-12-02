Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``Two (B, T, latent_dim) tensors``. Per-time-step dense encoder used in independent labelled and unlabelled branches. Diagonal Gaussian mean and log variance.

.. dropdown:: Configured variants

   * ``variational_dense`` uses the ``logvar_sequence`` contract.
   * ``feature_sequence_mlp`` uses the ``feature_logvar_sequence`` contract.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.dense_gaussian import DenseVariationalEncoder

   windows = torch.randn(3, 8, 4)
   encoder = DenseVariationalEncoder(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`CVAE </models/representation_learning/generative/CVAE>`.
