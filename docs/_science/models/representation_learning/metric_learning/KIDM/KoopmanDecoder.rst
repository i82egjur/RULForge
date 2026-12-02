Computation and interfaces
--------------------------

Input representation is ``vector``. Sensor sequence (B, seq_len, output_dim). Latent vector, optionally advanced by a dynamics operator.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.koopman_decoder import KoopmanDecoder

   component = KoopmanDecoder(3, 6, 4, hidden_dim=8).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 3))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`KIDM </models/representation_learning/metric_learning/KIDM>`.
