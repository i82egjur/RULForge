Computation and interfaces
--------------------------

Input representation is ``vector``. Sensor sequence (B, seq_len, output_dim). Vector input or an explicit draw from a Gaussian latent.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.decoders.recurrent.attention import AttentionDecoder

   component = AttentionDecoder(3, 6, 4, num_layers_lstm=1, num_hidden_lstm=8).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 3))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`RVAE </models/representation_learning/generative/RVAE>`.
