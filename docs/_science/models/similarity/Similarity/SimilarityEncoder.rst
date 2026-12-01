Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, T, hidden_dims[-1])``. Attention uses an optional validity mask for padded histories. Optional Boolean validity mask (B, T).

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.similarity.autoencoders.encoder import SimilarityEncoder

   windows = torch.randn(3, 8, 4)
   encoder = SimilarityEncoder(
       input_dim=4,
       hidden_dims=[6, 4],
       num_heads=2,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Similarity </models/similarity/Similarity>`.
