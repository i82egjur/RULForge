Computation and interfaces
--------------------------

Input representation is ``masked_sequence``. Sensor sequence (B, T, output_dim). Optional Boolean validity mask (B, T).

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.similarity.autoencoders.decoder import SimilarityDecoder

   component = SimilarityDecoder(1, 4, [4], 2).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 1))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Similarity </models/similarity/Similarity>`.
