Computation and interfaces
--------------------------

Input is Prepared sensor windows (B, T, C) or label sequences (B, T, 1) in the SAM label branch. The default output is ``Two (B, T, hidden_dim) directional streams``. Returns two aligned GRU sequences. The composition selects sensor or label input.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.attention_gru import SAMBiGRU

   windows = torch.randn(3, 8, 4)
   encoder = SAMBiGRU(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`SAMSVAE </models/representation_learning/generative/SAMSVAE>`.
