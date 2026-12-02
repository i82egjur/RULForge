Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, head_output)``. Fixed input length and channels. The preset fuses time and sensor branches.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.attention.transformer.gated import GatedTransformerEncoder

   windows = torch.randn(3, 8, 4)
   encoder = GatedTransformerEncoder(
       seq_size=8,
       in_chans=4,
       embed_dim=8,
       depth=1,
       num_heads=2,
       head_output=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Gated Transformer regression </models/direct_regression/available_architectures/transformer/GCUTransformer>`.
