Computation and interfaces
--------------------------

Input is Sensor windows (B, C, T). The default output is ``(B, output_size)``. Alternating convolutions constrain usable window length.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.convolutional.cnn import Encoder

   windows = torch.randn(3, 4, 8)
   encoder = Encoder(
       in_channels=4,
       base_filters=4,
       kernel_size=3,
       num_layers=2,
       latent_dim=4,
       seq_len=8,
       dropout=0.1,
       norm_outputs=True,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Convolutional regression </models/direct_regression/available_architectures/convolutional/CNN>`, :doc:`Paired CNN reconstruction </models/representation_learning/reconstruction/AE>`, :doc:`RBM </models/representation_learning/generative/RBM>`, :doc:`SSL </models/representation_learning/metric_learning/SSL>`.
