Computation and interfaces
--------------------------

Input windows have shape ``(batch, time, channels)``. The encoder
transposes internally for Conv1d and returns ``(batch, output_size)``.
The alternating valid and causal convolutions determine the minimum window length.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.encoders import TemporalConvEncoder

   windows = torch.randn(3, 8, 4)
   encoder = TemporalConvEncoder(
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
   assert representation.shape == (3, 4)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Convolutional regression </models/direct_regression/available_architectures/convolutional/CNN>`, :doc:`Paired CNN reconstruction </models/representation_learning/reconstruction/AE>`, :doc:`RBM </models/representation_learning/generative/RBM>`, :doc:`SSL </models/representation_learning/metric_learning/SSL>`.
