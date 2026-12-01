Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, output_size)``. Global average pooling collapses the convolution time axis.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.convolutional.pooled_conv import PooledConv

   windows = torch.randn(3, 8, 4)
   encoder = PooledConv(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Siamese </models/representation_learning/metric_learning/Siamese>`.
