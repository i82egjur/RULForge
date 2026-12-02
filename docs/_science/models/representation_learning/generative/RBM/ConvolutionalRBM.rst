Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, filters, T')``. Convolutional hidden map. Contrastive divergence also uses phase statistics. RBM phase sampling is separate from the feature map.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.energy_based.rbm import ConvolutionalRBM

   windows = torch.randn(3, 8, 4)
   encoder = ConvolutionalRBM(
       channels=4,
       filters=5,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
