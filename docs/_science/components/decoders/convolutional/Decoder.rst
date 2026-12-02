Computation and interfaces
--------------------------

Input representation is ``vector``. Channels-first sensor sequence (B, in_channels, reconstructed time). Convolution geometry; paired plan aligns input and reconstruction lengths.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.decoders.convolutional.cnn import TemporalConvDecoder

   component = TemporalConvDecoder(4, 4, 3, 2, 3, 12, 0.0).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 3))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Paired CNN reconstruction </models/representation_learning/reconstruction/AE>`.
