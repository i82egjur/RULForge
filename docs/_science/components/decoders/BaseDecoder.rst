Example
-------

.. code-block:: python

   from rulforge.components.generic.decoders import BaseDecoder

   import torch
   from rulforge.components.generic.decoders.dense.sequence_mlp import MLPDecoder

   decoder = MLPDecoder(2, 3, hidden_dims=(4,), dropout=0.)
   assert isinstance(decoder, BaseDecoder)
   assert tuple(decoder(torch.zeros(2, 5, 2)).shape) == (2, 5, 3)
