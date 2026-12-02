Example
-------

.. code-block:: python

   from rulforge.components.generic.encoders import BaseEncoder

   import torch
   from rulforge.components import LSTMEncoder

   encoder = LSTMEncoder(3, hidden_dim=4, num_layers=1)
   assert isinstance(encoder, BaseEncoder)
   assert tuple(encoder(torch.zeros(2, 5, 3)).shape) == (2, 4)
