Example
-------

.. code-block:: python

   from rulforge.components.contracts import BaseEncoder

   import torch
   from rulforge.components.encoders import LSTMEncoder

   encoder = LSTMEncoder(3, hidden_dim=4, num_layers=1)
   assert isinstance(encoder, BaseEncoder)
   assert tuple(encoder(torch.zeros(2, 5, 3)).shape) == (2, 4)
