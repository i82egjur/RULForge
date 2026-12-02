Example
-------

.. code-block:: python

   from rulforge.components.networks import LSTMAutoencoder

   import torch
   signal = torch.zeros(2, 5, 3)
   reconstruction, health = LSTMAutoencoder(3, hidden_dim=4).eval()(signal)
   assert reconstruction.shape == signal.shape and tuple(health.shape) == (2, 5, 1)
