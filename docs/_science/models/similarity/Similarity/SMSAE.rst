Example
-------

.. code-block:: python

   from rulforge.components.networks import SMSAE

   import torch
   model = SMSAE(3, hidden_dims=(4,), num_heads=2).eval()
   signal = torch.zeros(2, 5, 3)
   reconstruction, health = model(signal)
   assert reconstruction.shape == signal.shape and tuple(health.shape) == (2, 5, 1)
