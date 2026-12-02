Example
-------

.. code-block:: python

   from rulforge.components.operators import KoopmanOperator

   import torch
   dynamics = KoopmanOperator(latent_dim=2)
   state = torch.tensor([[2., 3.]])
   assert torch.equal(dynamics(state), state)
