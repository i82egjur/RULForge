Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.metric_learning.koopman.koopman_operator import KoopmanOperator

   import torch
   dynamics = KoopmanOperator(latent_dim=2)
   state = torch.tensor([[2., 3.]])
   assert torch.equal(dynamics(state), state)
