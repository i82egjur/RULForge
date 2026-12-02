Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.generative.adversarial.alternating import Alternating

   import torch
   from torch import nn, optim
   discriminator, generator = nn.Linear(2, 1), nn.Linear(3, 2)
   policy = Alternating(lambda params: optim.SGD(params, lr=0.1), discriminator, generator,
                        scheduler=None, clip=None)
   (disc_optimizer, _), _ = policy.configure(discriminator.parameters())

   def objective():
       return discriminator(torch.ones(3, 2)).pow(2).mean()

   policy.update_component(disc_optimizer, objective, discriminator)
