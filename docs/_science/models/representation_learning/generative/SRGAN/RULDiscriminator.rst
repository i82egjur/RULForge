Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.generative.adversarial.discriminator import RULDiscriminator

   import torch
   discriminator = RULDiscriminator(3, channels_first=False).eval()
   rul = discriminator(torch.zeros(2, 8, 3))
   assert tuple(rul.shape) == (2, 1)
