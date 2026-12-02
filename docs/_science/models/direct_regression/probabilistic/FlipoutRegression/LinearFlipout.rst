Example
-------

.. code-block:: python

   from rulforge.components.direct_regression.variational.linear_flipout import LinearFlipout

   import torch
   layer = LinearFlipout(3, 1)
   conditional = layer(torch.zeros(2, 3), sample=False)
   assert tuple(conditional.shape) == (2, 1)
   assert layer.kl_loss().dim() == 0
