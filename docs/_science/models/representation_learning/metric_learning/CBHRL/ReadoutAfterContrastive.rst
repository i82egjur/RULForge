Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.fine_tuning import ReadoutAfterContrastive

   from torch import nn
   encoder, head = nn.Linear(3, 2), nn.Linear(2, 1)
   strategy = ReadoutAfterContrastive(encoder, head, unfreeze_epoch=1)
   strategy.start_epoch(1)
   assert not encoder.weight.requires_grad
   strategy.start_epoch(2)
   assert encoder.weight.requires_grad
