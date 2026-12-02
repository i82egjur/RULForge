Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.fine_tuning import Progressive

   from torch import nn
   block = nn.Linear(3, 2)
   strategy = Progressive(block, [(block, 2)])
   strategy.start_epoch(1)
   assert not block.weight.requires_grad
   strategy.start_epoch(2)
   assert block.weight.requires_grad
