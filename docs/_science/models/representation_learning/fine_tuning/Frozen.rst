Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.fine_tuning import Frozen

   from torch import nn
   encoder, head = nn.Linear(3, 2), nn.Linear(2, 1)
   parameters = Frozen(encoder, head)(nn.Sequential(encoder, head))
   assert len(parameters) == 2
   assert all(not parameter.requires_grad for parameter in encoder.parameters())
