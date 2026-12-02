Example
-------

.. code-block:: python

   from rulforge.components.training import Joint

   from torch import nn
   network = nn.Linear(3, 1)
   network.bias.requires_grad_(False)
   assert [id(p) for p in Joint()(network)] == [id(network.weight)]
