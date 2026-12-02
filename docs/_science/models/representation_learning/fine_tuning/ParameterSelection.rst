Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.fine_tuning import ParameterSelection

   from torch import nn
   encoder, head = nn.Linear(3, 2), nn.Linear(2, 1)
   strategy = ParameterSelection((head,), (encoder,))
   assert [id(p) for p in strategy(nn.Sequential(encoder, head))] == [id(p) for p in head.parameters()]
