Example
-------

.. code-block:: python

   from rulforge.components.operators import ConditionedOperator

   import torch
   controls = torch.zeros(3, 2)
   matrices = ConditionedOperator(input_dim=2, hidden_dim=4)(controls).reshape(3, 2, 2)
   assert tuple(matrices.shape) == (3, 2, 2)
