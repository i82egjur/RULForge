Example
-------

.. code-block:: python

   from rulforge.components.generic.projectors import BaseProjector

   import torch

   class FirstStep(BaseProjector):
       input_kind = "sequence"
       output_kind = "vector"

       def forward(self, encoded):
           return encoded[:, 0]

   assert tuple(FirstStep()(torch.zeros(2, 5, 3)).shape) == (2, 3)
