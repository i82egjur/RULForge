Example
-------

.. code-block:: python

   from rulforge.components.projectors import Linear

   import torch
   projector = Linear(3, 2, bias=False)
   assert tuple(projector(torch.zeros(4, 3)).shape) == (4, 2)
