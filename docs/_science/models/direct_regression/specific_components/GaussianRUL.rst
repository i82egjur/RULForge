Example
-------

.. code-block:: python

   from rulforge.components.direct_regression import GaussianRUL

   import torch
   network = GaussianRUL((9, 3), encoder="devol_inception").eval()
   mean, scale = network(torch.zeros(2, 9, 3))
   assert tuple(mean.shape) == tuple(scale.shape) == (2, 1)
   assert (scale > 0).all().item()
