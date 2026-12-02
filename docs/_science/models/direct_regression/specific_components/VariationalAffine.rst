Example
-------

.. code-block:: python

   from rulforge.components.direct_regression.variational.variational import VariationalAffine

   import torch
   from torch import nn
   layer = VariationalAffine(nn.Linear(3, 2), method="lrt", initial_scale=0.1)
   features = layer.eval()(torch.zeros(4, 3))
   assert tuple(features.shape) == (4, 2)
