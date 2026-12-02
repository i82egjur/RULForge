Example
-------

.. code-block:: python

   from rulforge.components.direct_regression.ensemble.ensemble import DeepEnsemble

   import torch
   from rulforge.components.direct_regression import GaussianRUL

   members = [GaussianRUL((9, 3), encoder="devol_inception") for _ in range(2)]
   model = DeepEnsemble(members, seeds=(17, 23)).eval()
   loc, scale = model(torch.zeros(3, 9, 3))
   assert tuple(loc.shape) == tuple(scale.shape) == (2, 3, 1)
