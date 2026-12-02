Example
-------

.. code-block:: python

   from rulforge.components.generic.inference.mc_dropout import dropout_inference

   import torch
   from torch import nn
   model = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.3)).eval()
   with dropout_inference(model):
       assert model[1].training
       draws = torch.stack([model(torch.ones(2, 3)) for _ in range(4)])
   assert tuple(draws.shape) == (4, 2, 3) and not model[1].training
