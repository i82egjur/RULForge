Example
-------

.. code-block:: python

   from rulforge.components.generic.losses.base import BaseLoss

   import torch

   class AbsoluteError(BaseLoss):
       def forward(self, prediction, target):
           self.matching(prediction, target)
           return self.reduce((prediction - target).abs(), "mean")

   assert AbsoluteError()(torch.tensor([1., 3.]), torch.tensor([0., 3.])).item() == 0.5
