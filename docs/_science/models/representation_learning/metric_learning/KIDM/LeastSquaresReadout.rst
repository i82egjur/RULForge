Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.metric_learning.least_squares import LeastSquaresReadout

   import torch
   design = torch.tensor([[0.], [1.], [2.]])
   targets = torch.tensor([2., 4., 6.])
   weights, intercept = LeastSquaresReadout.fit_latent_readout(design, targets)
   scaled_rul = design.mv(weights) + intercept
   assert torch.allclose(scaled_rul, torch.tensor([0., 0.5, 1.]), atol=1e-6)
