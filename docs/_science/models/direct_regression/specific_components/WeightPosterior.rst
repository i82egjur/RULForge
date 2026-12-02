Example
-------

.. code-block:: python

   from rulforge.components.direct_regression.variational.weight_posterior import WeightPosterior

   import torch
   posterior = WeightPosterior(torch.zeros(2, 3), initial_scale=0.1)
   draws = posterior.rsample(samples=4)
   assert tuple(draws.shape) == (4, 2, 3)
