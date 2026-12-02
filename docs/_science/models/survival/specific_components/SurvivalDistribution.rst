Example
-------

.. code-block:: python

   from rulforge.components.survival.distributions.residual import SurvivalDistribution

   import torch
   fitted = dict(kind="weibull", scale=10., horizon=50., landmark=None,
                 censoring=None, edges=None, baseline=None)
   distribution = SurvivalDistribution(torch.zeros(2, 2), fitted)
   curve = distribution.survival([0., 5., 10.])
   assert curve.shape == (2, 3)
   assert (curve[:, 1:] <= curve[:, :-1]).all()
