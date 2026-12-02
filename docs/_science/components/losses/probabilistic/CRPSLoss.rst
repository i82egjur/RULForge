.. _loss-empirical_crps:

.. _loss-gaussian_crps:

Overview
--------

Measures distributional error in target units, with analytical Gaussian and empirical estimators.

Mathematical formulation and operands
-------------------------------------

The Gaussian and empirical expressions are given with their respective score methods above.

.. dropdown:: Named objective settings

   * ``empirical_crps``. Empirical CRPS per observation with mean, sum or no reduction. Options are ``fair``, ``reduction``.
   * ``gaussian_crps``. Mean, sum or unreduced elementwise scores. Options are ``reduction``, ``min_scale``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.crps import CRPSLoss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = CRPSLoss.gaussian_crps(p, std, y)
   ensemble_score = CRPSLoss.empirical_crps(torch.stack((p, p + std)), y)
   score.mean().backward()

Notes and limitations
---------------------

Empirical scoring sorts each observation's draws rather than forming the full pair matrix. Fair scoring uses a different denominator and requires at least two draws. Evaluation can also score Gaussian mixtures and quantile grids.

References
----------

See `Journal article <https://doi.org/10.1198/016214506000001437>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
