.. _loss-weibull_nll:

Overview
--------

Scores continuous Weibull density or discrete interval probability for failures, with right censoring.

Mathematical formulation and operands
-------------------------------------

For positive scale :math:`a` and shape :math:`k`, define
:math:`H(t)=(t/a)^k`, :math:`S(t)=e^{-H(t)}` and
:math:`h(t)=k(t/a)^{k-1}/a`. With event indicator :math:`\delta`, the
continuous score is :math:`H(t)-\delta\log h(t)`. For positive ``step``
:math:`d`, the discrete event score is :math:`-\log[S(u-d)-S(u)]`, where
:math:`u=\max(t,d)`. A censored row contributes :math:`H(t)` in both cases.
Supply aligned scale, shape, duration and event tensors of shape ``(B,)``.
Returns one loss term per row.

.. dropdown:: Named objective settings

   * ``weibull_nll``. Per-observation terms or a cohort loss as specified by the objective. Options are ``step``.

Examples
--------

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import WeibullLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   times = np.array([1., 2.])
   event = torch.tensor([1, 0])
   score = WeibullLikelihood.weibull_nll(std + p.exp(), std, p.new_tensor(times), event)
   score.mean().backward()

Notes and limitations
---------------------

The continuous branch requires positive failure durations. The discrete branch stabilizes the difference of survival probabilities and maps recorded zero failures to the first interval.

References
----------

See `Thesis <https://hdl.handle.net/20.500.12380/253611>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
