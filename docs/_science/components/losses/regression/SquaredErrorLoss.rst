.. _loss-mse:

.. _loss-norm_rmse:

.. _loss-rmse:

.. _loss-sampled_rmse:

Overview
--------

Squared residual objectives for reconstruction, scalar regression and draw-wise validation.

Mathematical formulation and operands
-------------------------------------

Write :math:`e_i=p_i-y_i` for aligned tensor elements and
:math:`n` for their count. The default is :math:`\sum_i e_i^2/n`, with
``sum`` and ``none`` also accepted. Set one of ``root``, ``norm`` or ``sampled``
with mean reduction. The first computes :math:`\sqrt{\operatorname{mean}(e^2)+\epsilon}`.
The second computes :math:`\lVert e\rVert_2/\sqrt n`. For :math:`S` draws over
:math:`B` targets, the third computes :math:`S^{-1}\sum_s\sqrt{B^{-1}\sum_i e_{si}^2+\epsilon}`
from ``(S,B)`` predictions. The sampled registry setting supplies ``epsilon=1e-8``.

.. dropdown:: Named objective settings

   * ``mse``. Squared error with mean, sum or no reduction. Options are ``reduction``.
   * ``norm_rmse``. L2 norm divided by the square root of the number of elements. The named configuration sets ``norm=True``.
   * ``rmse``. Square root of mean squared error plus epsilon inside the root. Options are ``epsilon``. The named configuration sets ``root=True``.
   * ``sampled_rmse``. Mean of per-draw RMSE values. Options are ``epsilon``. The named configuration sets ``sampled=True``, ``epsilon=1e-08``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.squared_error import SquaredErrorLoss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = SquaredErrorLoss(root=True)(p, y)
   score.mean().backward()

Notes and limitations
---------------------

The norm option divides by the square root of the element count, with no RUL-range normalization. The sampled option averages one RMSE per draw. Evaluation RMSE roots the global mean of squared residuals.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
