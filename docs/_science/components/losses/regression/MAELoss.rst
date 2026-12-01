.. _loss-mae:

Overview
--------

Absolute residual loss for point regression or reconstruction.

.. dropdown:: Named objective settings

   * ``mae``. Absolute error with mean, sum or no reduction. Options are ``reduction``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.mae import MAELoss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = MAELoss()(p, y)
   score.mean().backward()

Notes and limitations
---------------------

The loss has a subgradient at exact agreement. Point MAE in the evaluator is computed across the complete evaluation split.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
