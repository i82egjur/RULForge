.. _loss-siamese_mae:

Overview
--------

Couples supervised endpoint predictions to an auxiliary signed gap prediction.

.. dropdown:: Named objective settings

   * ``siamese_mae``. Mean point MAE terms with weighted gap MAE. Options are ``weight``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.losses.paired import siamese_mae

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = siamese_mae(p, y, p - y, y, p.detach())
   score.mean().backward()

Notes and limitations
---------------------

The three means are computed separately on aligned tensors. Swapping endpoints changes the sign of the supervised gap.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
