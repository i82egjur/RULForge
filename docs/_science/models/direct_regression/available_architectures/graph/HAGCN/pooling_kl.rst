.. _loss-kl_div:

Overview
--------

Regularizes a learned graph pooling distribution relative to a log-space prior.

.. dropdown:: Named objective settings

   * ``kl_div``. KL with configurable reduction and a batchmean default. Options are ``reduction``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.losses.graph import pooling_kl

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = pooling_kl(p.log_softmax(0)[None], y.softmax(0)[None])
   score.mean().backward()

Notes and limitations
---------------------

The orientation is KL from the score distribution to the prior. Follow the requested PyTorch reduction, with batchmean dividing by batch size.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
