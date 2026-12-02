.. _loss-gan_censored:

Overview
--------

Constrains the failure times implied by censored RUL forecasts and can match feature summaries.

.. dropdown:: Named objective settings

   * ``gan_censored``. Weighted sum of independently reduced observed, censored and matching terms. Options are ``failure_weight``, ``censor_weight``, ``matching_weight``, ``generated_weight``, ``epsilon``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.losses.censored_adversarial import gan_censored

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = gan_censored(p, y, y.max(), 1., p[:, None], y[:, None], std[:, None])
   score.mean().backward()

Notes and limitations
---------------------

The consistency terms operate in normalized target units. The neighbour and generator terms compare sample-axis means, and log stabilization adds epsilon.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
