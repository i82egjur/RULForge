.. _loss-supcr:

Overview
--------

Learns embedding neighbourhoods based on ordered distances in continuous RUL labels.

.. dropdown:: Named objective settings

   * ``supcr``. Mean contrastive log loss over eligible pairs. Options are ``tau``, ``normalize``, ``squared``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.losses.contrastive import supcr_loss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = supcr_loss(p[:, None], (p + 0.2)[:, None], y)
   score.mean().backward()

Notes and limitations
---------------------

Concatenate both views, duplicate their targets, exclude self-pairs and include tied target distances in the denominator. The loop constructs a quadratic comparison mask per anchor.

References
----------

See `Conference paper <https://arxiv.org/abs/2210.01189>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
