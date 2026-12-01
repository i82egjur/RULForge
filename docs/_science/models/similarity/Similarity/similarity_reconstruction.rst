.. _loss-similarity_reconstruction:

Overview
--------

Fits sensor reconstruction and health targets with separate weights.

.. dropdown:: Named objective settings

   * ``similarity_reconstruction``. Weighted combination of two masked mean squared errors. Options are ``reconstruction_weight``, ``supervision_weight``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.similarity.losses.reconstruction import similarity_reconstruction

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   h = p.reshape(2, 1, 1)
   score = similarity_reconstruction(h, h.detach(), h, h.detach().squeeze(-1), None)
   score.mean().backward()

Notes and limitations
---------------------

A supplied mask selects time positions in both terms; means are then taken over retained elements. Include valid positions in each scored batch.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
