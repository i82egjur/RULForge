.. _loss-variational_mse:

Overview
--------

Fits a squared prediction or reconstruction term with a Gaussian latent prior penalty.

.. dropdown:: Named objective settings

   * ``variational_mse``. Mean squared error plus weighted Gaussian KL. Options are ``kl_weight``, ``kl_dim``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.variational import variational_mse

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = variational_mse(p, y, p[:, None], std[:, None].log())
   score.mean().backward()

Notes and limitations
---------------------

The prior is standard normal. The choice of KL sum axis differs between a vector latent and a per-time-step latent.

References
----------

See `Conference paper <https://arxiv.org/abs/1312.6114>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
