.. _loss-sequential_elbo:

Overview
--------

Scores Gaussian observations and posterior divergence from a learned sequential prior.

.. dropdown:: Named objective settings

   * ``sequential_elbo``. Sum over feature axes, then mean over batch and time for NLL and KL. Options are ``kl_weight``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.losses.sequential import sequential_elbo

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   h = p.reshape(2, 1, 1)
   score = sequential_elbo(dict(mu=h, std=h.abs()+1, mu_q=h, std_q=h.abs()+1, mu_p=h*0, std_p=h*0+1), h.detach())
   score.mean().backward()

Notes and limitations
---------------------

Sum the two terms over their own last axes before averaging batch and time. The caller is responsible for preparing the sequence and any needed masking.

References
----------

See `Conference paper <https://arxiv.org/abs/1312.6114>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
