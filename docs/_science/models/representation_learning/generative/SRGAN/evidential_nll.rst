.. _loss-evidential_nll:

Overview
--------

Scores the Student-t marginal induced by a Normal–Inverse-Gamma head and penalizes unsupported evidence.

.. dropdown:: Named objective settings

   * ``evidential_nll``. Batch mean of NLL and evidence penalty. Options are ``regularization``, ``eps``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.losses.evidential import evidential_nll

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = evidential_nll((p, std, std + 1., std), y)
   score.mean().backward()

Notes and limitations
---------------------

The scale of the marginal Student-t is distinct from predictive standard deviation. The implementation floors positive shape and scale terms before scoring.

References
----------

See `Conference paper <https://proceedings.neurips.cc/paper/2020/hash/aab085461de182608ee9f607f3f7d18f-Abstract.html>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
