.. _loss-bayesian_gaussian:

Overview
--------

Combines conditional Gaussian scoring with a global weight-posterior KL.

.. dropdown:: Named objective settings

   * ``bayesian_gaussian``. Configured reduction of Gaussian NLL plus weighted KL. Options are ``kl_weight``, ``reduction``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.losses.variational import bayesian_gaussian

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = bayesian_gaussian(p, std, y, p.new_tensor(0.1))
   score.mean().backward()

Notes and limitations
---------------------

With no reduction, the scalar weighted KL broadcasts to each score. The caller supplies the weight KL and its coefficient.

References
----------

See `Conference paper <https://proceedings.mlr.press/v37/blundell15.html>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
