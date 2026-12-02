.. _loss-negative_weight_elbo:

Overview
--------

Applies the training data-plate normalization to a Bayesian weight KL.

.. dropdown:: Named objective settings

   * ``negative_weight_elbo``. Scalar NLL plus training-set-normalized KL. Options are ``dataset_size``, ``input_elements``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.losses.variational import negative_weight_elbo

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = negative_weight_elbo((p - y).pow(2).mean(), p.new_tensor(0.1), 2)
   score.mean().backward()

Notes and limitations
---------------------

The caller computes the mean NLL across data and stochastic passes. The optional input-element divisor scales the entire objective.

References
----------

See `Conference paper <https://proceedings.mlr.press/v37/blundell15.html>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
