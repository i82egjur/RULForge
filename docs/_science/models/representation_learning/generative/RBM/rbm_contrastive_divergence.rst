.. _loss-rbm_contrastive_divergence:

Overview
--------

Uses the difference of two phase statistics to optimize a convolutional RBM.

.. dropdown:: Named objective settings

   * ``rbm_contrastive_divergence``. Negative phase statistic minus positive phase statistic.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.generative.losses.energy import rbm_contrastive_divergence

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = rbm_contrastive_divergence(p.sum(), p.pow(2).sum())
   score.mean().backward()

Notes and limitations
---------------------

Sampling and detachment are handled by the RBM. The callable subtracts scalar statistics and applies no additional batch normalization.

References
----------

See `Journal article <https://doi.org/10.1162/089976602760128018>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
