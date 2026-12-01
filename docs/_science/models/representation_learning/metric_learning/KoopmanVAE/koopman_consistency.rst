.. _loss-koopman_consistency:

Overview
--------

Scores prediction error in latent observables for temporal dynamics.

.. dropdown:: Named objective settings

   * ``koopman_consistency``. Mean squared Euclidean error.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.losses.dynamics import koopman_consistency

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = koopman_consistency(y[:, None], p[:, None])
   score.mean().backward()

Notes and limitations
---------------------

Latent coordinates are summed before the mean over leading dimensions. The score therefore scales with observable width at fixed per-coordinate error.

References
----------

See `Journal article <https://doi.org/10.1016/j.ress.2024.110351>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
