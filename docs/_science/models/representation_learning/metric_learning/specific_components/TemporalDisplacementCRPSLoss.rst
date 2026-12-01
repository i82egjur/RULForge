.. _loss-temporal_displacement_crps:

Overview
--------

Learns a one-dimensional projection whose stochastic displacement forecasts elapsed time.

.. dropdown:: Named objective settings

   * ``temporal_displacement_crps``. Mean analytical CRPS with projected displacement variance penalty. Options are ``latent_dim``, ``eps``, ``lambda_reg``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.losses.temporal import TemporalDisplacementCRPSLoss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = TemporalDisplacementCRPSLoss(1)(p[:, None], std[:, None], torch.LongTensor([0]), torch.LongTensor([1]), y[1:])
   score.mean().backward()

Notes and limitations
---------------------

Time gaps are detached and clamped nonnegative. The projected variance is floored before taking the standard deviation, and the variance penalty uses the resulting floored value.

References
----------

See `Journal article <https://doi.org/10.1198/016214506000001437>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
