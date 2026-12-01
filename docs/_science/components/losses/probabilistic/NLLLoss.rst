.. _loss-gaussian_nll:

Overview
--------

Scores conditional Gaussian forecasts using positive standard deviations, an optional variance floor and a switch for the Gaussian normalization constant.

Mathematical formulation and operands
-------------------------------------

For location :math:`\mu`, target :math:`y` and effective variance
:math:`v=\max(\sigma^2,\mathrm{min\_scale}^2)`, the Gaussian score is
:math:`\tfrac12[\log v+(y-\mu)^2/v+\log(2\pi)]`. The floor retains the
unclipped variance gradient. ``full=False`` drops the constant. Pointwise
scores support mean, sum or no reduction. For :math:`S` equally weighted
Gaussian components, evaluation scores the marginal log density using
:math:`\log S-\operatorname{logsumexp}_s(\log p_s(y))` per observation.

.. dropdown:: Named objective settings

   * ``gaussian_nll``. Mean, sum or unreduced elementwise scores. Options are ``reduction``, ``min_scale``, ``full``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.nll import NLLLoss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = NLLLoss.gaussian_nll(p, std, y)
   score.mean().backward()

Notes and limitations
---------------------

Evaluation mixture NLL is the negative log of a mean density. Averaging a training NLL over components is a different reduction.

References
----------

See `Journal article <https://doi.org/10.1198/016214506000001437>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
