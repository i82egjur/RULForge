.. _loss-cox_cc_nll:

.. _loss-cox_ph_nll:

.. _loss-cox_time_nll:

cox_cc_nll
----------

Overview
~~~~~~~~

Approximates the Cox denominator with sampled controls.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the :ref:`Cox risk-set expression <loss-cox_ph_nll>` with
denominator set :math:`\{i\}\cup C_i`, where the NumPy generator ``rng``
samples up to ``controls`` eligible subjects. Scores, times and events are
aligned vectors. No failures yields differentiable zero.

.. dropdown:: Named objective settings

   * ``cox_cc_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import CoxLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   times = np.array([1., 2.])
   observed = np.array([1, 0])
   score = CoxLikelihood.cox_cc_nll(p, times, observed, np.random.RandomState(0), 1)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Draw controls uniformly without replacement per failure, excluding the case. This is a sampled partial likelihood.

References
~~~~~~~~~~

See `Journal article <https://jmlr.org/papers/v20/18-424.html>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


cox_ph_nll
----------

Overview
~~~~~~~~

Fits proportional log risk from complete Cox risk sets with Breslow ties.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For score :math:`r_i`, observed time :math:`t_i` and event indicator
:math:`\delta_i`, the scalar objective is

.. math::

   \frac{1}{\sum_i \delta_i}\sum_{i:\delta_i=1}
   \left[\log\sum_{j:t_j\geq t_i} e^{r_j}-r_i\right].

Scores are flattened to one entry per asset. Supply aligned NumPy vectors
for times and events. No failures yields differentiable zero.

.. dropdown:: Named objective settings

   * ``cox_ph_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import CoxLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   times = np.array([1., 2.])
   observed = np.array([1, 0])
   score = CoxLikelihood.cox_ph_nll(p, times, observed)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

The negative log partial likelihood averages over observed failures. Censored rows enter the risk set through their observed duration.

References
~~~~~~~~~~

See `Journal article <https://doi.org/10.1111/j.2517-6161.1972.tb00899.x>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


cox_time_nll
------------

Overview
~~~~~~~~

Fits observation-specific intercepts and slopes using exact time-varying risk sets.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the :ref:`Cox risk-set expression <loss-cox_ph_nll>`
with :math:`r_j(t_i)=a_j+b_j t_i/s`, including the event's own score.
Pass ``coefficients`` shaped ``(B,2)`` for :math:`(a,b)`, NumPy time and event
vectors of length :math:`B`, and the positive scale :math:`s`. Returns a scalar.

.. dropdown:: Named objective settings

   * ``cox_time_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import CoxLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   times = np.array([1., 2.])
   observed = np.array([1, 0])
   score = CoxLikelihood.cox_time_nll(torch.stack((p, p), 1), times, observed, 2.)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Averages over failures and uses detached accumulation of the exact first derivative. Higher-order derivatives of the likelihood are unavailable through this implementation.

References
~~~~~~~~~~

See `Journal article <https://jmlr.org/papers/v20/18-424.html>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
