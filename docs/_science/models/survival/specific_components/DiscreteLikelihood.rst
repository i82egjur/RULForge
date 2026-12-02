.. _loss-binary_survival_nll:

.. _loss-deephit_ranking:

.. _loss-discrete_nll:

.. _loss-piecewise_nll:

binary_survival_nll
-------------------

Overview
~~~~~~~~

Scores known per-bin survival status from a monotone conditional hazard model.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For logits :math:`u_{ij}` of shape ``(B,J)``,
let :math:`S_{ij}=\prod_{k\le j}\operatorname{sigmoid}(-u_{ik})`.
The row loss is :math:`J^{-1}(\sum_{j\in A_i}-\log S_{ij}+
\sum_{j\in D_i}-\log(1-S_{ij}))`. Here :math:`A_i` contains bins before
the failure bin or completed censor bins. :math:`D_i` contains bins at
and after a recorded failure. Pass aligned bin indices and event tensors
of shape ``(B,)``. The result is a vector of that shape.

.. dropdown:: Named objective settings

   * ``binary_survival_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import torch
   from rulforge.components.losses import DiscreteLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   bins = torch.zeros(2, dtype=torch.long)
   event = torch.tensor([1, 0])
   score = DiscreteLikelihood.binary_survival_nll(p[:, None], bins, bins + 1, event)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Unknown post-censor status adds zero. The per-row mean divides by the full bin count, including masked positions.

References
~~~~~~~~~~

See `Journal article <https://doi.org/10.1007/s10985-021-09532-6>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


deephit_ranking
---------------

Overview
~~~~~~~~

Encourages the earlier failure to have higher cumulative incidence at its failure edge.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`F_i(b)` be cumulative event mass for asset
:math:`i` through bin :math:`b`. For failure :math:`i` in bin :math:`b_i`, the
penalty for comparator :math:`j` is :math:`\exp[(F_j(b_i)-F_i(b_i))/\sigma]`.
The scalar score is the mean across eligible pairs. Supply log masses
of shape ``(B,J+1)`` and aligned NumPy bin, time and event vectors.
Use positive ``sigma`` and ``block``.

.. dropdown:: Named objective settings

   * ``deephit_ranking``. Per-observation terms or a cohort loss as specified by the objective. Options are ``sigma``, ``block``.

Examples
~~~~~~~~

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import DiscreteLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   bins = np.array([0, 0])
   times = np.array([1., 2.])
   observed = np.array([1, 0])
   log_mass = torch.stack((p, p * 0), 1).log_softmax(1)
   score = DiscreteLikelihood.deephit_ranking(log_mass, bins, bins + 1, times, observed, 0.1)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Pairs must be strictly ordered in observed duration and the comparator must have a later event bin or enough completed censor bins. An empty eligible set produces differentiable zero, and pair blocks preserve first-order gradients.

References
~~~~~~~~~~

See `Conference paper <https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


discrete_nll
------------

Overview
~~~~~~~~

Scores an exact event bin or survival past the completed bins.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For event mass :math:`p_{ij}`, observed event bin :math:`b_i`,
completed bin count :math:`c_i` and event indicator :math:`\delta_i`, return

.. math::

   -\delta_i\log p_{i b_i}-(1-\delta_i)\log\!\sum_{j\ge c_i}p_{ij}.

Supply ``log_mass`` of shape ``(B,J+1)``, ending with log tail mass,
and length-``B`` bin-index arrays and event indicators. The result has
one row per observation. The tail sum operates in log space.

.. dropdown:: Named objective settings

   * ``discrete_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import torch
   from rulforge.components.losses import DiscreteLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   bins = torch.zeros(2, dtype=torch.long)
   event = torch.tensor([1, 0])
   log_mass = torch.stack((p, p * 0), 1).log_softmax(1)
   score = DiscreteLikelihood.discrete_nll(log_mass, bins, bins + 1, event)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Returns one term per observation. Tail probability is separately represented, and censoring with zero completed bins contributes zero.

References
~~~~~~~~~~

See `Journal article <https://doi.org/10.1007/s10985-021-09532-6>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


piecewise_nll
-------------

Overview
~~~~~~~~

Scores event density or survival under piecewise-constant hazard rates.

Mathematical formulation and operands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For logits :math:`u_{ij}` of shape ``(B,J)``, set
:math:`h_{ij}=\operatorname{softplus}(u_{ij})+10^{-8}`.
With bin edges :math:`a_j`, duration :math:`t_i`, event indicator
:math:`\delta_i` and its interval index :math:`k(i)`, the row loss is

.. math::

   \sum_j h_{ij}\min(\max(t_i-a_j,0),a_{j+1}-a_j)-\delta_i\log h_{i,k(i)}.

Supply ``edges`` of shape ``(J+1,)`` and duration and event tensors of shape
``(B,)``. Times must lie inside the grid. The trainer handles conversion
of the density score back to original units.

.. dropdown:: Named objective settings

   * ``piecewise_nll``. Per-observation terms or a cohort loss as specified by the objective.

Examples
~~~~~~~~

.. code-block:: python

   import numpy as np
   import torch
   from rulforge.components.losses import DiscreteLikelihood

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   times = np.array([1., 2.])
   event = torch.tensor([1, 0])
   score = DiscreteLikelihood.piecewise_nll(p[:, None], p.new_tensor([0., 3.]), p.new_tensor(times), event)
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Rates are softplus-transformed with a positive floor. An event exactly at a positive cut uses the preceding bin.

References
~~~~~~~~~~

See `Journal article <https://doi.org/10.1007/s10985-021-09532-6>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
