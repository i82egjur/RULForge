.. _loss-smooth_l1:

Overview
--------

Quadratic error near agreement and linear tails for robust point or pair refinement.

.. dropdown:: Named objective settings

   * ``smooth_l1``. Piecewise quadratic/linear error with mean, sum or no reduction. Options are ``beta``, ``reduction``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.smooth_l1 import SmoothL1Loss

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = SmoothL1Loss()(p, y)
   score.mean().backward()

Notes and limitations
---------------------

The transition width sets the relative curvature. A zero transition uses absolute error. Do not average arbitrary batch means to score unequal sized batches.

References
----------

See `Journal article <https://doi.org/10.1214/aoms/1177703732>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
