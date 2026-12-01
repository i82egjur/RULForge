.. _loss-ewc:

Overview
--------

Constrains drift from reference parameters using a diagonal Fisher weight.

.. dropdown:: Named objective settings

   * ``ewc``. Half the weighted sum of Fisher-scaled squared deviations.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.representation_learning.metric_learning.losses.regularization import ewc_penalty

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = ewc_penalty([("w", p)], {"w": std}, {"w": y}, 0.1)
   score.mean().backward()

Notes and limitations
---------------------

Only trainable parameters represented in the Fisher mapping contribute. The penalty sums over coordinates and does not divide by the number of parameters.

References
----------

See `Journal article <https://doi.org/10.1073/pnas.1611835114>`__.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
