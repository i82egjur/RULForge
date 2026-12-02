.. _loss-bce_logits:

Binary domain targets
---------------------

The ``bce_logits`` setting uses PyTorch's
`BCEWithLogitsLoss <https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html>`__.
It scores binary targets directly from logits and supports mean, sum and
unreduced output. The paired CNN reconstruction recipe in
:doc:`AE </models/representation_learning/reconstruction/AE>` uses it when
domain discrimination is enabled.

Example
-------

.. code-block:: python

   from rulforge.components.losses import BCEWithLogitsLoss

   import torch
   logits = torch.tensor([0., 0.])
   targets = torch.tensor([0., 1.])
   loss = BCEWithLogitsLoss()(logits, targets)
   assert torch.allclose(loss, -torch.log(torch.tensor(0.5)))
