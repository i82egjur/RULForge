.. _loss-bce_logits:

Binary domain targets
---------------------

The ``bce_logits`` setting uses PyTorch's
`BCEWithLogitsLoss <https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html>`__.
It scores binary targets directly from logits and supports mean, sum and
unreduced output. The paired CNN reconstruction recipe in
:doc:`AE </models/representation_learning/reconstruction/AE>` uses it when
domain discrimination is enabled.
