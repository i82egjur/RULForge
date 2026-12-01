.. _loss-graph_smoothness:

Overview
--------

Promotes closeness of connected node features and penalizes the magnitude of adjacency weights.

.. dropdown:: Named objective settings

   * ``graph_smoothness``. Mean adjacency-weighted squared distance plus adjacency norm penalty. Options are ``gamma``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.losses.graph import graph_smoothness

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = graph_smoothness(p.reshape(1, 2, 1), torch.ones(1, 2, 2), 1.)
   score.mean().backward()

Notes and limitations
---------------------

The feature-distance term uses the mean over all ordered node pairs and batches. The adjacency penalty is its RMS, without graph-degree normalization.

References
----------

This page describes the implementation in RULForge. A distinct publication for this callable has not been established.

See also
--------

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
