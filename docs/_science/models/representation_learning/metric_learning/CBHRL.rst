Overview
--------

Learns an embedding whose neighbourhood ordering reflects differences in observed RUL. This is supervised representation learning because the contrastive ordering depends on target labels.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/contrastive_loss.svg
   :alt: Sensor window. Paired labelled views → Shared bidirectional LSTM → Contrastive projection (fit);Scalar RUL head
   :class: model-architecture

The original normalized BiLSTM has one layer of width 64 per direction and dropout 0.2269. Its vectors feed a 128 → 32 → 64 ReLU projection during SupCR pretraining and a separate 32 → 16 ReLU point head with dropout 0.1075 during regression. ``projector`` controls the SupCR branch and ``None`` uses the embedding directly. Regression and inference consume the unprojected embedding. The original head is reset after pretraining and the default optimizer updates the head according to the existing readout schedule. A supplied head retains its initial parameters when the regression stage begins.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The pretraining stage fits :ref:`loss-supcr` to paired views and target differences. The regression stage rebuilds the readout, initially restricts encoder updates and can unfreeze it later. Paper-protocol parity is unresolved.

Let :math:`d_{ij}=|y_i-y_j|` measure target separation and let :math:`s_{ij}=-\|z_i-z_j\|_2^2` be the default embedding similarity for distinct examples in the concatenated views.

.. math::

   L=-E_{i\ne j}\log\frac{\exp(s_{ij}/\tau)}{\sum_{k\ne i:d_{ik}\ge d_{ij}}\exp(s_{ik}/\tau)}.

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`, :ref:`loss-supcr`.

Training strategy
-----------------

Recurrent encoder, projection, point head. SupCR, then point loss. Encoder and projection, then staged readout. Reinitializes the readout. The optimizer remains head-only when encoder gradients are later enabled.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import CBHRL

   model = CBHRL()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import CBHRL

   model = CBHRL(projector="dense")

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import CBHRL

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = CBHRL(batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`LSTMEncoder <api-LSTMEncoder>` (``bidirectional_lstm``), a
  :ref:`ProjectionHead <api-ProjectionHead>` (``contrastive_projection``) for pretraining and
  :ref:`MLPHead <api-MLPHead>` (``contrastive_mlp``) for point RUL.
- **Registered alternatives and custom components.** :ref:`LSTMEncoder <api-LSTMEncoder>`
  (``lstm``) is an alternative vector encoder. The encoder must return a
  vector before the pretraining projector. An overridden projector must
  also produce a vector and a downstream head must predict one point per
  window. See :ref:`ProjectorPipeline <api-ProjectorPipeline>`.
- **Mandatory objective and fine-tuning.** :ref:`supcr_loss <api-supcr_loss>` fits the contrastive
  views. :ref:`ReadoutAfterContrastive <api-ReadoutAfterContrastive>` controls the default transition to encoder
  updates. Supply a callable such as :ref:`Frozen <api-Frozen>`, :ref:`Joint <api-Joint>` or a configured
  :ref:`ScheduledReadout <api-ScheduledReadout>` through ``fine_tuning``.

References
----------

Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful Life Prediction. `Catalogue source <https://www.sciencedirect.com/science/article/pii/S0951832024002837>`_.
