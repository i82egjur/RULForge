Overview
--------

Starts by fitting a point predictor on labelled anchors. A second stage uses relative temporal information from pairs and a Fisher penalty to preserve the supervised solution.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/contrastive_enhanced.svg
   :alt: Sensor window. Labelled anchor predictor → Temporal pair changes;Fisher and anchor losses (fit) → Refined point predictor
   :class: model-architecture

The original stacked LSTM uses widths 48 and 64 and dropout 0.1592. The final-step vector feeds a point MLP with widths 48 and 32 and sigmoid output. An explicit projector runs before the shared RUL head in both the anchor and temporal-pair stages. Temporal pairing, weighted regression and Fisher-based EWC apply to the configured point predictor. There is no sensor decoder.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Pair refinement sums a Smooth-L1 temporal-change loss, an ``alpha_A`` weighted supervised anchor term, and :ref:`loss-ewc`. The Fisher coefficient is calibrated on the first refinement update and clipped to ``ewc_clip``.

For the current paired score gap :math:`\Delta p`, signed target gap :math:`\Delta t`, labelled anchor loss :math:`L_A` and Fisher penalty :math:`L_E`.

.. math::

   L=\operatorname{SmoothL1}(\Delta p,\Delta t)+\alpha_A L_A+L_E.

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`, :ref:`loss-smooth_l1`, :ref:`loss-ewc`.

Training strategy
-----------------

Encoder and point head. Point loss, then pair loss with EWC and regression. Predictor in both stages. Retains weights and estimates Fisher/reference parameters.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import USL

   model = USL()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import USL
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead

   model = USL(regressor=MLPHead(64, (24,), squeeze=True))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import USL

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = USL(batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`StackedLSTM <api-StackedLSTM>` (``stacked_lstm``) and a sigmoid-configured
  :ref:`MLPHead <api-MLPHead>` (``recurrent_mlp``). An alternative is the registered ``lstm``
  :ref:`LSTMEncoder <api-LSTMEncoder>`. An explicit :ref:`projector pipeline <api-ProjectorPipeline>` or
  custom encoder must yield a known-width vector and the regressor must
  score each window with one point.
- **Mandatory objectives.** Anchor training and Fisher estimation use squared
  error. Refinement combines :ref:`SmoothL1Loss <api-SmoothL1Loss>` on temporal pairs and
  :ref:`ewc_penalty <api-ewc_penalty>`. Inference uses the refined point predictor.

References
----------

A contrastive learning framework enhanced by unlabeled samples for remaining useful life prediction. `Catalogue source <https://www.sciencedirect.com/science/article/pii/S0951832023000789>`_.
