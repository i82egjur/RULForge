Overview
--------

Fits a teacher on observed labels, then fits a separately initialized student using both observed targets and teacher outputs. It is supervised distillation in the public interface.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/statistical-pseudo-labels.svg
   :alt: Sensor window. Fit LSTM teacher → Teacher soft labels;Observed labels → Fit separate student → Student scalar RUL
   :class: model-architecture

The original teacher is a four-layer LSTM of width 64 with a 32-wide dense point head. The original student is a two-layer LSTM of width 32 with a linear scalar readout. Student ``encoder``, ``projector`` and ``regressor`` configure the predictor. ``teacher_encoder`` and ``teacher_regressor`` configure the independent training-only teacher. Both use window vectors and point columns for the MSE objectives. Inference uses the student only.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The student objective is a weighted combination of hard-target and teacher-target squared errors controlled by ``alpha``. Inference uses the student; the teacher is retained for training targets.

If the teacher output is :math:`q` and the student output is :math:`p`, fit the student with.

.. math::

   L=\alpha\operatorname{MSE}(p,q)+(1-\alpha)\operatorname{MSE}(p,y).

Objective definitions and reduction conventions are given in :ref:`loss-mse`.

Training strategy
-----------------

Teacher and separate student. Teacher RUL error, then weighted hard and soft errors. Teacher, then newly initialized student. Teacher supplies predictions, with independent student weights.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import StatisticalPseudoLabels

   model = StatisticalPseudoLabels()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import StatisticalPseudoLabels
   from torch import nn

   model = StatisticalPseudoLabels(regressor=nn.Linear(32, 1))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import StatisticalPseudoLabels

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = StatisticalPseudoLabels(batch_size=4, device="cpu", teacher_epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default teacher and student.** Two independently parameterized
  :ref:`DistillationRegressor <api-DistillationRegressor>` networks use :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) with their
  original projectors. The teacher uses a :ref:`MLPHead <api-MLPHead>` (``dense_column``), and
  the student uses :ref:`linear <api-linear>` (``linear``).
- **Registered alternatives and custom components.** Configure
  ``teacher_encoder``, ``teacher_projector`` and ``teacher_regressor``
  separately from ``encoder``, ``projector`` and ``regressor``.
  An alternative encoder is :ref:`StackedLSTM <api-StackedLSTM>` (``stacked_lstm``). Use the
  :ref:`projector pipeline <api-ProjectorPipeline>` to produce a vector of known
  width. Each head must return a scalar column. The teacher and student
  must have independent weights.
- **Mandatory training and inference.** The teacher learns from observed RUL.
  The student combines observed labels with teacher outputs using squared
  error. Prediction uses the student.

References
----------

A model-specific publication has not been established.
