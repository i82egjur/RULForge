Overview
--------

Uses weight sharing for pairs of sensor windows. The gap error couples the endpoint predictions through their signed RUL difference while retaining ordinary regression supervision.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/siamese.svg
   :alt: Sensor window. Shared CNN for each window → Two endpoint predictions;Paired gap output (fit) → Single point path at inference
   :class: model-architecture

The original shared pooled CNN uses width 128, kernel 5 and global temporal averaging. The point head has a 128-wide Tanh hidden layer, dropout 0.2 and a ReLU before the output. The projected vector must support subtraction for the signed pair difference. The shared point head scores each endpoint and the difference. Inference scores a single endpoint.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The loss is :ref:`loss-siamese_mae` with coefficient ``lambda_pen`` on the gap. It requires observed RUL at both paired endpoints under the public training workflow.

For endpoint predictions :math:`p_i,p_j`, aligned targets :math:`y_i,y_j` and the paired gap output :math:`g`, minimize.

.. math::

   L=E|p_i-y_i|+E|p_j-y_j|+\lambda E|g-(y_i-y_j)|.

Objective definitions and reduction conventions are given in :ref:`loss-siamese_mae`.

Training strategy
-----------------

Shared convolutional encoder and point head. Siamese MAE with gap penalty. Shared encoder and head. Single stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import Siamese

   model = Siamese()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import Siamese
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead

   model = Siamese(regressor=MLPHead(128, (24,), squeeze=True))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import Siamese

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = Siamese(batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

No specific published training recipe has been established for the paired convolutional model.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`PooledConv <api-PooledConv>` (``pooled_conv``) with its original readout
  and :ref:`MLPHead <api-MLPHead>` (``siamese_mlp``).
- **Registered alternatives and custom components.** A vector encoder such as
  :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) or a compatible custom encoder can be shared across
  the two inputs. The :ref:`projector pipeline <api-ProjectorPipeline>` must produce
  a known-width vector for the point-vector head.
- **Mandatory objective.** :ref:`siamese_mae <api-siamese_mae>` uses both endpoint labels and within-pair
  differences. Inference scores individual windows with the shared predictor.

References
----------

A model-specific publication has not been established.
