Overview
--------

Uses within-trajectory time gaps as pretraining targets for distances between embeddings. The point head subsequently learns the absolute RUL scale from observed labels.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/ssl.svg
   :alt: Sensor window. Same-trajectory window pairs → Shared CNN → Embedding distance (fit);Point RUL readout
   :class: model-architecture

The original channel-first CNN has six blocks, base width 16 capped at 64, kernel 3 and dropout 0.2. Its flatten-and-affine readout emits a 64-wide L2-normalized vector. The point MLP uses input batch normalization and hidden width 32. The same encoder/projector provides endpoint vectors for the temporal-distance loss and for RUL inference. Alternative encoders may receive time-major or channel-first windows according to their declared layout. The distance pretraining objective has no decoder.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Fit uses MSE between epsilon-stabilized PyTorch pairwise distance and the sampler's relative target, then fits the shared CNN and RUL readout using observed RUL. A sensor-only stream can contribute pairs of sufficient temporal extent.

For paired embeddings :math:`z_i,z_j` and the sampled distance target :math:`g_{ij}`, the preparation step uses.

.. math::

   L_{\rm pre}=E[(\|z_i-z_j\|_2-g_{ij})^2].

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`.

Training strategy
-----------------

Shared CNN encoder and point readout. Pair-distance loss, then point regression. Encoder, then predictor. Shares encoder weights.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SSL

   model = SSL()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SSL
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead

   model = SSL(regressor=MLPHead(64, (12,), squeeze=True))

Example C. Customize the architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.components.generic.encoders.recurrent import LSTMEncoder
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead
   from rulforge.methods import SSL

   model = SSL(
       encoder=LSTMEncoder(3, hidden_dim=8, num_layers=1),
       projector=["attention", "dense"],
       regressor=MLPHead(8, (4,), squeeze=True),
   )

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import SSL

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = SSL(batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** The shared convolutional :ref:`Encoder <api-Encoder>` (``convolutional``)
  and :ref:`MLPHead <api-MLPHead>` (``convolutional_mlp``) learn from paired windows and then
  observed RUL. There is no reconstruction decoder.
- **Custom components.** Preserve the CNN path's convolutional layout and
  the feature tensors consumed by the pair encoder. A regression projector
  must provide the head's expected vector width. See :ref:`ProjectorPipeline <api-ProjectorPipeline>`.
- **Training and fine-tuning.** Pair-distance pretraining and supervised
  prediction use :ref:`SquaredErrorLoss <api-SquaredErrorLoss>`. A callable ``fine_tuning`` can select
  downstream parameters after pretraining. See :ref:`ParameterSelection <api-ParameterSelection>`.

References
----------

A model-specific publication has not been established.
