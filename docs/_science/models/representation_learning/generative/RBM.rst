Overview
--------

Uses contrastive divergence to initialize convolutional sensor features before supervised RUL fitting. The RBM phase accepts sensor observations without their RUL labels.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/rbm.svg
   :alt: Sensor window. Convolutional positive and negative phases → Copy filter weights and bias → CNN point predictor
   :class: model-architecture

The original six-block CNN uses base width 16, a filter cap of 64, kernel 3, dropout 0.2 and a 64-wide affine embedding. The convolutional RBM pretrains 16 filters by contrastive divergence. The original point head uses input batch normalization and hidden width 32. A replacement encoder must expose compatible first-layer convolution weights and normalization bias for transfer, then produce vectors for point prediction. The energy model is used in pretraining. There is no public reconstruction decoder slot.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The optimizer follows the difference of negative and positive phase statistics. Only the learned convolutional filters and hidden biases initialize the downstream CNN. Supervised training uses MSE.

Let :math:`S_+` and :math:`S_-` denote positive and negative convolutional phase statistics.

.. math::

   L_{\rm pre}=S_--S_+.

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`, :ref:`loss-rbm_contrastive_divergence`.

Training strategy
-----------------

Convolutional RBM and CNN predictor. RBM phase contrast, then point loss. RBM, then CNN predictor. Copies RBM convolutional filters and hidden biases.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import RBM

   model = RBM()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import RBM
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead

   model = RBM(regressor=MLPHead(64, (12,), squeeze=True))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import RBM

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = RBM(batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`ConvolutionalRBM <api-ConvolutionalRBM>` (``convolutional_rbm``) learns filters
  for the convolutional :ref:`Encoder <api-Encoder>` in the supervised CNN with
  :ref:`MLPHead <api-MLPHead>` (``convolutional_mlp``).
- **Custom components.** The encoder must expose compatible convolution
  weights for filter transfer. The :ref:`projector pipeline <api-ProjectorPipeline>`
  and point head must match its regression feature width. No decoder choice
  is exposed for the RBM's internal reconstruction.
- **Mandatory objective and fine-tuning.** :ref:`rbm_contrastive_divergence <api-rbm_contrastive_divergence>`
  pretrains the filters before supervised squared-error fitting. A custom
  callable ``fine_tuning`` can select downstream parameters. See
  :ref:`ParameterSelection <api-ParameterSelection>`.

References
----------

A model-specific publication has not been established. See `Journal article <https://doi.org/10.1162/089976602760128018>`__.
