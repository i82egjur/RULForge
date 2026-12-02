Overview
--------

Learns convolutional features from sensor reconstruction before fitting scalar RUL. Reconstruction can draw on sensor-only trajectories to learn the representation when RUL labels are scarce.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/cnn_autoencoder.svg
   :alt: Sensor window. Paired windows and shared CNN → Transfer encoder to point CNN;Reconstruction decoder (fit);Optional domain head (fit)
   :class: model-architecture

The original CNN has four blocks, base width 64, kernel 3, dropout 0.1 and a 32-wide normalized embedding. Its mirrored convolutional decoder reconstructs channel-first windows. The original point MLP has input batch normalization and hidden width 16. By default the reconstruction encoder transfers its weights to the supervised encoder. An injected encoder or projector instance is reused across stages. A decoder with a declared input kind can consume the encoder's raw features when those differ from the predictive vector. An injected decoder declares channel-first or time-major sensor output and is optimized during reconstruction. Inference uses the predictive embedding and point head.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The pretraining reconstruction term uses squared error and can add a domain term. Only the encoder is transferred to the supervised predictor. The decoder and domain head are used in training.

For paired reconstructions with sensor target :math:`x` and output :math:`\hat x`, the reconstruction term is.

.. math::

   L_{\rm rec}=E[(\hat x-x)^2].

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`, :ref:`loss-bce_logits`.

Training strategy
-----------------

CNN encoder/decoder, optional domain head and CNN readout. Reconstruction with optional domain BCE, then point regression. Reconstruction model, then predictor. Copies pretrained encoder weights.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Select the paired convolutional architecture with
``AE(architecture="cnn_autoencoder")``. The independently composed
encoder, projector, decoder and readout path is shown below. The registered
SMSAE and LSTM autoencoder configurations produce masked scalar health
sequences for Similarity. AE's downstream window regressor requires a
transferable vector representation.

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import AE

   model = AE(architecture="cnn_autoencoder")

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import AE
   from rulforge.components.decoders import TemporalConvDecoder

   model = AE(architecture="cnn_autoencoder", decoder=TemporalConvDecoder(3, 32, 3, 4, 32, 12, dropout=0.1))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import AE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = AE(architecture="cnn_autoencoder", batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default composed path.** :ref:`StackedLSTM <api-StackedLSTM>` (``stacked_lstm``) with its
  original readout, :ref:`AttentionDecoder <api-AttentionDecoder>` (``recurrent``) and :ref:`MLPHead <api-MLPHead>`
  (``mlp``). The decoder reconstructs effective sensor windows from the
  encoder vector. :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) is a registered encoder
  alternative. The :ref:`projector pipeline <api-ProjectorPipeline>` configures the
  downstream regression readout.
- **Named CNN preset.** ``architecture="cnn_autoencoder"`` uses the convolutional
  :ref:`Encoder <api-Encoder>`, :ref:`Decoder <api-Decoder>`, ``convolutional_mlp`` :ref:`MLPHead <api-MLPHead>` and the paired
  :ref:`AutoencoderPretraining <api-AutoencoderPretraining>` network. The paired decoder follows that preset's
  reconstruction geometry.
- **Custom components and objectives.** Supply modules with the selected
  path's input and output contracts. ``reconstruction_loss`` and
  ``regression_loss`` accept a compatible registered selection or callable.
  The point defaults use :ref:`SquaredErrorLoss <api-SquaredErrorLoss>`. The composed path can also use
  a conditional Gaussian head and :ref:`NLLLoss <api-NLLLoss>` for regression.
- **Fine-tuning and inference.** Use ``"joint"`` (:ref:`Joint <api-Joint>`), ``"frozen"``
  (:ref:`Frozen <api-Frozen>`) or a parameter-selection callable after reconstruction. Inference
  uses the downstream encoder and readout.

References
----------

A model-specific publication has not been established.

Composed autoencoder
--------------------

Construct ``AE`` with a reusable encoder, projector, decoder and regressor to
learn a representation through sensor reconstruction and then fit the RUL
readout. Use a :ref:`fine-tuning policy <generic-training-strategies>`
to control which parameters the downstream stage updates.

.. code-block:: python

   import numpy as np

   from rulforge.components.decoders import AttentionDecoder
   from rulforge.components.encoders import LSTMEncoder
   from rulforge.methods import AE

   rng = np.random.RandomState(4)
   X_train = rng.normal(size=(8, 12, 3)).astype(np.float32)
   y_train = np.arange(8, 0, -1, dtype=np.float32)
   X_test = rng.normal(size=(5, 12, 3)).astype(np.float32)

   model = AE(
       encoder=LSTMEncoder(3, hidden_dim=8),
       projector="last_state",
       decoder=AttentionDecoder(8, 12, 3, num_layers_lstm=1),
       regressor="mlp",
       reconstruction_loss="mse",
       regression_loss="mse",
       fine_tuning="frozen",
       pretrain_epochs=1,
       epochs=1,
       device="cpu",
   )
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
