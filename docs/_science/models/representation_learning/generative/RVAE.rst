Overview
--------

Jointly learns sensor reconstruction and an empirical predictive RUL distribution. Censored observations can contribute to representation learning while the RUL score is computed on observed targets.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/rvae.svg
   :alt: Sensor window. Recurrent Gaussian encoder → Latent draws → Sensor LSTM decoder (fit);Affine RUL readout → Empirical RUL draws
   :class: model-architecture

The original encoder uses three 32-wide LSTM layers, dropout 0.2 and last-step Gaussian location and scale of width 32. The original decoder uses a latent affine map and three 32-wide LSTM layers with dropout 0.2 to reconstruct effective time-major sensor windows. The point regressor applies the affine widths 32 and 16 to latent draws. A compatible encoder or projector must preserve a Gaussian location and positive scale vector. The regressor receives vector batches and returns one point column per draw. The decoder is required during training and sampled inference uses the encoder and regressor.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The joint objective adds empirical CRPS, weighted sensor reconstruction MSE and sampled latent KL. The affine readout maps repeated latent draws to original-unit RUL. The decoder is used for training.

Let :math:`L_{\rm obs}` be empirical CRPS on windows with observed RUL, :math:`L_{\rm rec}` the sensor reconstruction MSE and :math:`K` the KL computed from fitted latent draw moments.

.. math::

   L=L_{\rm obs}+\lambda_k K+\lambda_r L_{\rm rec}.

Objective definitions and reduction conventions are given in :ref:`loss-empirical_crps`, :ref:`loss-sampled_rmse`, :ref:`loss-mse`, :ref:`loss-sampled_kl`.

Training strategy
-----------------

Latent Gaussian encoder, decoder and sampled point readout. Empirical CRPS, window reconstruction and sampled KL. Encoder, decoder and head. Single joint stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The empirical distribution holds ``samples`` of shape ``(draws, M)`` in RUL units. A Boolean mask per trajectory can exclude censored windows from supervised scoring.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import RVAE

   model = RVAE()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import RVAE
   from torch import nn

   model = RVAE(regressor=nn.Linear(32, 1))

Example C. Customize the architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from torch import nn
   from rulforge.components.generic.decoders.recurrent.attention import AttentionDecoder
   from rulforge.components.generic.encoders.recurrent import LSTMEncoder
   from rulforge.components.generic.projectors import GaussianProjection
   from rulforge.methods import RVAE

   # Effective sensor windows have 12 steps and 3 channels.
   model = RVAE(
       encoder=LSTMEncoder(3, hidden_dim=8, num_layers=1),
       projector=["last_state", GaussianProjection(8, 4, parameter="scale")],
       regressor=nn.Linear(4, 1),
       decoder=AttentionDecoder(4, 12, 3, num_layers_lstm=1, num_hidden_lstm=8),
   )

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import RVAE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = RVAE(batch_size=4, device="cpu", epochs=1, encoder_first_lstm_hidden_dim=8, encoder_second_lstm_hidden_dim=8, training_draws=3, draws=3)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["distribution"]["samples"].mean(axis=0)

Notes and limitations
---------------------

Scientific attribution of the joint reconstruction and sampled-CRPS recipe is unresolved.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`ProbabilisticLSTM <api-ProbabilisticLSTM>` (``probabilistic_lstm``),
  :ref:`AttentionDecoder <api-AttentionDecoder>` (``recurrent``) and :ref:`AffineMomentHead <api-AffineMomentHead>` (``affine``).
- **Registered alternatives and custom components.** An initialized vector
  encoder such as :ref:`LSTMEncoder <api-LSTMEncoder>` can use a scale-parameterized :ref:`GaussianProjection <api-GaussianProjection>`. The encoder readout must
  return Gaussian location and scale vectors. A decoder is mandatory and
  must reconstruct the effective sensor window from a draw.
  The alternative ``linear`` :ref:`point head <api-linear>` or a custom regressor must
  return one column per draw.
- **Mandatory objectives and inference.** Empirical :ref:`CRPSLoss <api-CRPSLoss>`, squared
  reconstruction error and the :ref:`sampled Gaussian KL <api-GaussianKL>` fit
  the model jointly. Inference returns empirical RUL draws.

References
----------

A model-specific publication has not been established. See `Conference paper <https://arxiv.org/abs/1312.6114>`__.
