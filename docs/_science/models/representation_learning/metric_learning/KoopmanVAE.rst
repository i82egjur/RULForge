Overview
--------

Combines stochastic RUL regression with Gaussian latent regularization and Koopman observable coordinates. Window pairs are drawn from the same trajectory, including histories with masked RUL labels.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/koopman_vae.svg
   :alt: Sensor window. Ordered Gaussian window pairs → Later-window mean alignment (fit);Current observable draws and RUL head → Empirical RUL samples
   :class: model-architecture

The original three-layer 32-wide LSTM uses dropout 0.2 and the last step to emit a 32-wide diagonal Gaussian. The original affine observable projection is 32 → 32 before a square Koopman operator and a point MLP (200-wide Tanh layer, dropout 0.2). Use ``projector`` to configure Gaussian latent parameterization and ``observable_projector`` to transform samples and means into the observable coordinates. The implemented consistency term compares a later Gaussian mean with its projected mean, so the observable and Gaussian widths must match. The forward pair path also computes operator forecasts. Inference uses observable draws and their point readout. There is no sensor decoder.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Fit adds empirical CRPS on observed RUL, a weighted squared error between the later Gaussian mean and its projected mean, and the average of current and later Gaussian KL penalties. The forward pair path also computes Koopman forecasts, which are outside the implemented fitting loss.

Let :math:`\mu_j` be the Gaussian mean of the later window and :math:`P(\mu_j)` its observable projection. :math:`K_i,K_j` are the two Gaussian regularizers.

.. math::

   L=L_{\rm CRPS,obs}+\lambda_d E\|\mu_j-P(\mu_j)\|_2^2+\tfrac{\lambda_k}{2}(K_i+K_j).

Objective definitions and reduction conventions are given in :ref:`loss-empirical_crps`, :ref:`loss-sampled_rmse`, :ref:`loss-koopman_consistency`, :ref:`loss-standard_kl_scale`.

Training strategy
-----------------

Gaussian encoder, projection, transition operator and RUL head. Empirical CRPS, alignment of the later Gaussian mean with its projection, and KL. Encoder, observable projection and RUL head receive the fitting gradients. Single joint stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The empirical distribution holds ``samples`` of shape ``(draws, M)`` in RUL units. A Boolean mask per trajectory can exclude censored windows from supervised scoring.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import KoopmanVAE

   model = KoopmanVAE()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import KoopmanVAE

   model = KoopmanVAE(observable_projector="dense")

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import KoopmanVAE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = KoopmanVAE(batch_size=4, device="cpu", epochs=1, encoder_first_lstm_hidden_dim=8, encoder_second_lstm_hidden_dim=8, koopman_dim=8, training_draws=3, draws=3)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["distribution"]["samples"].mean(axis=0)

Notes and limitations
---------------------

This local recurrent implementation has no documented paper match. Published TFK-VAE uses time-frequency embeddings and Transformer variational encoding.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`ProbabilisticLSTM <api-ProbabilisticLSTM>` (``probabilistic_lstm``),
  :ref:`LatentProjection <api-LatentProjection>` (``koopman_projection``) for observables,
  :ref:`KoopmanOperator <api-KoopmanOperator>` (``koopman_operator``) and :ref:`MLPHead <api-MLPHead>` (``tanh_mlp``).
- **Registered alternatives and custom components.** The latent readout must
  give Gaussian mean and positive scale. A custom vector encoder can use a
  scale-parameterized :ref:`GaussianProjection <api-GaussianProjection>`. Keep the separate
  ``observable_projector`` output width equal to the Gaussian latent width.
  The RUL head needs a matching latent width and must return point columns.
- **Mandatory objectives and inference.** :ref:`koopman_consistency <api-koopman_consistency>`, the
  ``standard_kl_scale`` :ref:`Gaussian KL <api-GaussianKL>` and empirical
  :ref:`CRPSLoss <api-CRPSLoss>` jointly train dynamics and RUL. Prediction aggregates latent
  samples through the point head.

References
----------

A model-specific publication has not been established. See `Journal article <https://doi.org/10.1016/j.ress.2024.110351>`__.
