Overview
--------

Learns degradation observables through signal reconstruction with a conditioned latent dynamics operator. The point RUL forecast uses a least-squares relation estimated from labelled reference latents.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/kidm.svg
   :alt: Sensor window. Projected recurrent observables → Recurrent decoder (fit);Conditioned rollout (validation) → Least-squares latent readout
   :class: model-architecture

The original two-layer 100-wide LSTM projects its hidden state to 50 observables with dropout 0.1. A conditioned MLP with three 100-wide hidden layers returns the entries of one square transition matrix per observable. The two-layer 100-wide LSTM decoder reconstructs time-major sensor windows from current or evolved observables. A replacement encoder/projector must supply a vector for dynamics, decoding and inference. The decoder is required for reconstruction and transition validation. The RUL readout is minimum-norm affine least squares on reference observables at inference time.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Reconstruction supplies the optimization gradients. Rollout and observable consistency errors contribute to validation. Prediction fits the affine latent readout from the reference stream rather than fitting a parametric RUL head in the reconstruction stage.

Given reference observables :math:`z_i` with labelled RUL :math:`y_i`, the inference readout fits weights :math:`w` and intercept :math:`b`.

.. math::

   (w,b)=\arg\min_{w,b}\sum_i(y_i-w^\top z_i-b)^2.

Objective definitions and reduction conventions are given in :ref:`loss-mse`.

Training strategy
-----------------

Encoder, conditioned operator and decoder. Reconstruction for gradients and rolled-out signals and observables for validation. Parameters reached by reconstruction. Uses reconstruction gradients and fits the RUL readout from labelled reference latents.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import KIDM

   model = KIDM()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import KIDM
   from rulforge.components.generic.decoders.recurrent.attention import AttentionDecoder

   model = KIDM(decoder=AttentionDecoder(50, 12, 3, num_layers_lstm=1))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import KIDM

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = KIDM(batch_size=4, device="cpu", epochs=1, control_dim=8, hidden_dim=8, observable_dim=4)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`LSTMEncoder <api-LSTMEncoder>` (``projected_state_lstm``), :ref:`KoopmanDecoder <api-KoopmanDecoder>`
  (``koopman_lstm``) and :ref:`ConditionedOperator <api-ConditionedOperator>` (``conditioned_koopman``).
- **Registered alternatives and custom components.** A vector encoder such
  as ``lstm`` can use its original readout or a vector-producing
  :ref:`projector pipeline <api-ProjectorPipeline>`. The decoder is required and must
  reconstruct the effective window from that latent width. The registered
  ``recurrent`` :ref:`AttentionDecoder <api-AttentionDecoder>` provides the same vector-to-window contract.
- **Mandatory training and inference.** The conditioned operator fits
  reconstruction and transition errors using squared error. :ref:`LeastSquaresReadout <api-LeastSquaresReadout>`
  fits the affine RUL readout on the learned observables.

References
----------

Garmaev and Fink (2024), Deep Koopman Operator-based Degradation Modelling. `Publication <https://doi.org/10.1016/j.ress.2024.110351>`_. The local implementation uses a reconstruction-only gradient update and a fitted least-squares readout. `Upstream implementation <https://github.com/seregagarmaev/DKO_KIDM>`_.
