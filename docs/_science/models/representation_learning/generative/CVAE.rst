Overview
--------

Learns Gaussian sequence representations from sensor reconstruction, using a separate labelled branch for the downstream task. The default inference path reads intermediate deterministic features; the latent-mean option instead reads posterior location.

Reconstruction requires a sensor-only pool, supplied explicitly or as truncated training trajectories. Observed complete trajectories define the RUL readout targets.

Architecture
------------

.. image:: /_static/model-diagrams/cvae.svg
   :alt: Sensor window. Unlabelled sequence encoder → Copy encoder weights;Gaussian decoder (fit) → Labelled features and GRU RUL head
   :class: model-architecture

The original labelled and unlabelled branches each use a time-distributed dense encoder (channels → 10 → 7, ReLU, dropout 0.5) and affine Gaussian location and log-variance heads of width 7. The shared sequence decoder has hidden widths 20 and 28. The point head is a GRU of width 50 over the deterministic features. With ``prediction_input="latent_mean"``, the point head is an LSTM of width 32 followed by an 8-wide dense layer and the decoder uses a single 20-wide hidden layer. The decoder is required and reconstructs the effective input window from sampled per-step latents during pretraining. The fitted point predictor uses the labelled encoder and regressor. The point head consumes a time-aligned feature or mean sequence and returns one column. The feature mode requires access to the pre-Gaussian sequence. An injected encoder or projector instance is shared across the sequential stages so the trained instance is carried into the frozen readout stage.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Fit uses reconstruction MSE plus ``beta`` times Gaussian KL, summed over latent coordinates per time step. It copies encoder weights, freezes the representation branches and decoder, then trains the recurrent readout on observed targets.

Let :math:`q(z\mid x)` denote a diagonal Gaussian at each input step and :math:`\hat x` the sampled reconstruction. The KL averages over batch and time after summing latent coordinates.

.. math::

   L_{\rm pre}=\operatorname{MSE}(\hat x,x)+\beta D_{\rm KL}(q\Vert \mathcal N(0,I)).

Objective definitions and reduction conventions are given in :ref:`loss-variational_mse`, :ref:`loss-rmse`.

Training strategy
-----------------

Independent dense variational branches, decoder and recurrent head. Reconstruction MSE plus KL, then point regression. Unlabelled encoder and decoder, then selected labelled branch parameters. Copies the unlabelled encoder and freezes both encoders and decoder while fitting the GRU.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import CVAE

   model = CVAE()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import CVAE
   from rulforge.components.generic.regressors.deterministic.gru import GRUReadout

   model = CVAE(regressor=GRUReadout(7, hidden_dim=24))

Example C. Customize the architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from torch import nn
   from rulforge.components.generic.decoders.dense.sequence_mlp import MLPDecoder
   from rulforge.components.generic.projectors import GaussianProjection
   from rulforge.components.generic.regressors.deterministic.gru import GRUReadout
   from rulforge.methods import CVAE


   class SensorEncoder(nn.Linear):
       input_size = 3
       output_size = 8
       output_kind = "sequence"


   model = CVAE(
       encoder=SensorEncoder(3, 8),
       projector=GaussianProjection(8, 4, input_kind="sequence"),
       regressor=GRUReadout(8, hidden_dim=5),
       decoder=MLPDecoder(4, 3, hidden_dims=(8,)),
   )

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import CVAE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = CVAE(batch_size=4, device="cpu", epochs=1, pretrain_epochs=1)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

The archived Chen et al. (2024) attribution lacks a resolved bibliographic record.

Component contracts and configuration
-------------------------------------

- **Default.** Labelled and unlabelled :ref:`DenseVariationalEncoder <api-DenseVariationalEncoder>` branches
  use ``feature_sequence_mlp``, :ref:`MLPDecoder <api-MLPDecoder>` uses ``variational_mlp``,
  and the prediction head uses :ref:`GRUReadout <api-GRUReadout>` (``gru``).
- **Registered alternatives and custom components.** ``one_hidden_sequence_mlp``
  is another MLP decoder selection with configurable dimensions. It must
  reconstruct the effective sensor sequence from sampled latents. A custom
  encoder or :ref:`projector pipeline <api-ProjectorPipeline>` must produce per-step
  mean and log variance. Feature-mode RUL also requires the encoder's
  time-major feature sequence.
- **Mandatory objective and fine-tuning.** :ref:`variational_mse <api-variational_mse>` pretrains the
  autoencoder. The default downstream fit freezes the labelled encoder;
  use ``"joint"`` (:ref:`Joint <api-Joint>`), ``"frozen"`` (:ref:`Frozen <api-Frozen>`) or a
  parameter-selection callable. The recurrent readout predicts point RUL.

References
----------

A model-specific publication has not been established. See `Conference paper <https://arxiv.org/abs/1312.6114>`__.
