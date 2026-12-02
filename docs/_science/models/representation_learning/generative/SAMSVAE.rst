Overview
--------

Uses attention-weighted recurrent contexts to build sequential latent priors and posteriors. Labelled sequences train Gaussian RUL predictions, and the optional sensor reconstruction stream adds an auxiliary ELBO.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/sam_svae.svg
   :alt: Sensor window. Sensor and label recurrent contexts → Conditional prior and posterior → Gaussian RUL output;Optional reconstruction (fit) → Prior-based terminal Gaussian
   :class: model-architecture

The original sensor encoder and supervised label encoder are SAM BiGRUs of width 128 per direction. Each branch uses a GRUCell and Gaussian prior and posterior MLPs, with latent width 16. The supervised Gaussian head predicts one observation per step from a 272-wide context and the auxiliary Gaussian decoder reconstructs sensor channels from a 144-wide context. An encoder/projector replacement must return two aligned forward and backward sensor sequences of its declared width. Regressor and decoder return mean and positive scale with the same shape as their respective observation. The sensor decoder serves the unlabelled ELBO. Pass ``decoder=None`` when the unlabelled reconstruction objective is inactive. Inference uses the supervised latent prior and the Gaussian RUL head.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

Observation NLL and posterior-to-prior KL are each summed across their last axis and averaged over time and batch. The auxiliary ELBO is weighted by ``lambda_u``. Inference uses the supervised prior and reports the terminal output.

Let :math:`L_{\rm lab}` score the labelled Gaussian RUL sequence and :math:`L_{\rm sen}` score auxiliary sensor reconstruction. Each is the corresponding Gaussian NLL plus prior–posterior KL.

.. math::

   L=L_{\rm lab}+\lambda_u L_{\rm sen}.

Objective definitions and reduction conventions are given in :ref:`loss-sequential_elbo`, :ref:`loss-rmse`.

Training strategy
-----------------

Sensor and label recurrent encoders, latent prior/posterior and Gaussian decoder/readout. Supervised sequential ELBO plus weighted unlabelled ELBO. Joint model. Single joint stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per asset. Let ``M`` denote the number of results. The Gaussian mapping contains ``mean`` and ``std``, each of shape ``(M,)``. Per-step targets may be supplied as ``(N,T)``. The public forecast uses the last step in each asset's terminal window.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SAMSVAE

   model = SAMSVAE()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SAMSVAE
   from rulforge.components.generic.layers.distributions import GaussianNet

   model = SAMSVAE(regressor=GaussianNet(272, 1, hidden_dim=48))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import SAMSVAE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = SAMSVAE(batch_size=4, device="cpu", epochs=1, hidden_dim=8, latent_dim=3)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["distribution"]["mean"]

Notes and limitations
---------------------

The paper describes dynamic serialization and a control-theoretic latent state space. The local Gaussian model has attention-weighted recurrent contexts and an auxiliary reconstruction objective. An exact implementation match remains unverified.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`SAMBiGRU <api-SAMBiGRU>` (``sam_bigru``) supplies the sequence encoder
  and label encoder. :ref:`GaussianNet <api-GaussianNet>` (``gaussian_mlp``) supplies both the
  RUL readout and sensor decoder.
- **Custom components.** A replacement :ref:`projector pipeline <api-ProjectorPipeline>`
  must preserve the bidirectional sequence contract. The readout must
  expose Gaussian location and positive scale. Unlabelled ELBO training
  also requires a Gaussian decoder for the effective sensor width.
- **Mandatory objective and inference.** :ref:`sequential_elbo <api-sequential_elbo>` uses the
  method's sequential prior and posterior. Prediction propagates sampled
  latent states through the Gaussian RUL head.

References
----------

Zhang et al. (2026), Remaining useful life prediction based on self-attention mechanism-sequential variational autoencoder. `Catalogue source <https://doi.org/10.1016/j.aei.2025.104242>`_.
