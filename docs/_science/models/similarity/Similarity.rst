Overview
--------

Learns a scalar health trajectory through supervised and reconstruction terms, then compares trajectories to historical references to estimate remaining life. This shifts the RUL estimation step from direct point regression to reference retrieval.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/similarity.svg
   :alt: Sensor window. Health-indicator autoencoder → Sensor reconstruction (fit);Health indicator sequence → Training reference matching → Point RUL
   :class: model-architecture

The original masked-attention encoder decreases widths by factor 2 down to a minimum of 2, uses up to four heads dividing the effective channel width, and applies dropout 0.2. The original pointwise affine head produces one health indicator per step and the mirrored masked-attention decoder reconstructs the effective sensor window from it. An injected encoder and decoder accept the validity mask. An injected projector preserves the masked sequence and the regressor returns one HI column per step. The decoder is required for joint fitting. Supply a complete autoencoder module through ``autoencoder`` to replace the whole network. Its forward method must accept the mask and return reconstruction and a scalar HI per time step, with the effective signal and mask added in context mode. The complete module has its own feature extractor. RUL inference compares the predicted HI sequence to training trajectories.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The objective sums masked sensor MSE and health-indicator MSE. Prediction combines the candidate reference RULs using the retained trajectory matches. One estimate is reported per asset, and reference histories are needed for prediction.

For mask-selected sensors :math:`x` and health targets :math:`h`, with corresponding outputs :math:`\hat x,\hat h`, minimize.

.. math::

   L=\omega_1\operatorname{MSE}(\hat x,x)+\omega_2\operatorname{MSE}(\hat h,h).

Objective definitions and reduction conventions are given in :ref:`loss-similarity_reconstruction`.

Training strategy
-----------------

Attention encoder/decoder and health readout. Masked reconstruction and health error. Encoder, decoder and health readout. Prediction matches learned health trajectories to training references.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per asset. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``.

Examples
--------

Use ``Similarity(architecture="smsae")`` or
``Similarity(architecture="lstm_autoencoder")`` to select a complete
health-trajectory network. The matching objective needs a masked scalar
health indicator at each time step. The CNN autoencoder produces a
window embedding and is incompatible with this requirement.

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import Similarity

   model = Similarity()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import Similarity

   model = Similarity(projector="dense")

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import Similarity
   from rulforge.components.similarity.autoencoders import LSTMAutoencoder

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = Similarity(batch_size=4, device="cpu", epochs=1, autoencoder=LSTMAutoencoder(input_dim=C))
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`SMSAE <api-SMSAE>` uses :ref:`SimilarityEncoder <api-SimilarityEncoder>` and :ref:`SimilarityDecoder <api-SimilarityDecoder>`
  (both ``similarity_attention``) with their original projector and a
  :ref:`linear <api-linear>` health-indicator head (``masked_linear``).
- **Named alternative and custom components.** Choose
  ``autoencoder="lstm"`` for :ref:`LSTMAutoencoder <api-LSTMAutoencoder>`. A complete custom
  autoencoder can be a module or factory with the mask and context
  contract described in the API below. With SMSAE, component overrides
  must preserve the masked sequence through the projector, return one
  health indicator per step and reconstruct the effective sensor window.
  Choose a complete autoencoder or individual overrides.
- **Mandatory objective and inference.** :ref:`similarity_reconstruction <api-similarity_reconstruction>`
  combines sensor and health-indicator supervision. :ref:`predict_health_indicator <api-predict_health_indicator>`
  extracts the trajectories used by :ref:`TrajectorySimilarity <api-TrajectorySimilarity>` to match references
  and return one point estimate per asset.

References
----------

A new supervised multi-head self-attention autoencoder for health indicator construction and similarity-based machinery RUL prediction (2023). `Catalogue source <https://doi.org/10.1016/j.aei.2023.101973>`_.
