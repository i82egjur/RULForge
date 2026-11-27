Health trajectory similarity
============================

See the :doc:`public model comparison <../models>`.

:Family: ``similarity``
:Default variant: ``default``
:Selectors: :ref:`similarity <model-similarity>`

.. _model-similarity:

similarity
----------

:Scientific source: `A new supervised multi-head self-attention autoencoder for health indicator construction and similarity-based machinery RUL prediction (2023) <https://doi.org/10.1016/j.aei.2023.101973>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`similarity_attention <encoder-similarity_attention>`
:Regressor: :ref:`health_indicator <regressor-health_indicator>`
:Decoder: :ref:`similarity_attention <decoder-similarity_attention>`
:Auxiliary components: —
:Protocol: :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`similarity_reconstruction <loss-similarity_reconstruction>` ``{"reconstruction_weight": 0.2, "supervision_weight": 0.8}``
:Configured loss slots: ``supervised`` :ref:`similarity_reconstruction <loss-similarity_reconstruction>` ``{"reconstruction_weight": 0.2, "supervision_weight": 0.8}`` · ``validation`` :ref:`similarity_reconstruction <loss-similarity_reconstruction>` ``{"reconstruction_weight": 0.2, "supervision_weight": 0.8}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL from health-trajectory matching
:Datasets and limits: FD001 is the default. Keep chronological training reference and test histories for matching. A terminal prediction is returned for each evaluated history.
:Implementation provenance: rulforge.models.similarity.SMSAE
:Adaptations: Fits a masked health trajectory and reconstructs signals. RUL uses matching against local training histories.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('similarity', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('similarity', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dropout": 0.2,
       "max_heads": 4,
       "min_dim": 2,
       "reduction_factor": 2.0
     },
     "architectures": {
       "decoder": "similarity_attention",
       "encoder": "similarity_attention",
       "model": "similarity_autoencoder",
       "regressor": "health_indicator"
     },
     "batch_size": 32,
     "epochs": 50,
     "evaluation": {
       "metrics": null,
       "parameters": {}
     },
     "evaluation_batch_size": 64,
     "feature_extraction_enabled": false,
     "feature_extractor": {
       "band": [
         100.0,
         1000.0
       ],
       "ema_alpha": 0.3,
       "features": [
         "mean",
         "std",
         "msra",
         "rms",
         "peak_to_peak",
         "skewness",
         "kurtosis",
         "crest_factor",
         "clearance_factor",
         "shape_factor",
         "impulse_factor"
       ],
       "patch_size": 64,
       "sampling_rate": 25600.0,
       "spectral_band_width": 1,
       "spectral_interval": 1,
       "stft_frame": 16
     },
     "inference": {
       "delta_T": 1,
       "gamma": 0.9,
       "lam": 0.003,
       "top_k": 5
     },
     "losses": {
       "supervised": {
         "hyperparameters": {
           "reconstruction_weight": "$omega_1",
           "supervision_weight": "$omega_2"
         },
         "name": "similarity_reconstruction"
       },
       "validation": {
         "hyperparameters": {
           "reconstruction_weight": "$omega_1",
           "supervision_weight": "$omega_2"
         },
         "name": "similarity_reconstruction"
       }
     },
     "lr": 0.001,
     "omega_1": 0.2,
     "omega_2": 0.8,
     "preprocessing": {
       "alpha": 2.0
     },
     "training": {
       "auxiliary_losses": [],
       "builder": "health_indicator",
       "fine_tuning": "joint",
       "optimization": "standard",
       "prediction": "similarity",
       "representation_loss": "supervised",
       "sampling": "preprocessing_similarity",
       "trainer": "reconstruction"
     }
   }

.. raw:: html

   </details>
