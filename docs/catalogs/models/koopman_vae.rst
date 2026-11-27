Variational Koopman dynamics
============================

See the :doc:`public model comparison <../models>`.

:Family: ``koopman_vae``
:Default variant: ``default``
:Selectors: :ref:`koopman_vae <model-koopman_vae>`

.. _model-koopman_vae:

koopman_vae
-----------

:Scientific source: Direct paper attribution for this local variational extension is unresolved.
:Attribution: unverified scientific attribution
:Encoder: :ref:`gaussian_lstm <encoder-gaussian_lstm>`
:Regressor: :ref:`koopman_mlp <regressor-koopman_mlp>`
:Decoder: —
:Auxiliary components: ``projection`` :ref:`koopman_projection <auxiliary-koopman_projection>`, ``operator`` :ref:`koopman_operator <auxiliary-koopman_operator>`
:Protocol: :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Representation objective: :ref:`koopman_consistency <loss-koopman_consistency>` in the joint stage.
:Regression objective: :ref:`empirical_crps <loss-empirical_crps>`
:Configured loss slots: ``supervised`` :ref:`empirical_crps <loss-empirical_crps>` · ``validation`` :ref:`sampled_rmse <loss-sampled_rmse>` · ``consistency`` :ref:`koopman_consistency <loss-koopman_consistency>` · ``kl`` :ref:`standard_kl_scale <loss-standard_kl_scale>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: empirical RUL draws
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.koopman_vae.TFKVAE
:Adaptations: Combines a stochastic recurrent encoder with latent transition consistency, KL and empirical RUL CRPS.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('koopman_vae', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('koopman_vae', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "encoder": {
         "attention_size": 4,
         "dropout": 0.2,
         "num_hidden2_lstm": 32,
         "num_hidden_1_lstm": 32,
         "num_layers_1_lstm": 3
       },
       "koopman_dim": 32,
       "regressor": {
         "dropout_p": 0.2,
         "hidden_dims": [
           200
         ]
       }
     },
     "architectures": {
       "encoder": "gaussian_lstm",
       "operator": "koopman_operator",
       "projection": "koopman_projection",
       "regressor": "koopman_mlp"
     },
     "batch_size": 32,
     "checkpoint_warmup": 10,
     "early_stopping": 60,
     "epochs": 1000,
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
       "draws": 30
     },
     "kl_weight": 0.001,
     "koopman_weight": 0.05,
     "losses": {
       "consistency": {
         "name": "koopman_consistency"
       },
       "kl": {
         "name": "standard_kl_scale"
       },
       "supervised": {
         "name": "empirical_crps"
       },
       "validation": {
         "name": "sampled_rmse"
       }
     },
     "lr": 0.001,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "scheduler": {
       "factor": 0.25,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [
         "kl"
       ],
       "builder": "koopman_vae",
       "fine_tuning": "joint",
       "optimization": "standard",
       "prediction": "koopman_vae",
       "representation_loss": "consistency",
       "sampling": "koopman_vae",
       "scheduler": "plateau",
       "trainer": "dynamics"
     },
     "training_draws": 30,
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
