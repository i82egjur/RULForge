RVAE
====

See the :doc:`public model comparison <../models>`.

:Family: ``rvae``
:Default variant: ``joint-reconstruction``
:Selectors: :ref:`rvae:joint-reconstruction <model-rvae:joint-reconstruction>`, :ref:`rvae:latent-kl-readout <model-rvae:latent-kl-readout>`

.. _model-rvae:joint-reconstruction:

rvae:joint-reconstruction
-------------------------

:Scientific source: Scientific attribution of the joint reconstruction and sampled-CRPS recipe is unresolved.
:Attribution: unverified scientific attribution
:Historical aliases: ``rvae``
:Encoder: :ref:`gaussian_lstm <encoder-gaussian_lstm>`
:Regressor: :ref:`affine <regressor-affine>`
:Decoder: :ref:`recurrent <decoder-recurrent>`
:Auxiliary components: —
:Protocol: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`
:Representation objective: :ref:`mse <loss-mse>` in the joint stage.
:Regression objective: :ref:`empirical_crps <loss-empirical_crps>`
:Configured loss slots: ``supervised`` :ref:`empirical_crps <loss-empirical_crps>` · ``validation`` :ref:`sampled_rmse <loss-sampled_rmse>` · ``reconstruction`` :ref:`mse <loss-mse>` · ``kl`` :ref:`sampled_kl <loss-sampled_kl>` ``{"epsilon": 1e-06}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: empirical RUL draws
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.rvae.RecurrentVAE
:Adaptations: Joint reconstruction MSE, sampled latent KL and observed-RUL empirical CRPS. Uses diagonal Gaussian location and scale, an attention recurrent decoder and an affine readout in one joint stage.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('rvae:joint-reconstruction', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('rvae:joint-reconstruction', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "decoder": {
         "dropout": 0.2,
         "num_hidden_lstm": 32,
         "num_layers_lstm": 3
       },
       "encoder": {
         "attention_size": 4,
         "dropout": 0.2,
         "num_hidden2_lstm": 32,
         "num_hidden_1_lstm": 32,
         "num_layers_1_lstm": 3
       },
       "regressor": {
         "dropout_p": 0.2,
         "hidden_dims": [
           32,
           16
         ]
       }
     },
     "architectures": {
       "decoder": "recurrent",
       "encoder": "gaussian_lstm",
       "regressor": "affine"
     },
     "batch_size": 32,
     "checkpoint_warmup": 10,
     "early_stopping": 25,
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
     "kl_epsilon": 1e-06,
     "kl_weight": 0.001,
     "losses": {
       "kl": {
         "hyperparameters": {
           "epsilon": "$kl_epsilon"
         },
         "name": "sampled_kl"
       },
       "reconstruction": {
         "name": "mse"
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
     "reconstruction_weight": 0.25,
     "scheduler": {
       "factor": 0.25,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [
         "kl"
       ],
       "builder": "recurrent_autoencoder",
       "fine_tuning": "joint",
       "optimization": "standard",
       "prediction": "rvae",
       "representation_loss": "reconstruction",
       "sampling": "rvae",
       "scheduler": "plateau",
       "trainer": "reconstruction"
     },
     "training_draws": 30,
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>

.. _model-rvae:latent-kl-readout:

rvae:latent-kl-readout
----------------------

:Scientific source: `Costa and Sánchez, Remaining Useful Life Estimation Using a Recurrent Variational Autoencoder <https://doi.org/10.1007/978-3-030-86271-8_5>`__
:Attribution: published methodology adaptation
:Historical aliases: ``rvae_nahuel``
:Encoder: :ref:`masked_variational_lstm <encoder-masked_variational_lstm>`
:Regressor: :ref:`dense_column <regressor-dense_column>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`variational_readout <protocol-variational_readout>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}``
:Configured loss slots: ``supervised`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}`` · ``validation`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: empirical RUL draws
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.rvae_nahuel.NahuelRVAE
:Adaptations: Native Torch port of the archived Keras model. A sentinel-masked bidirectional LSTM outputs mean and log variance. A dense point head fits RUL MSE on one latent draw plus Gaussian KL. The local predictor has no reconstruction decoder and returns repeated RUL draws.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('rvae:latent-kl-readout', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('rvae:latent-kl-readout', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "hidden_dim": 300,
       "latent_dim": 2,
       "readout_hidden_dim": 200
     },
     "architectures": {
       "encoder": "masked_variational_lstm",
       "model": "nahuel_rvae",
       "regressor": "dense_column"
     },
     "batch_size": 32,
     "early_stopping": 30,
     "epochs": 100,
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
       "draws": 50
     },
     "kl_weight": 1.0,
     "losses": {
       "supervised": {
         "hyperparameters": {
           "kl_weight": "$kl_weight"
         },
         "name": "variational_mse"
       },
       "validation": {
         "hyperparameters": {
           "kl_weight": "$kl_weight"
         },
         "name": "variational_mse"
       }
     },
     "lr": 0.0001,
     "max_grad_norm": 1.0,
     "optimizer": {
       "betas": [
         0.9,
         0.999
       ],
       "eps": 0.0001
     },
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "training": {
       "builder": "nahuel_rvae",
       "fine_tuning": "joint",
       "objective": "variational_rul",
       "optimization": "standard",
       "prediction": "rvae_nahuel",
       "sampling": "lstm",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
