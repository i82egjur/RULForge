CVAE
====

See the :doc:`public model comparison <../models>`.

:Family: ``cvae``
:Default variant: ``feature-gru-frozen``
:Selectors: :ref:`cvae:feature-gru-frozen <model-cvae:feature-gru-frozen>`, :ref:`cvae:latent-mean-lstm <model-cvae:latent-mean-lstm>`

.. _model-cvae:feature-gru-frozen:

cvae:feature-gru-frozen
-----------------------

:Scientific source: The archived Chen et al. (2024) attribution lacks a resolved bibliographic record.
:Attribution: unverified scientific attribution
:Historical aliases: ``cvae``
:Encoder: :ref:`cvae_features <encoder-cvae_features>`
:Regressor: :ref:`gru <regressor-gru>`
:Decoder: :ref:`cvae_mlp <decoder-cvae_mlp>`
:Auxiliary components: ``unlabelled_encoder`` :ref:`cvae_features <encoder-cvae_features>`
:Protocol: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Representation objective: :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}``
:Regression objective: :ref:`rmse <loss-rmse>` ``{"epsilon": 1e-08}``
:Configured loss slots: ``pretraining`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}`` · ``pretraining_validation`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 1.0}`` · ``supervised`` :ref:`rmse <loss-rmse>` ``{"epsilon": 1e-08}`` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`selected <policy-selected>`
:Prediction: point RUL
:Datasets and limits: The FD001 example supplies complete and truncated training histories. The sampler uses terminal RUL at most one to identify complete histories, and larger terminal values for input-only reconstruction. Both pools must be nonempty. Keep original labels on the truncated prefix for this routing rule.
:Implementation provenance: rulforge.models.cvae.CVAERUL
:Adaptations: Independent labelled and unlabelled dense Gaussian branches. Reconstruct with MSE plus KL, then copy unlabelled encoder weights. The frozen labelled branch supplies deterministic intermediate features to a GRU trained with RMSE.

Copies the unlabelled encoder and freezes both encoders and decoder while fitting the GRU.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment
   from rulforge.data import load_partitions

   data = load_partitions('FD001')
   windows, targets = data.train
   # Truncate one complete training history, retaining aligned RUL for grouping.
   i = next(i for i, y in enumerate(targets) if len(y) > 3 and y[-1] <= 1)
   windows[i], targets[i] = windows[i][:-3], targets[i][:-3]
   data.train = windows, targets

   run = experiment('cvae:feature-gru-frozen', 'FD001', device='cpu', partitions=data)
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('cvae:feature-gru-frozen', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "decoder_dims": [
         20,
         28
       ],
       "dropout": 0.5,
       "encoder_hidden_dim": 10,
       "feature_dim": 7,
       "latent_dim": 7
     },
     "architectures": {
       "decoder": "cvae_mlp",
       "encoder": "cvae_features",
       "model": "cvae_rul",
       "regressor": "gru"
     },
     "batch_size": 32,
     "beta": 1.0,
     "early_stopping": 1000,
     "epochs": 2000,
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
     "hidden_dim": 50,
     "losses": {
       "pretraining": {
         "hyperparameters": {
           "kl_weight": "$beta"
         },
         "name": "variational_mse"
       },
       "pretraining_validation": {
         "hyperparameters": {
           "kl_weight": "$beta"
         },
         "name": "variational_mse"
       },
       "supervised": {
         "hyperparameters": {
           "epsilon": 1e-08
         },
         "name": "rmse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "pretrain_epochs": 100,
     "pretrain_patience": 10,
     "training": {
       "auxiliary_losses": [
         "pretraining_validation"
       ],
       "builder": "cvae_rul",
       "fine_tuning": "selected",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "cvae",
       "trainer": "reconstruction"
     },
     "weight_decay": 0.0001
   }

.. raw:: html

   </details>

.. _model-cvae:latent-mean-lstm:

cvae:latent-mean-lstm
---------------------

:Scientific source: Exact publication attribution for this local CVAE revision remains open.
:Attribution: unverified scientific attribution
:Historical aliases: ``cvae_corrected``
:Encoder: :ref:`corrected_cvae <encoder-corrected_cvae>`
:Regressor: :ref:`corrected_cvae_lstm <regressor-corrected_cvae_lstm>`
:Decoder: :ref:`corrected_cvae_mlp <decoder-corrected_cvae_mlp>`
:Auxiliary components: ``unlabelled_encoder`` :ref:`corrected_cvae <encoder-corrected_cvae>`
:Protocol: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Representation objective: :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 0.01}``
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 0.01}`` · ``pretraining_validation`` :ref:`variational_mse <loss-variational_mse>` ``{"kl_weight": 0.01}``
:Fine tuning: :ref:`selected <policy-selected>`
:Prediction: point RUL
:Datasets and limits: The FD001 example supplies complete and truncated training histories. The sampler uses terminal RUL at most one to identify complete histories, and larger terminal values for input-only reconstruction. Both pools must be nonempty. Keep original labels on the truncated prefix for this routing rule.
:Implementation provenance: rulforge.models.cvae_corrected.CorrectedCVAERUL
:Adaptations: Independent dense Gaussian branches with revised geometry. Reconstruct with MSE plus KL, copy unlabelled encoder weights, then tune the labelled encoder and LSTM on latent means with MSE.

Copies the unlabelled encoder and jointly tunes the labelled encoder and stacked LSTM readout.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment
   from rulforge.data import load_partitions

   data = load_partitions('FD001')
   windows, targets = data.train
   # Truncate one complete training history, retaining aligned RUL for grouping.
   i = next(i for i, y in enumerate(targets) if len(y) > 3 and y[-1] <= 1)
   windows[i], targets[i] = windows[i][:-3], targets[i][:-3]
   data.train = windows, targets

   run = experiment('cvae:latent-mean-lstm', 'FD001', device='cpu', partitions=data)
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('cvae:latent-mean-lstm', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "decoder_hidden_dim": 20,
       "dropout": 0.5,
       "encoder_hidden_dim": 10,
       "latent_dim": 7,
       "rul_dense_dim": 8,
       "rul_hidden_dim": 32
     },
     "architectures": {
       "decoder": "corrected_cvae_mlp",
       "encoder": "corrected_cvae",
       "model": "corrected_cvae",
       "regressor": "corrected_cvae_lstm"
     },
     "batch_size": 32,
     "early_stopping": 150,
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
     "kl_weight": 0.01,
     "losses": {
       "pretraining": {
         "hyperparameters": {
           "kl_weight": "$kl_weight"
         },
         "name": "variational_mse"
       },
       "pretraining_validation": {
         "hyperparameters": {
           "kl_weight": "$kl_weight"
         },
         "name": "variational_mse"
       },
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "pretrain_epochs": 1,
     "pretrain_patience": 15,
     "scheduler": {
       "factor": 0.5,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [
         "pretraining_validation"
       ],
       "builder": "corrected_cvae",
       "fine_tuning": "selected",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "cvae",
       "scheduler": "plateau",
       "trainer": "reconstruction"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
