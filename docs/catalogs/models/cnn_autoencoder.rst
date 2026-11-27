CNN reconstruction pretraining
==============================

See the :doc:`public model comparison <../models>`.

:Family: ``cnn_autoencoder``
:Default variant: ``default``
:Selectors: :ref:`cnn_autoencoder <model-cnn_autoencoder>`

.. _model-cnn_autoencoder:

cnn_autoencoder
---------------

:Scientific source: A specific model publication is unassigned.
:Attribution: local variant
:Encoder: :ref:`convolutional <encoder-convolutional>`
:Regressor: :ref:`convolutional_mlp <regressor-convolutional_mlp>`
:Decoder: :ref:`convolutional <decoder-convolutional>`
:Auxiliary components: ``pretrainer`` ``cnn_autoencoder``
:Protocol: :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
:Representation objective: :ref:`mse <loss-mse>`
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`mse <loss-mse>` · ``domain`` :ref:`bce_logits <loss-bce_logits>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.cnn.CNNRUL
:Adaptations: Paired CNN reconstruction before supervised CNN RUL, with optional domain discrimination.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('cnn_autoencoder', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('cnn_autoencoder', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architectures": {
       "decoder": "convolutional",
       "encoder": "convolutional",
       "model": "cnn_baseline",
       "pretrainer": "cnn_autoencoder",
       "regressor": "convolutional_mlp"
     },
     "base_filters": 64,
     "batch_size": 32,
     "domain_tradeoff": 0.0,
     "dropout": 0.1,
     "early_stopping": 100,
     "encoder": "cnn",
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
     "kernel_size": 3,
     "latent_dim": 32,
     "losses": {
       "domain": {
         "name": "bce_logits"
       },
       "pretraining": {
         "name": "mse"
       },
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "max_grad_norm": 1.0,
     "num_layers": 4,
     "pretrain_epochs": 20,
     "pretrain_lr": 0.0001,
     "pretrain_weight_decay": 0.0001,
     "scheduler": {
       "factor": 0.5,
       "min_lr": 1e-05,
       "patience": 10
     },
     "training": {
       "auxiliary_losses": [
         "domain"
       ],
       "builder": "cnn_autoencoder",
       "fine_tuning": "joint",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "rbm",
       "trainer": "reconstruction"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
