Paired CNN self-supervision
===========================

See the :doc:`public model comparison <../models>`.

:Family: ``ssl``
:Default variant: ``default``
:Selectors: :ref:`ssl <model-ssl>`

.. _model-ssl:

ssl
---

:Scientific source: A specific model publication is unassigned.
:Attribution: local variant
:Encoder: :ref:`convolutional <encoder-convolutional>`
:Regressor: :ref:`convolutional_mlp <regressor-convolutional_mlp>`
:Decoder: —
:Auxiliary components: ``pretrainer`` :ref:`pair_encoder <auxiliary-pair_encoder>`
:Protocol: :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`
:Representation objective: :ref:`mse <loss-mse>`
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.cnn.CNNRUL
:Adaptations: Paired feature-distance pretraining shares the downstream CNN encoder.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('ssl', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('ssl', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architectures": {
       "encoder": "convolutional",
       "model": "cnn_baseline",
       "pretrainer": "pair_encoder",
       "regressor": "convolutional_mlp"
     },
     "base_filters": 16,
     "batch_size": 32,
     "domain_tradeoff": 0.0,
     "dropout": 0.2,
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
     "latent_dim": 64,
     "losses": {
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
     "num_layers": 6,
     "pretrain_epochs": 20,
     "pretrain_lr": 0.001,
     "pretrain_weight_decay": 0.0,
     "scheduler": {
       "factor": 0.5,
       "min_lr": 1e-05,
       "patience": 10
     },
     "training": {
       "auxiliary_losses": [],
       "builder": "pair_encoder",
       "fine_tuning": "joint",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "rbm",
       "trainer": "relational"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
