Convolutional RBM pretraining
=============================

See the :doc:`public model comparison <../models>`.

:Family: ``rbm``
:Default variant: ``default``
:Selectors: :ref:`rbm <model-rbm>`

.. _model-rbm:

rbm
---

:Scientific source: A specific model publication is unassigned.
:Attribution: experimental implementation
:Encoder: :ref:`convolutional <encoder-convolutional>`
:Regressor: :ref:`convolutional_mlp <regressor-convolutional_mlp>`
:Decoder: —
:Auxiliary components: ``pretrainer`` ``convolutional_rbm``
:Protocol: :ref:`contrastive_divergence <protocol-contrastive_divergence>`
:Representation objective: :ref:`rbm_contrastive_divergence <loss-rbm_contrastive_divergence>`
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`rbm_contrastive_divergence <loss-rbm_contrastive_divergence>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.cnn.CNNRUL
:Adaptations: Contrastive divergence supplies the first CNN convolution weights and hidden biases.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('rbm', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('rbm', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architectures": {
       "encoder": "convolutional",
       "model": "cnn_baseline",
       "pretrainer": "convolutional_rbm",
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
         "name": "rbm_contrastive_divergence"
       },
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.0001,
     "max_grad_norm": 1.0,
     "num_layers": 6,
     "pretrain_epochs": 20,
     "pretrain_lr": 0.0001,
     "pretrain_weight_decay": 0.0001,
     "scheduler": {
       "factor": 0.5,
       "min_lr": 1e-05,
       "patience": 10
     },
     "training": {
       "auxiliary_losses": [],
       "builder": "rbm",
       "fine_tuning": "joint",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "rbm",
       "trainer": "generative"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
