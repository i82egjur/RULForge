Censored adversarial RUL (SRGAN)
================================

See the :doc:`public model comparison <../models>`.

:Family: ``gan``
:Default variant: ``default``
:Selectors: :ref:`gan <model-gan>`

.. _model-gan:

gan
---

:Scientific source: `A semi-supervised GAN method for RUL prediction using failure and suspension histories <https://doi.org/10.1016/j.ymssp.2021.108657>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`stacked_lstm <encoder-stacked_lstm>`
:Regressor: :ref:`sigmoid_linear <regressor-sigmoid_linear>`
:Decoder: :ref:`conditional_generator <decoder-conditional_generator>`
:Auxiliary components: ``discriminator`` :ref:`discriminator <auxiliary-discriminator>`, ``evidential_regressor`` :ref:`evidential <regressor-evidential>`
:Protocol: :ref:`adversarial_censoring <protocol-adversarial_censoring>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``evidential`` :ref:`evidential_nll <loss-evidential_nll>` ``{"regularization": 1.0}`` · ``censored`` :ref:`gan_censored <loss-gan_censored>` ``{"censor_weight": 1.0, "failure_weight": 1.0, "generated_weight": 0.0, "matching_weight": 0.0}`` · ``generator`` :ref:`mse <loss-mse>` ``{"reduction": "sum"}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Censor-aware training requires usable observed neighbours for censored histories; generator use follows the preset.
:Implementation provenance: rulforge.models.gan.SRGANRUL
:Adaptations: Uses the local labelled/censored batch and neighbour-matching pipeline, with an optional generator.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('gan', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('gan', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "architecture": "SRGAN-S",
       "channels_first": true,
       "dataset": "cmapss",
       "dropout": 0.0,
       "evidential": false,
       "generator_hidden_sizes": [
         200,
         100
       ],
       "hidden_sizes": [
         30,
         10
       ],
       "noise_dim": 200
     },
     "architectures": {
       "decoder": "conditional_generator",
       "discriminator": "discriminator",
       "encoder": "stacked_lstm",
       "evidential_regressor": "evidential",
       "model": "gan",
       "regressor": "sigmoid_linear"
     },
     "batch_size": 128,
     "early_stopping": 20,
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
     "losses": {
       "censored": {
         "hyperparameters": {
           "censor_weight": "$objective.lambda_st",
           "failure_weight": "$objective.lambda_ft",
           "generated_weight": "$objective.lambda_generated",
           "matching_weight": "$objective.lambda_matching"
         },
         "name": "gan_censored"
       },
       "evidential": {
         "hyperparameters": {
           "regularization": "$objective.evidential_regularization"
         },
         "name": "evidential_nll"
       },
       "generator": {
         "hyperparameters": {
           "reduction": "sum"
         },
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
     "objective": {
       "evidential_regularization": 1.0,
       "grad_clip": 1.0,
       "lambda_ft": 1.0,
       "lambda_generated": 0.0,
       "lambda_matching": 0.0,
       "lambda_neighbor": 0.0,
       "lambda_st": 1.0
     },
     "preprocessing": {
       "k_neighbors": 5
     },
     "scheduler": {
       "factor": 0.25,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [
         "evidential",
         "generator"
       ],
       "builder": "gan",
       "fine_tuning": "joint",
       "optimization": "alternating",
       "prediction": "gan",
       "representation_loss": "censored",
       "sampling": "gan",
       "trainer": "adversarial",
       "validation_loader": "first"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
