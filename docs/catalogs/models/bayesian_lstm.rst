Bayesian LSTM
=============

See the :doc:`public model comparison <../models>`.

:Family: ``bayesian_lstm``
:Default variant: ``default``
:Selectors: :ref:`bayesian_lstm <model-bayesian_lstm>`

.. _model-bayesian_lstm:

bayesian_lstm
-------------

:Scientific source: `A probabilistic Bayesian recurrent neural network for remaining useful life prognostics considering epistemic and aleatory uncertainties (2021) <https://doi.org/10.1002/stc.2811>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`bayesian_lstm <encoder-bayesian_lstm>`
:Regressor: :ref:`bayesian_mlp <regressor-bayesian_mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`bayesian_gaussian <loss-bayesian_gaussian>` ``{"kl_weight": 1e-06}``
:Configured loss slots: ``supervised`` :ref:`bayesian_gaussian <loss-bayesian_gaussian>` ``{"kl_weight": 1e-06}`` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture from Flipout weight draws
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.architectures.encoders.bayesian_lstm.BayesianRUL
:Adaptations: Uses the local Flipout recurrent implementation and Gaussian readout with weight-KL regularization.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesian_lstm', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesian_lstm', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dense_size1": 32,
       "dense_size2": 16,
       "flipout": {
         "initial_rho": -5.0,
         "prior_std": 1.0
       },
       "hidden_dim": 32,
       "min_std": 0.0001
     },
     "architectures": {
       "encoder": "bayesian_lstm",
       "model": "bayesian_rul",
       "regressor": "bayesian_mlp"
     },
     "batch_size": 32,
     "early_stopping": 25,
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
     "kl_weight": 1e-06,
     "losses": {
       "supervised": {
         "hyperparameters": {
           "kl_weight": "$kl_weight"
         },
         "name": "bayesian_gaussian"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "max_grad_norm": 1.0,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "scheduler": {
       "factor": 0.5,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "builder": "bayesian_rul",
       "fine_tuning": "joint",
       "objective": "bayesian",
       "optimization": "standard",
       "prediction": "bayesian_lstm",
       "sampling": "lstm",
       "scheduler": "plateau",
       "skip_singletons": true,
       "trainer": "supervised"
     },
     "validation_draws": 10,
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
