Stacked LSTM with MLP regressor
===============================

See the :doc:`public model comparison <../models>`.

:Family: ``stacked-lstm-mlp``
:Default variant: ``default``
:Selectors: :ref:`stacked-lstm-mlp <model-stacked-lstm-mlp>`

.. _model-stacked-lstm-mlp:

stacked-lstm-mlp
----------------

:Scientific source: A specific model publication is unassigned.
:Attribution: baseline
:Historical aliases: ``lstm``
:Encoder: :ref:`stacked_lstm <encoder-stacked_lstm>`
:Regressor: :ref:`recurrent_mlp <regressor-recurrent_mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.lstm.RecurrentRUL
:Adaptations: The stacked recurrent vector encoder and point MLP use complete-run normalization.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('stacked-lstm-mlp', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('stacked-lstm-mlp', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dense_size1": 32,
       "dense_size2": 16,
       "dropout": 0.2,
       "hidden_size1": 32,
       "hidden_size2": 64
     },
     "architectures": {
       "encoder": "stacked_lstm",
       "model": "recurrent_rul",
       "regressor": "recurrent_mlp"
     },
     "batch_size": 32,
     "early_stopping": 50,
     "epochs": 500,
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
       "supervised": {
         "name": "mse"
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
       "builder": "recurrent_rul",
       "fine_tuning": "joint",
       "objective": "point",
       "optimization": "standard",
       "sampling": "lstm",
       "scheduler": "plateau",
       "skip_singletons": true,
       "trainer": "supervised"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
