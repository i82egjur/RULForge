GCU-Transformer
===============

See the :doc:`public model comparison <../models>`.

:Family: ``gcu-transformer``
:Default variant: ``default``
:Selectors: :ref:`gcu-transformer <model-gcu-transformer>`

.. _model-gcu-transformer:

gcu-transformer
---------------

:Scientific source: GCU_Transformer is the implementation name. The exact source paper is unresolved.
:Attribution: unverified scientific attribution
:Historical aliases: ``transformer``
:Encoder: :ref:`gated_transformer <encoder-gated_transformer>`
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.transformer.GCU_Transformer
:Adaptations: Uses GCU_Transformer with gated time and sensor streams and a point head.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('gcu-transformer', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('gcu-transformer', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "depth": 2,
       "dropout": 0.1,
       "embed_dim": 128,
       "gating_kernel": 3,
       "head_hidden": 50,
       "head_output": 10,
       "max_positions": 1024,
       "num_heads": 4,
       "patch_size": 64
     },
     "architectures": {
       "encoder": "gated_transformer",
       "model": "gated_transformer",
       "regressor": "linear"
     },
     "batch_size": 32,
     "early_stopping": 200,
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
     "losses": {
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "scheduler": {
       "gamma": 0.5,
       "step_size": 100
     },
     "training": {
       "builder": "gated_transformer",
       "fine_tuning": "joint",
       "objective": "point",
       "optimization": "standard",
       "sampling": "lstm",
       "scheduler": "step",
       "trainer": "supervised",
       "validation": "batch_mean"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
