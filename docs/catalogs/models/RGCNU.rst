RGCNU
=====

See the :doc:`public model comparison <../models>`.

:Family: ``RGCNU``
:Default variant: ``default``
:Selectors: :ref:`RGCNU <model-RGCNU>`

.. _model-RGCNU:

RGCNU
-----

:Scientific source: `Zhu et al. (2023), RGCNU: Recurrent Graph Convolutional Network With Uncertainty Estimation for Remaining Useful Life Prediction <https://doi.org/10.1109/JAS.2023.123369>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`RGCNU <impl-rulforge.architectures.graph.rgcnu.RGCNU>` (integrated)
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: —
:Auxiliary components: ``scale_regressor`` :ref:`linear <regressor-linear>`
:Protocol: :ref:`graph_regression <protocol-graph_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: The FD001 preset uses 50-step graph windows. Prior local smoke runs also cover FEMTO1 with bearing feature extraction. Supplied data must meet the backbone’s node, patch and window constraints. The active preset evaluates point predictions.
:Implementation provenance: :ref:`rulforge.architectures.graph.rgcnu.RGCNU <impl-rulforge.architectures.graph.rgcnu.RGCNU>`
:Adaptations: Retains an internal dispersion branch. The active benchmark fit and evaluation use point MSE and point forecasts.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('RGCNU', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('RGCNU', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "alpha": 1,
       "dropout": 0.5,
       "encoder_hidden_dim": 32,
       "hidden_dim": 32,
       "kernel_size": 3,
       "num_nodes": 14,
       "time_length": 50
     },
     "architectures": {
       "model": "RGCNU",
       "regressor": "linear",
       "scale_regressor": "linear"
     },
     "batch_size": 32,
     "early_stopping": 50,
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
     "graph_batch_size": 100,
     "graph_seed": 0,
     "graph_training": {
       "lambda": 0.1,
       "num_epochs": 81,
       "weight_decay": 0.0001
     },
     "losses": {
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "mse"
       }
     },
     "lr": 0.001,
     "training": {
       "builder": "graph",
       "fine_tuning": "joint",
       "graph_contract": "RGCNU",
       "objective": "graph",
       "optimization": "standard",
       "sampling": "graph",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
