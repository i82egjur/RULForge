FC_STGNN
========

See the :doc:`public model comparison <../models>`.

:Family: ``FC_STGNN``
:Default variant: ``default``
:Selectors: :ref:`FC_STGNN <model-FC_STGNN>`

.. _model-FC_STGNN:

FC_STGNN
--------

:Scientific source: `Wang et al. (2024), Fully-Connected Spatial-Temporal Graph for Multivariate Time-Series Data <https://arxiv.org/abs/2309.05305>`__
:Attribution: preprint-associated adaptation
:Encoder: :ref:`FC_STGNN <impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN>` (integrated)
:Regressor: :ref:`dense_column <regressor-dense_column>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`graph_regression <protocol-graph_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: The FD001 preset uses 50-step graph windows. Prior local smoke runs also cover FEMTO1 with bearing feature extraction. Supplied data must meet the backbone’s node, patch and window constraints.
:Implementation provenance: :ref:`rulforge.architectures.graph.fc_stgnn.FCSTGNN <impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN>`
:Adaptations: Preset configures graph geometry, optimization and dataset-specific feature processing through the shared graph adapter.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('FC_STGNN', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('FC_STGNN', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "decay": 0.7,
       "encoder_conv_kernel": 2,
       "encoder_dropout": 0.0,
       "encoder_hidden_dim": 8,
       "encoder_out_dim": 32,
       "encoder_time_out": 27,
       "hidden_dim": 8,
       "max_positions": 5000,
       "moving_window": [
         2,
         2
       ],
       "num_node": 15,
       "num_patch": 2,
       "num_sequential": 6,
       "num_windows": 2,
       "patch_size": 25,
       "pooling_choice": "mean",
       "positional_dropout": 0.1,
       "stride": [
         1,
         2
       ]
     },
     "architectures": {
       "model": "FC_STGNN",
       "regressor": "dense_column"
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
       "graph_contract": "FC_STGNN",
       "objective": "graph",
       "optimization": "standard",
       "sampling": "graph",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
