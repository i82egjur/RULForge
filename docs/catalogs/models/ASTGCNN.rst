ASTGCNN
=======

See the :doc:`public model comparison <../models>`.

:Family: ``ASTGCNN``
:Default variant: ``default``
:Selectors: :ref:`ASTGCNN <model-ASTGCNN>`

.. _model-ASTGCNN:

ASTGCNN
-------

:Scientific source: `Zhang et al. (2020), Adaptive Spatio-Temporal Graph Convolutional Neural Network for Remaining Useful Life Estimation <https://doi.org/10.1109/IJCNN48605.2020.9206739>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`ASTGCNN <impl-rulforge.architectures.graph.astgcnn.ASTGCNN>` (integrated)
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`graph_regression <protocol-graph_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: The FD001 preset uses 50-step graph windows. Prior local smoke runs also cover FEMTO1 with bearing feature extraction. Supplied data must meet the backbone’s node, patch and window constraints.
:Implementation provenance: :ref:`rulforge.architectures.graph.astgcnn.ASTGCNN <impl-rulforge.architectures.graph.astgcnn.ASTGCNN>`
:Adaptations: Preset configures graph geometry, optimization and dataset-specific feature processing through the shared graph adapter.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('ASTGCNN', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('ASTGCNN', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "K": 3,
       "encoder_out_dim": 50,
       "num_nodes": 14,
       "output_dim": 64,
       "tcn_kernel": 6,
       "time_length": 50
     },
     "architectures": {
       "model": "ASTGCNN",
       "regressor": "linear"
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
       "graph_contract": "ASTGCNN",
       "objective": "graph",
       "optimization": "standard",
       "sampling": "graph",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
