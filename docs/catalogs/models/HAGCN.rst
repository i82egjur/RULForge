HAGCN
=====

See the :doc:`public model comparison <../models>`.

:Family: ``HAGCN``
:Default variant: ``default``
:Selectors: :ref:`HAGCN <model-HAGCN>`

.. _model-HAGCN:

HAGCN
-----

:Scientific source: `Li et al. (2021), Hierarchical attention graph convolutional network to fuse multi-sensor signals for remaining useful life prediction <https://doi.org/10.1016/j.ress.2021.107878>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`HAGCN <impl-rulforge.architectures.graph.hagcn.HAGCN>` (integrated)
:Regressor: :ref:`dense_column <regressor-dense_column>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`graph_regression <protocol-graph_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`mse <loss-mse>` · ``regularization`` :ref:`kl_div <loss-kl_div>` ``{"reduction": "batchmean"}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: The FD001 preset uses 50-step graph windows. Prior local smoke runs also cover FEMTO1 with bearing feature extraction. Supplied data must meet the backbone’s node, patch and window constraints.
:Implementation provenance: :ref:`rulforge.architectures.graph.hagcn.HAGCN <impl-rulforge.architectures.graph.hagcn.HAGCN>`
:Adaptations: Preset configures graph geometry, optimization and dataset-specific feature processing through the shared graph adapter.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('HAGCN', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('HAGCN', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dropout": 0.2,
       "encoder_hidden_dim": 60,
       "hidden_dim": 64,
       "num_patch": 5,
       "output_dim": 32,
       "patch_size": 10,
       "pool_nodes": [
         10,
         5,
         1
       ]
     },
     "architectures": {
       "model": "HAGCN",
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
       "alpha": 100,
       "num_epochs": 81,
       "weight_decay": 0.0001
     },
     "losses": {
       "regularization": {
         "hyperparameters": {
           "reduction": "batchmean"
         },
         "name": "kl_div"
       },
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
       "graph_contract": "HAGCN",
       "objective": "graph",
       "optimization": "standard",
       "sampling": "graph",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
