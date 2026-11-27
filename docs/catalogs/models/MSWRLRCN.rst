MSWRLRCN
========

See the :doc:`public model comparison <../models>`.

:Family: ``MSWRLRCN``
:Default variant: ``default``
:Selectors: :ref:`MSWRLRCN <model-MSWRLRCN>`

.. _model-MSWRLRCN:

MSWRLRCN
--------

:Scientific source: `Chen, Zhang and Zhang (2021) <https://doi.org/10.1016/j.conengprac.2021.104969>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`residual_shrinkage_lstm <encoder-residual_shrinkage_lstm>`
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mae <loss-mae>`
:Configured loss slots: ``supervised`` :ref:`mae <loss-mae>` · ``validation`` :ref:`mae <loss-mae>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 and FEMTO1 have prior local smoke coverage. Training uses complete labelled runs and geometry must fit the configured convolutions, pool or recurrent stack.
:Implementation provenance: rulforge.models.ceruleo.MSWRLRCN. :ref:`Native PyTorch port and MIT notice <reference-ceruleo>`
:Adaptations: Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('MSWRLRCN', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('MSWRLRCN', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {},
     "architectures": {
       "encoder": {
         "hyperparameters": {
           "convolutional_kernels": [
             16,
             32
           ],
           "dense_activation": "relu",
           "dense_dimension": 64,
           "l2": 0.0001,
           "recurrent_width": 20
         },
         "name": "residual_shrinkage_lstm"
       },
       "model": "MSWRLRCN",
       "regressor": {
         "hyperparameters": {
           "activation": "relu",
           "glorot_init": true
         },
         "name": "linear"
       }
     },
     "batch_size": 15,
     "early_stopping": null,
     "epochs": 1,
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
         "name": "mae"
       },
       "validation": {
         "name": "mae"
       }
     },
     "lr": 0.0001,
     "preprocessing": {
       "normalize_rul": false,
       "step": 1
     },
     "training": {
       "builder": "catalog_model",
       "fine_tuning": "joint",
       "objective": "point",
       "optimization": "standard",
       "optimizer": "sgd",
       "regularization": true,
       "sampling": "lstm",
       "trainer": "supervised",
       "validation": "objective"
     }
   }

.. raw:: html

   </details>
