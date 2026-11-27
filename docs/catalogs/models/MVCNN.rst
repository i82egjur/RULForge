MVCNN
=====

See the :doc:`public model comparison <../models>`.

:Family: ``MVCNN``
:Default variant: ``default``
:Selectors: :ref:`MVCNN <model-MVCNN>`

.. _model-MVCNN:

MVCNN
-----

:Scientific source: `Li, Ding and Sun (2018), as cited by CeRULEo <https://doi.org/10.1016/j.ress.2017.11.021>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`multiview_cnn <encoder-multiview_cnn>`
:Regressor: :ref:`mlp <regressor-mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mae <loss-mae>`
:Configured loss slots: ``supervised`` :ref:`mae <loss-mae>` · ``validation`` :ref:`mae <loss-mae>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 and FEMTO1 have prior local smoke coverage. Training uses complete labelled runs and geometry must fit the configured convolutions, pool or recurrent stack.
:Implementation provenance: rulforge.models.ceruleo.MVCNN. :ref:`Native PyTorch port and MIT notice <reference-ceruleo>`
:Adaptations: Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('MVCNN', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('MVCNN', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dropout": 0.1
     },
     "architectures": {
       "encoder": {
         "hyperparameters": {
           "view_kernels": [
             2,
             3,
             5
           ]
         },
         "name": "multiview_cnn"
       },
       "model": "MVCNN",
       "regressor": {
         "hyperparameters": {
           "activation": "relu",
           "glorot_init": true,
           "hidden_dims": [
             100,
             100
           ]
         },
         "name": "mlp"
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
       "sampling": "lstm",
       "trainer": "supervised",
       "validation": "objective"
     }
   }

.. raw:: html

   </details>
