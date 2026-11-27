MultiTaskRUL
============

See the :doc:`public model comparison <../models>`.

:Family: ``MultiTaskRUL``
:Default variant: ``default``
:Selectors: :ref:`MultiTaskRUL <model-MultiTaskRUL>`

.. _model-MultiTaskRUL:

MultiTaskRUL
------------

:Scientific source: `Aggarwal et al. (2018) <https://arxiv.org/abs/1812.07142>`__
:Attribution: preprint-associated adaptation
:Encoder: :ref:`catalog_lstm <encoder-catalog_lstm>`
:Regressor: :ref:`rul_failure <regressor-rul_failure>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`multitask_supervised <protocol-multitask_supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`rul_failure <loss-rul_failure>` ``{"epsilon": 1e-07, "negative_weight": 1.0, "positive_weight": 2.0}``
:Configured loss slots: ``supervised`` :ref:`rul_failure <loss-rul_failure>` ``{"epsilon": 1e-07, "negative_weight": 1.0, "positive_weight": 2.0}`` · ``validation`` :ref:`rul_failure <loss-rul_failure>` ``{"epsilon": 1e-07, "negative_weight": 1.0, "positive_weight": 2.0}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL and failure-window probabilities
:Datasets and limits: FD001 and FEMTO1 have prior local smoke coverage. Training uses complete labelled runs and geometry must fit the configured convolutions, pool or recurrent stack.
:Implementation provenance: rulforge.models.ceruleo.MultiTaskRUL. :ref:`Native PyTorch port and MIT notice <reference-ceruleo>`
:Adaptations: Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('MultiTaskRUL', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('MultiTaskRUL', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "layers_dense": [
         15
       ],
       "layers_lstm": [
         15,
         15
       ],
       "recurrent_dropout": 0.2
     },
     "architectures": {
       "encoder": {
         "hyperparameters": {
           "dense_activation": "elu",
           "fallback_width": 15
         },
         "name": "catalog_lstm"
       },
       "model": "MultiTaskRUL",
       "regressor": {
         "hyperparameters": {
           "failure_activation": "sigmoid",
           "glorot_init": true,
           "rul_activation": "elu"
         },
         "name": "rul_failure"
       }
     },
     "auxiliary_events": {
       "failure": 0.2
     },
     "batch_size": 32,
     "early_stopping": 4,
     "epochs": 50,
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
         "hyperparameters": {
           "epsilon": 1e-07,
           "negative_weight": 1.0,
           "positive_weight": 2.0
         },
         "name": "rul_failure"
       },
       "validation": {
         "hyperparameters": {
           "epsilon": 1e-07,
           "negative_weight": 1.0,
           "positive_weight": 2.0
         },
         "name": "rul_failure"
       }
     },
     "lr": 0.001,
     "optimizer": {
       "eps": 1e-07
     },
     "preprocessing": {
       "normalize_rul": true,
       "step": 1
     },
     "training": {
       "builder": "catalog_model",
       "fine_tuning": "joint",
       "objective": "multitask",
       "optimization": "standard",
       "optimizer": "adam",
       "prediction": "multitask",
       "sampling": "lstm",
       "trainer": "supervised",
       "validation": "objective"
     }
   }

.. raw:: html

   </details>
