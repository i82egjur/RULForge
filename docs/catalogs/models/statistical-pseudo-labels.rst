Statistical pseudo-label distillation
=====================================

See the :doc:`public model comparison <../models>`.

:Family: ``statistical-pseudo-labels``
:Default variant: ``default``
:Selectors: :ref:`statistical-pseudo-labels <model-statistical-pseudo-labels>`

.. _model-statistical-pseudo-labels:

statistical-pseudo-labels
-------------------------

:Scientific source: A specific model publication is unassigned.
:Attribution: local variant
:Encoder: :ref:`last_state_lstm <encoder-last_state_lstm>`
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: —
:Auxiliary components: ``teacher`` ``teacher``, ``student`` ``student``, ``teacher_encoder`` :ref:`last_state_lstm <encoder-last_state_lstm>`, ``teacher_regressor`` :ref:`dense_column <regressor-dense_column>`
:Protocol: :ref:`supervised_distillation <protocol-supervised_distillation>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``teacher`` :ref:`mse <loss-mse>` · ``supervised`` :ref:`mse <loss-mse>` · ``distillation`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.pseudo_labels.StudentModel
:Adaptations: Local teacher/student distillation fits the student to observed RUL and teacher outputs.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('statistical-pseudo-labels', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('statistical-pseudo-labels', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "alpha": 0.5,
     "architecture": {
       "student": {
         "hidden_dim": 32,
         "num_layers": 2
       },
       "teacher": {
         "dense_dim": 32,
         "hidden_dim": 64,
         "num_layers": 4
       }
     },
     "architectures": {
       "encoder": "last_state_lstm",
       "regressor": "linear",
       "student": "student",
       "teacher": "teacher",
       "teacher_encoder": "last_state_lstm",
       "teacher_regressor": "dense_column"
     },
     "batch_size": 32,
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
       "distillation": {
         "name": "mse"
       },
       "supervised": {
         "name": "mse"
       },
       "teacher": {
         "name": "mse"
       }
     },
     "lr": 0.0001,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "teacher_epochs": 10,
     "teacher_lr": 0.001,
     "training": {
       "builder": "distillation",
       "fine_tuning": "joint",
       "objective": "distillation",
       "optimization": "standard",
       "sampling": "lstm",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
