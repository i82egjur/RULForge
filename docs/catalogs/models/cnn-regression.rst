Deterministic CNN regressor
===========================

See the :doc:`public model comparison <../models>`.

:Family: ``cnn-regression``
:Default variant: ``default``
:Selectors: :ref:`cnn-regression <model-cnn-regression>`

.. _model-cnn-regression:

cnn-regression
--------------

:Scientific source: A specific model publication is unassigned.
:Attribution: baseline
:Historical aliases: ``vae``
:Encoder: :ref:`convolutional <encoder-convolutional>`
:Regressor: :ref:`convolutional_mlp <regressor-convolutional_mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`norm_rmse <loss-norm_rmse>`
:Configured loss slots: ``supervised`` :ref:`norm_rmse <loss-norm_rmse>` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.cnn.CNNRUL
:Adaptations: The historical configuration fits a deterministic CNN with normalized embeddings and norm-based RMSE.

Optimizes the CNN encoder and regression head.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('cnn-regression', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('cnn-regression', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architectures": {
       "encoder": "convolutional",
       "model": "cnn_baseline",
       "regressor": "convolutional_mlp"
     },
     "base_filters": 64,
     "batch_size": 32,
     "dropout": 0.1,
     "early_stopping": 20,
     "encoder": "cnn",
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
     "kernel_size": 3,
     "latent_dim": 32,
     "losses": {
       "supervised": {
         "name": "norm_rmse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.0007821559353410307,
     "num_layers": 4,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "training": {
       "builder": "cnn_baseline",
       "fine_tuning": "joint",
       "objective": "cnn_rul",
       "optimization": "standard",
       "sampling": "lstm",
       "trainer": "supervised"
     }
   }

.. raw:: html

   </details>
