Siamese convolutional RUL
=========================

See the :doc:`public model comparison <../models>`.

:Family: ``siamese``
:Default variant: ``default``
:Selectors: :ref:`siamese <model-siamese>`

.. _model-siamese:

siamese
-------

:Scientific source: No specific published training recipe has been established for the paired convolutional model.
:Attribution: unverified scientific attribution
:Encoder: :ref:`pooled_conv <encoder-pooled_conv>`
:Regressor: :ref:`siamese_mlp <regressor-siamese_mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`paired_regression <protocol-paired_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`siamese_mae <loss-siamese_mae>` ``{"weight": 0.5}``
:Configured loss slots: ``supervised`` :ref:`siamese_mae <loss-siamese_mae>` ``{"weight": 0.5}`` · ``validation`` :ref:`siamese_mae <loss-siamese_mae>` ``{"weight": 0.5}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.siamese.SiameseNetwork
:Adaptations: Uses a shared pooled convolutional representation with an auxiliary loss on paired RUL gaps.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('siamese', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('siamese', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "dropout": 0.2,
       "embed_dim": 128,
       "hidden_dim": 128,
       "kernel_size": 5
     },
     "architectures": {
       "encoder": "pooled_conv",
       "model": "siamese",
       "regressor": "siamese_mlp"
     },
     "batch_size": 32,
     "early_stopping": 200,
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
     "lambda_pen": 0.5,
     "losses": {
       "supervised": {
         "hyperparameters": {
           "weight": "$lambda_pen"
         },
         "name": "siamese_mae"
       },
       "validation": {
         "hyperparameters": {
           "weight": "$lambda_pen"
         },
         "name": "siamese_mae"
       }
     },
     "lr": 0.001,
     "max_grad_norm": 1.0,
     "preprocessing": {
       "seed": 40
     },
     "scheduler": {
       "factor": 0.25,
       "min_lr": 1e-05,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [],
       "builder": "siamese",
       "fine_tuning": "joint",
       "initial_torch_seed": 42,
       "optimization": "standard",
       "prediction": "siamese",
       "representation_loss": "supervised",
       "sampling": "siamese",
       "scheduler": "plateau",
       "trainer": "relational"
     }
   }

.. raw:: html

   </details>
