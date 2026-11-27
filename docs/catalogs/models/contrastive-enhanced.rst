Anchor and pair refinement
==========================

See the :doc:`public model comparison <../models>`.

:Family: ``contrastive-enhanced``
:Default variant: ``default``
:Selectors: :ref:`contrastive-enhanced <model-contrastive-enhanced>`

.. _model-contrastive-enhanced:

contrastive-enhanced
--------------------

:Scientific source: A specific model publication is unassigned.
:Attribution: local variant
:Encoder: :ref:`stacked_lstm <encoder-stacked_lstm>`
:Regressor: :ref:`recurrent_mlp <regressor-recurrent_mlp>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`
:Representation objective: :ref:`mse <loss-mse>`
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`mse <loss-mse>` · ``pretraining_validation`` :ref:`rmse <loss-rmse>` · ``fisher`` :ref:`mse <loss-mse>` ``{"reduction": "sum"}`` · ``pair`` :ref:`smooth_l1 <loss-smooth_l1>` ``{"beta": 0.07544483960658377}`` · ``regularization`` :ref:`ewc <loss-ewc>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.models.lstm.RecurrentRUL
:Adaptations: Local anchor regression followed by paired refinement with EWC.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('contrastive-enhanced', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('contrastive-enhanced', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "alpha_A": 39.204837121196036,
     "alpha_E": 10.0,
     "architectures": {
       "encoder": "stacked_lstm",
       "model": "recurrent_rul",
       "regressor": {
         "hyperparameters": {
           "sigmoid": true
         },
         "name": "recurrent_mlp"
       }
     },
     "batch_size": 128,
     "beta_huber": 0.07544483960658377,
     "d1": 48,
     "d2": 32,
     "dropout": 0.15916945091004642,
     "early_stopping": 100,
     "epochs": 400,
     "evaluation": {
       "metrics": null,
       "parameters": {}
     },
     "evaluation_batch_size": 64,
     "ewc_clip": [
       0.1,
       2000.0
     ],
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
     "h1": 48,
     "h2": 64,
     "losses": {
       "fisher": {
         "hyperparameters": {
           "reduction": "sum"
         },
         "name": "mse"
       },
       "pair": {
         "hyperparameters": {
           "beta": "$beta_huber"
         },
         "name": "smooth_l1"
       },
       "pretraining": {
         "name": "mse"
       },
       "pretraining_validation": {
         "name": "rmse"
       },
       "regularization": {
         "name": "ewc"
       },
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.0012730055821159243,
     "max_grad_norm": 1.0,
     "pretrain_epochs": 400,
     "pretrain_patience": 400,
     "regression_lr": 0.001,
     "target_ratio": 0.325181070197332,
     "training": {
       "auxiliary_losses": [
         "pretraining",
         "pretraining_validation",
         "fisher",
         "regularization"
       ],
       "builder": "contrastive_anchor",
       "fine_tuning": "joint",
       "optimization": "standard",
       "representation_loss": "pair",
       "sampling": "contrastive_enhanced",
       "trainer": "relational",
       "validation_loader": "first"
     }
   }

.. raw:: html

   </details>
