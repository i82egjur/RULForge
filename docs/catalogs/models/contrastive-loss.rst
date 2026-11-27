Contrastive BiLSTM (SupCR)
==========================

See the :doc:`public model comparison <../models>`.

:Family: ``contrastive-loss``
:Default variant: ``default``
:Selectors: :ref:`contrastive-loss <model-contrastive-loss>`

.. _model-contrastive-loss:

contrastive-loss
----------------

:Scientific source: `Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful Life Prediction <https://www.sciencedirect.com/science/article/pii/S0951832024002837>`__
:Attribution: published methodology adaptation
:Encoder: :ref:`bidirectional_lstm <encoder-bidirectional_lstm>`
:Regressor: :ref:`contrastive_mlp <regressor-contrastive_mlp>`
:Decoder: —
:Auxiliary components: ``projection`` :ref:`contrastive_projection <auxiliary-contrastive_projection>`
:Protocol: :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`
:Representation objective: :ref:`supcr <loss-supcr>` ``{"tau": 0.15206535225254367}``
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>` · ``pretraining`` :ref:`supcr <loss-supcr>` ``{"tau": 0.15206535225254367}`` · ``pretraining_validation`` :ref:`supcr <loss-supcr>` ``{"tau": 0.15206535225254367}``
:Fine tuning: :ref:`contrastive_readout <policy-contrastive_readout>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage.
:Implementation provenance: rulforge.architectures.compositions.EncodedRegressor
:Adaptations: Uses local paired-view augmentation, optimizer and staged readout. Exact paper-protocol parity is open.

Reinitializes the readout. The optimizer remains head-only when encoder gradients are later enabled.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('contrastive-loss', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('contrastive-loss', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architectures": {
       "encoder": "bidirectional_lstm",
       "projection": "contrastive_projection",
       "regressor": "contrastive_mlp"
     },
     "batch_size": 32,
     "early_stopping": 200,
     "enc_dropout": 0.226898342313749,
     "enc_hidden_dim": 64,
     "enc_layers": 1,
     "epochs": 4000,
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
       "pretraining": {
         "hyperparameters": {
           "tau": "$tau"
         },
         "name": "supcr"
       },
       "pretraining_validation": {
         "hyperparameters": {
           "tau": "$tau"
         },
         "name": "supcr"
       },
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.0014302750372935547,
     "max_grad_norm": 1.0,
     "pretrain_epochs": 2000,
     "pretrain_patience": 50,
     "proj_dim": 64,
     "proj_mlp_hidden": 32,
     "reg_act": "ReLU",
     "reg_dropout": 0.1075394163139857,
     "reg_hidden_dim": 32,
     "scheduler": {
       "factor": 0.25,
       "min_lr": 0.001,
       "patience": 5
     },
     "tau": 0.15206535225254367,
     "training": {
       "auxiliary_losses": [
         "pretraining_validation"
       ],
       "builder": "contrastive_views",
       "fine_tuning": "contrastive_readout",
       "optimization": "standard",
       "representation_loss": "pretraining",
       "sampling": "contrastive_loss",
       "scheduler": "plateau",
       "trainer": "relational",
       "validation_loader": "first"
     },
     "unfreeze_epoch": 300
   }

.. raw:: html

   </details>
