Conditioned Koopman dynamics
============================

See the :doc:`public model comparison <../models>`.

:Family: ``koopman``
:Default variant: ``default``
:Selectors: :ref:`koopman <model-koopman>`

.. _model-koopman:

koopman
-------

:Scientific source: `Deep Koopman Operator-based degradation modelling (2023) <https://arxiv.org/abs/2308.01690>`__
:Attribution: preprint-associated adaptation
:Encoder: :ref:`koopman_lstm <encoder-koopman_lstm>`
:Regressor: Fitted least-squares readout
:Decoder: :ref:`koopman_lstm <decoder-koopman_lstm>`
:Auxiliary components: ``operator`` :ref:`conditioned_koopman <auxiliary-conditioned_koopman>`
:Protocol: :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`
:Representation objective: :ref:`mse <loss-mse>`
:Regression objective: Least-squares readout fitted on labelled reference latents at prediction time.
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`mse <loss-mse>` · ``validation_prediction`` :ref:`mse <loss-mse>` · ``validation_observable`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL from a fitted latent readout
:Datasets and limits: FD001 is the default. Use ordered histories long enough to form the configured rollout horizon and retain labelled readout references.
:Implementation provenance: rulforge.models.koopman.KIDM
:Adaptations: Uses reconstruction for gradient updates, rollout and observable errors for validation, and fits a latent readout.

Uses reconstruction gradients and fits the RUL readout from labelled reference latents.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('koopman', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('koopman', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "control_dim": 200,
       "hidden_dim": 100,
       "obsdim": 50,
       "reg_dropout": 0.1,
       "sigma": 2,
       "subsampling_step": 1
     },
     "architectures": {
       "decoder": "koopman_lstm",
       "encoder": "koopman_lstm",
       "model": "koopman",
       "operator": "conditioned_koopman"
     },
     "batch_size": 32,
     "early_stopping": 50,
     "epochs": 10,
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
         "name": "mse"
       },
       "validation": {
         "name": "mse"
       },
       "validation_observable": {
         "name": "mse"
       },
       "validation_prediction": {
         "name": "mse"
       }
     },
     "lr": 0.001,
     "scheduler": {
       "factor": 0.1,
       "patience": 10
     },
     "training": {
       "auxiliary_losses": [
         "validation_prediction",
         "validation_observable"
       ],
       "builder": "koopman",
       "fine_tuning": "joint",
       "optimization": "standard",
       "prediction": "koopman",
       "representation_loss": "supervised",
       "sampling": "koopman",
       "scheduler": "plateau",
       "trainer": "reconstruction"
     },
     "weight_decay": 0.0001
   }

.. raw:: html

   </details>
