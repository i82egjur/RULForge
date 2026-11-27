SAM-SVAE
========

See the :doc:`public model comparison <../models>`.

:Family: ``sam_svae``
:Default variant: ``default``
:Selectors: :ref:`sam_svae <model-sam_svae>`

.. _model-sam_svae:

sam_svae
--------

:Scientific source: An exact source-to-publication mapping for this sequential implementation remains open.
:Attribution: unverified scientific attribution
:Encoder: :ref:`sam_bigru <encoder-sam_bigru>`
:Regressor: :ref:`gaussian_mlp <regressor-gaussian_mlp>`
:Decoder: :ref:`gaussian_mlp <decoder-gaussian_mlp>`
:Auxiliary components: ``label_encoder`` :ref:`sam_bigru <encoder-sam_bigru>`, ``prior`` :ref:`gaussian_latent_mlp <auxiliary-gaussian_latent_mlp>`, ``posterior`` :ref:`gaussian_latent_mlp <auxiliary-gaussian_latent_mlp>`
:Protocol: :ref:`sequential_variational <protocol-sequential_variational>`
:Representation objective: :ref:`sequential_elbo <loss-sequential_elbo>` in the joint stage.
:Regression objective: :ref:`sequential_elbo <loss-sequential_elbo>`
:Configured loss slots: ``supervised`` :ref:`sequential_elbo <loss-sequential_elbo>` · ``auxiliary`` :ref:`sequential_elbo <loss-sequential_elbo>` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian RUL at the terminal sequence step
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.sam_svae.SAMSVAE
:Adaptations: Uses separate sensor and label recurrent encoders with a local censored auxiliary-stream sampler.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('sam_svae', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('sam_svae', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "hidden_dim": 128,
       "latent_dim": 16
     },
     "architectures": {
       "decoder": "gaussian_mlp",
       "encoder": "sam_bigru",
       "label_encoder": "sam_bigru",
       "model": "sequential_vae",
       "posterior": "gaussian_latent_mlp",
       "prior": "gaussian_latent_mlp",
       "regressor": "gaussian_mlp"
     },
     "batch_size": 32,
     "early_stopping": 20,
     "epochs": 200,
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
     "lambda_u": 1.0,
     "losses": {
       "auxiliary": {
         "name": "sequential_elbo"
       },
       "supervised": {
         "name": "sequential_elbo"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "max_grad_norm": 1.0,
     "preprocessing": {
       "label_prop": 1.0,
       "seed": 42
     },
     "scheduler": {
       "factor": 0.5,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "auxiliary_losses": [],
       "builder": "sequential_vae",
       "fine_tuning": "joint",
       "optimization": "standard",
       "prediction": "sam_svae",
       "representation_loss": "auxiliary",
       "sampling": "sam_svae",
       "scheduler": "plateau",
       "trainer": "reconstruction"
     },
     "weight_decay": 1e-07
   }

.. raw:: html

   </details>
