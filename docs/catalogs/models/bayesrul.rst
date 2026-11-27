BayesRUL
========

See the :doc:`public model comparison <../models>`.

:Family: ``bayesrul``
:Default variant: ``heteroscedastic``
:Selectors: :ref:`bayesrul:heteroscedastic <model-bayesrul:heteroscedastic>`, :ref:`bayesrul:mc-dropout <model-bayesrul:mc-dropout>`, :ref:`bayesrul:deep-ensemble <model-bayesrul:deep-ensemble>`, :ref:`bayesrul:local-reparameterization <model-bayesrul:local-reparameterization>`, :ref:`bayesrul:flipout <model-bayesrul:flipout>`, :ref:`bayesrul:radial <model-bayesrul:radial>`

.. _model-bayesrul:heteroscedastic:

bayesrul:heteroscedastic
------------------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_hnn``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: single Gaussian RUL
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:heteroscedastic', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:heteroscedastic', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.0
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 250,
     "bayesrul": {
       "clip_kind": "norm",
       "method": "hnn",
       "posterior": {
         "initial_scale": 1.0,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 0,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 1.0,
         "radial_kl": "analytic",
         "training_draws": 1
       },
       "seed": 12345
     },
     "early_stopping": 50,
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 1,
       "predictive_samples": 0,
       "variance_convention": "population"
     },
     "losses": {
       "supervised": {
         "hyperparameters": {
           "full": false,
           "min_scale": 0.001
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.001574,
     "max_grad_norm": null,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.9,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.001
   }

.. raw:: html

   </details>

.. _model-bayesrul:mc-dropout:

bayesrul:mc-dropout
-------------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_mcd``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture RUL with uncertainty decomposition
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:mc-dropout', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:mc-dropout', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.241437
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 100,
     "bayesrul": {
       "clip_kind": "norm",
       "method": "mcd",
       "posterior": {
         "initial_scale": 1.0,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 0,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 1.0,
         "radial_kl": "analytic",
         "training_draws": 1
       },
       "seed": 12345
     },
     "early_stopping": 50,
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 100,
       "predictive_samples": 0,
       "variance_convention": "sample"
     },
     "losses": {
       "supervised": {
         "hyperparameters": {
           "full": false,
           "min_scale": 0.001
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.000772,
     "max_grad_norm": null,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.9,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.001
   }

.. raw:: html

   </details>

.. _model-bayesrul:deep-ensemble:

bayesrul:deep-ensemble
----------------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_de``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": false, "min_scale": 0.001}``
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture RUL with uncertainty decomposition
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.DeepEnsemble of rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:deep-ensemble', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:deep-ensemble', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.0
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 250,
     "bayesrul": {
       "clip_kind": "norm",
       "method": "de",
       "posterior": {
         "initial_scale": 1.0,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 0,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 1.0,
         "radial_kl": "analytic",
         "training_draws": 1
       },
       "seed": 12345
     },
     "early_stopping": 50,
     "ensemble": {
       "seed": 12345,
       "size": 5
     },
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 1,
       "predictive_samples": 0,
       "variance_convention": "population"
     },
     "losses": {
       "supervised": {
         "hyperparameters": {
           "full": false,
           "min_scale": 0.001
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.001574,
     "max_grad_norm": null,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.9,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.001
   }

.. raw:: html

   </details>

.. _model-bayesrul:local-reparameterization:

bayesrul:local-reparameterization
---------------------------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_lrt``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: :ref:`mse <loss-mse>` for optional deterministic mean initialization.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}`` · ``elbo`` :ref:`negative_weight_elbo <loss-negative_weight_elbo>` · ``mean_pretraining`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture RUL with uncertainty decomposition
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:local-reparameterization', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:local-reparameterization', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.0
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 100,
     "bayesrul": {
       "clip_kind": "value",
       "method": "lrt",
       "posterior": {
         "initial_scale": 0.001351,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 5,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 0.138793,
         "radial_kl": "analytic",
         "training_draws": 1
       },
       "seed": 12345
     },
     "early_stopping": 20,
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 20,
       "predictive_samples": 0,
       "variance_convention": "sample"
     },
     "losses": {
       "elbo": {
         "name": "negative_weight_elbo"
       },
       "mean_pretraining": {
         "name": "mse"
       },
       "supervised": {
         "hyperparameters": {
           "full": true,
           "min_scale": 0.0
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.000857,
     "max_grad_norm": 15.0,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.95,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.0
   }

.. raw:: html

   </details>

.. _model-bayesrul:flipout:

bayesrul:flipout
----------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_fo``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: :ref:`mse <loss-mse>` for optional deterministic mean initialization.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}`` · ``elbo`` :ref:`negative_weight_elbo <loss-negative_weight_elbo>` · ``mean_pretraining`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture RUL with uncertainty decomposition
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:flipout', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:flipout', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.0
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 100,
     "bayesrul": {
       "clip_kind": "value",
       "method": "fo",
       "posterior": {
         "initial_scale": 0.000214,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 5,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 0.198768,
         "radial_kl": "analytic",
         "training_draws": 2
       },
       "seed": 12345
     },
     "early_stopping": 20,
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 20,
       "predictive_samples": 0,
       "variance_convention": "sample"
     },
     "losses": {
       "elbo": {
         "name": "negative_weight_elbo"
       },
       "mean_pretraining": {
         "name": "mse"
       },
       "supervised": {
         "hyperparameters": {
           "full": true,
           "min_scale": 0.0
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.000948,
     "max_grad_norm": 15.0,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.95,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.0
   }

.. raw:: html

   </details>

.. _model-bayesrul:radial:

bayesrul:radial
---------------

:Scientific source: `Basora et al., A benchmark on uncertainty quantification for deep learning prognostics <https://doi.org/10.1016/j.ress.2024.110513>`__
:Attribution: published methodology adaptation
:Historical aliases: ``bayesrul_rad``
:Encoder: :ref:`bayesrul_inception <encoder-bayesrul_inception>`
:Regressor: :ref:`positive_gaussian <regressor-positive_gaussian>`
:Decoder: —
:Auxiliary components: —
:Protocol: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Representation objective: :ref:`mse <loss-mse>` for optional deterministic mean initialization.
:Regression objective: :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}``
:Configured loss slots: ``supervised`` :ref:`gaussian_nll <loss-gaussian_nll>` ``{"full": true, "min_scale": 0.0}`` · ``elbo`` :ref:`negative_weight_elbo <loss-negative_weight_elbo>` · ``mean_pretraining`` :ref:`mse <loss-mse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: Gaussian mixture RUL with uncertainty decomposition
:Datasets and limits: N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 require compatible geometry and, for Inception, an explicit geometry adaptation.
:Implementation provenance: rulforge.models.bayesrul.GaussianRUL. :ref:`Independent native PyTorch implementation against the upstream reference <reference-bayesrul>`
:Adaptations: Uses local N-CMAPSS partitions and native predictive distributions. Reference defaults and search spaces are pinned separately in bayesrul_reference.json.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('bayesrul:radial', 'NCMAPSS', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('bayesrul:radial', 'NCMAPSS')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "activation": "relu",
       "bias": true,
       "dropout": 0.0
     },
     "architectures": {
       "encoder": "bayesrul_inception",
       "model": "gaussian_rul",
       "regressor": "positive_gaussian"
     },
     "batch_size": 100,
     "bayesrul": {
       "clip_kind": "value",
       "method": "rad",
       "posterior": {
         "initial_scale": 0.001241,
         "initialize_from_weights": true,
         "normalization": "input_elements",
         "pretrain_epochs": 5,
         "pretrain_lr": 0.001,
         "pretrain_weight_decay": 0.001,
         "prior_loc": 0.0,
         "prior_scale": 0.092516,
         "radial_kl": "analytic",
         "training_draws": 1
       },
       "seed": 12345
     },
     "early_stopping": 20,
     "epochs": 500,
     "evaluation": {
       "metrics": [
         "mae",
         "rmse",
         "nll",
         "bayesrul_nll",
         "crps",
         "picp",
         "mpiw",
         "nmpiw",
         "rmsce",
         "sharpness"
       ],
       "parameters": {
         "calibration_bins": 100,
         "calibration_type": "interval",
         "confidence": 0.95,
         "gaussian_approximation": true
       }
     },
     "evaluation_batch_size": 10000,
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
     "inference": {
       "draws": 20,
       "predictive_samples": 0,
       "variance_convention": "sample"
     },
     "losses": {
       "elbo": {
         "name": "negative_weight_elbo"
       },
       "mean_pretraining": {
         "name": "mse"
       },
       "supervised": {
         "hyperparameters": {
           "full": true,
           "min_scale": 0.0
         },
         "name": "gaussian_nll"
       }
     },
     "lr": 0.000956,
     "max_grad_norm": 15.0,
     "ncmapss_benchmark": {
       "decimation": 10,
       "max_windows_per_unit": 0,
       "split_seed": 0,
       "subsets": [
         1,
         2,
         3,
         4,
         5
       ],
       "validation_fraction": 0.1,
       "window_size": 30,
       "window_step": 10
     },
     "optimizer": {
       "betas": [
         0.95,
         0.999
       ],
       "eps": 1e-08
     },
     "preprocessing": {
       "complete_only": false,
       "exponential_smoothing": false,
       "normalize_rul": false,
       "smoothing_span": 40,
       "step": 1
     },
     "training": {
       "builder": "gaussian_rul",
       "fine_tuning": "joint",
       "objective": "conditional_gaussian",
       "optimization": "standard",
       "prediction": "conditional_gaussian",
       "sampling": "lstm",
       "trainer": "supervised"
     },
     "weight_decay": 0.0
   }

.. raw:: html

   </details>
