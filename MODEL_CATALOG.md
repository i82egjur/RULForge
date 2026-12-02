# RULForge model catalogue

The 26 public estimators are imported from `rulforge.methods`.
See the [Models documentation](docs/models/index.rst) for fitting, prediction and evaluation.

## [Direct Regression / Deterministic](docs/models/direct_regression/deterministic/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `DirectRegression` | Fit point RUL predictions using a complete network or composable components. | [Details](docs/models/direct_regression/deterministic/DirectRegression.rst) |

## [Direct Regression / Probabilistic](docs/models/direct_regression/probabilistic/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `DeepEnsembleRegression` | Fit separately seeded Gaussian predictors. | [Details](docs/models/direct_regression/probabilistic/DeepEnsembleRegression.rst) |
| `FlipoutRegression` | Fit a Flipout weight posterior and predict Gaussian mixtures. | [Details](docs/models/direct_regression/probabilistic/FlipoutRegression.rst) |
| `HeteroscedasticRegression` | Learn conditional Gaussian location and scale. | [Details](docs/models/direct_regression/probabilistic/HeteroscedasticRegression.rst) |
| `LocalReparameterizationRegression` | Fit a Gaussian weight posterior using local reparameterization. | [Details](docs/models/direct_regression/probabilistic/LocalReparameterizationRegression.rst) |
| `MCDropoutRegression` | Integrate multiple conditional Gaussians sampled with dropout. | [Details](docs/models/direct_regression/probabilistic/MCDropoutRegression.rst) |
| `RVE` | Recurrent variational encoder with empirical predictive RUL draws. | [Details](docs/models/direct_regression/probabilistic/RVE.rst) |
| `RadialVariationalRegression` | Fit a radial weight posterior and integrate sampled conditional forecasts. | [Details](docs/models/direct_regression/probabilistic/RadialVariationalRegression.rst) |

## [Pseudo-Labelling](docs/models/pseudo_label/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `StatisticalPseudoLabels` | Teacher-student distillation using RUL pseudo-labels. | [Details](docs/models/pseudo_label/StatisticalPseudoLabels.rst) |

## [Survival](docs/models/survival/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `CoxPH` | Cox proportional hazards at one common landmark with a Breslow baseline. | [Details](docs/models/survival/CoxPH.rst) |
| `DeepHit` | Single-event PMF and ranking loss with caller-supplied mixing and temperature. | [Details](docs/models/survival/DeepHit.rst) |
| `DiscreteWeibullRUL` | Unit-interval Weibull time-to-event likelihood for integer durations. | [Details](docs/models/survival/DiscreteWeibullRUL.rst) |
| `WeibullRUL` | Continuous Weibull time-to-event likelihood for residual life. | [Details](docs/models/survival/WeibullRUL.rst) |

## [Similarity](docs/models/similarity/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `Similarity` | Predict RUL by matching learned health trajectories. | [Details](docs/models/similarity/Similarity.rst) |

## [Representation Learning / Contrastive and Relational](docs/models/representation_learning/metric_learning/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `CBHRL` | Learn BiLSTM representations with RUL-supervised contrastive regression. | [Details](docs/models/representation_learning/metric_learning/CBHRL.rst) |
| `SSL` | Learn CNN features from within-run time gaps, then regress on observed RUL. | [Details](docs/models/representation_learning/metric_learning/SSL.rst) |
| `Siamese` | Convolutional RUL regression with a paired target-gap objective. | [Details](docs/models/representation_learning/metric_learning/Siamese.rst) |
| `USL` | Fit a labelled LSTM anchor and refine it with temporal pairs and EWC. | [Details](docs/models/representation_learning/metric_learning/USL.rst) |

## [Representation Learning / Reconstruction](docs/models/representation_learning/reconstruction/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `AE` | Reconstruct sensor windows, then train a RUL readout on the encoder. | [Details](docs/models/representation_learning/reconstruction/AE.rst) |
| `CVAE` | Conditional variational representation transfer with a recurrent point readout. | [Details](docs/models/representation_learning/generative/CVAE.rst) |
| `RVAE` | Joint recurrent variational reconstruction and sampled RUL regression. | [Details](docs/models/representation_learning/generative/RVAE.rst) |

## [Representation Learning / Latent Dynamics](docs/models/representation_learning/latent_dynamics/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `KIDM` | Koopman-Inspired Degradation Model with an affine latent RUL readout. | [Details](docs/models/representation_learning/metric_learning/KIDM.rst) |
| `KoopmanVAE` | Recurrent Gaussian encoder with Koopman consistency and sampled RUL regression. | [Details](docs/models/representation_learning/metric_learning/KoopmanVAE.rst) |

## [Representation Learning / Generative](docs/models/representation_learning/generative/index.rst)

| Name | Description | Documentation |
| --- | --- | --- |
| `RBM` | Pretrain a convolutional RBM and transfer its filters to a supervised CNN. | [Details](docs/models/representation_learning/generative/RBM.rst) |
| `SAMSVAE` | Sequential variational model with Gaussian RUL and unlabelled reconstruction. | [Details](docs/models/representation_learning/generative/SAMSVAE.rst) |
| `SRGAN` | Adversarial RUL regression with censor-aware training. | [Details](docs/models/representation_learning/generative/SRGAN.rst) |
