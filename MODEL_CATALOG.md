# RULForge model catalog

The 40 estimators below are exported by `rulforge.models`. Instantiate a class directly, then call `fit` and `predict`.

## Adversarial

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `SRGAN` | Fits an RUL readout while constraining predictions on censored trajectories using their observation times. | [Details](docs/catalogs/models/gan.rst) |

## Bayesian

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `BayesianLSTM` | Uses a Gaussian approximate posterior over recurrent and readout weights. | [Details](docs/catalogs/models/bayesian_lstm.rst) |
| `BayesRUL` | Provides six uncertainty variants with a common conditional Gaussian output. | [Details](docs/catalogs/models/bayesrul.rst) |

## Contrastive

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `USL` | Starts by fitting a point predictor on labelled anchors. | [Details](docs/catalogs/models/contrastive_enhanced.rst) |
| `CBHRL` | Learns an embedding whose neighbourhood ordering reflects differences in observed RUL. | [Details](docs/catalogs/models/contrastive_loss.rst) |
| `Siamese` | Uses weight sharing for pairs of sensor windows. | [Details](docs/catalogs/models/siamese.rst) |
| `SSL` | Uses within-trajectory time gaps as pretraining targets for distances between embeddings. | [Details](docs/catalogs/models/ssl.rst) |

## Direct regression

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `ASTGCNN` | Learns a graph from gated sensor traces for each window. | [Details](docs/catalogs/models/ASTGCNN.rst) |
| `CNLSTM` | Combines short-range temporal convolutions with recurrent layers over a projected sequence. | [Details](docs/catalogs/models/CNLSTM.rst) |
| `DVGTformer` | Uses two correlation views of the same window to model both changes through time and associations between sensors. | [Details](docs/catalogs/models/DVGTformer.rst) |
| `FCSTGNN` | Represents sensor–patch pairs as nodes in moving spatial-temporal graphs. | [Details](docs/catalogs/models/FC_STGNN.rst) |
| `GRUCM` | Models unordered sensor-node interactions separately at each time step, then uses a recurrent layer to learn temporal changes in the pooled signal. | [Details](docs/catalogs/models/GRU_CM.rst) |
| `HAGCN` | Learns coarser graph summaries at successive pooling levels. | [Details](docs/catalogs/models/HAGCN.rst) |
| `HierCorrPool` | Builds a sensor graph after temporal preprocessing, then reduces correlated node representations before scalar RUL regression. | [Details](docs/catalogs/models/HierCorrPool.rst) |
| `InceptionTime` | Adapts InceptionTime's time-series feature extractor to RUL regression by replacing classification with a nonnegative scalar readout. | [Details](docs/catalogs/models/InceptionTime.rst) |
| `LOGO` | Combines whole-window and patch-level sensor relationships. | [Details](docs/catalogs/models/LOGO.rst) |
| `MVCNN` | Extracts convolutional views over different temporal widths and combines them before scalar RUL regression. | [Details](docs/catalogs/models/MVCNN.rst) |
| `RGCNU` | Models sensor interactions and temporal dynamics before fusing features with the raw window. | [Details](docs/catalogs/models/RGCNU.rst) |
| `STAGNN` | Combines thresholded sensor relationships with graph attention and temporal processing. | [Details](docs/catalogs/models/STAGNN.rst) |
| `STFA` | Applies graph attention inside each sensor patch and combines patch features with an attention summary before recurrent readout. | [Details](docs/catalogs/models/STFA.rst) |
| `STGNN` | Builds a separate graph per patch and follows each sensor through the resulting sequence of graph features. | [Details](docs/catalogs/models/STGNN.rst) |
| `STConv` | Uses graph and causal temporal branches to encode spatial and temporal structure. | [Details](docs/catalogs/models/ST_Conv.rst) |
| `CNN` | Learns a fixed-width convolutional representation for scalar RUL regression. | [Details](docs/catalogs/models/cnn-regression.rst) |
| `GCUTransformer` | Encodes the window along its temporal and sensor axes before learned gated fusion. | [Details](docs/catalogs/models/gcu-transformer.rst) |
| `AttentionLSTM` | Learns sensor relevance before recurrence and then attends to the resulting sequence using decoder state. | [Details](docs/catalogs/models/lstm-attention.rst) |
| `LSTM` | Uses stacked recurrent layers to encode degradation trends within an observation window. | [Details](docs/catalogs/models/stacked-lstm-mlp.rst) |

## Distillation

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `StatisticalPseudoLabels` | Fits a teacher on observed labels, then fits a separately initialized student using both observed targets and teacher outputs. | [Details](docs/catalogs/models/statistical-pseudo-labels.rst) |

## Energy based

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `RBM` | Uses contrastive divergence to initialize convolutional sensor features before supervised RUL fitting. | [Details](docs/catalogs/models/rbm.rst) |

## Health indicator

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `Similarity` | Learns a scalar health trajectory through supervised and reconstruction terms, then compares trajectories to historical references to estimate remaining life. | [Details](docs/catalogs/models/similarity.rst) |

## Reconstruction

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `CNNAutoencoder` | Learns convolutional features from sensor reconstruction before fitting scalar RUL. | [Details](docs/catalogs/models/cnn_autoencoder.rst) |

## Survival

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `CoxPH` | Models covariate effects as multiplicative changes to a shared hazard. | [Details](docs/catalogs/models/cox_ph.rst) |
| `DeepHit` | Models one terminal event with a finite-grid probability mass function. | [Details](docs/catalogs/models/deephit.rst) |
| `WeibullRUL` | Fits a continuous Weibull distribution with shape and scale both conditioned on the sensor window. | [Details](docs/catalogs/models/weibull.rst) |
| `DiscreteWeibullRUL` | Assumes continuous Weibull survival at interval boundaries and models the event as occurring inside a cycle interval. | [Details](docs/catalogs/models/weibull_discrete.rst) |

## Temporal

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `KIDM` | Learns degradation observables through signal reconstruction with a conditioned latent dynamics operator. | [Details](docs/catalogs/models/kidm.rst) |
| `KoopmanVAE` | Combines stochastic RUL regression with Gaussian latent regularization and Koopman observable coordinates. | [Details](docs/catalogs/models/koopman_vae.rst) |

## Variational

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `CVAE` | Learns Gaussian sequence representations from sensor reconstruction, using a separate labelled branch for the downstream task. | [Details](docs/catalogs/models/cvae.rst) |
| `RVAE` | Jointly learns sensor reconstruction and an empirical predictive RUL distribution. | [Details](docs/catalogs/models/rvae.rst) |
| `RVE` | Uses a compact stochastic representation and a supervised RUL objective. | [Details](docs/catalogs/models/rve.rst) |
| `SAMSVAE` | Uses attention-weighted recurrent contexts to build sequential latent priors and posteriors. | [Details](docs/catalogs/models/sam_svae.rst) |

## Reconstruction modules

These PyTorch modules expose sensor reconstruction and health-indicator operations.

| Name | Methodological description | Documentation |
| --- | --- | --- |
| `LSTMAutoencoder` | Encode sensor sequences into scalar HI sequences and reconstruct them. | [Details](docs/catalogs/reconstruction/LSTMAutoencoder.rst) |
| `SMSAE` | Learn a supervised health indicator with a self-attention autoencoder. | [Details](docs/catalogs/reconstruction/SMSAE.rst) |
