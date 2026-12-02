# Consolidation decisions

| Group | Changes taken | Scientific boundary |
| --- | --- | --- |
| Recurrent | Reuse the native LSTM construction and explicit stack operations. Accept per-layer dropout and complete sequence readouts. Expose ordered native GRU streams when selected. | Native uniform stacks and heterogeneous stacks have distinct parameter layouts and dropout sites. The independent SAM streams remain separate from the coupled multilayer native GRU. |
| Convolutional | Reuse the alternating-convolution geometry in the paired encoder and decoder. Move the encoder transpose to its public boundary. Distinguish the DeVol Inception preset from InceptionTime by name. | The pooled CNN uses global average pooling. The alternating CNN uses valid and causal stages and a flattened affine. DeVol Inception and InceptionTime have separate branch, residual and readout designs. |
| Probabilistic | Keep the deterministic recurrent feature boundary and compose latent locations and dispersions with GaussianProjection. Retain the configurable mask sentinel and packed-state path. | A Gaussian scale, a log variance and a temporal diffusion coefficient carry distinct contracts. Flipout samples weights inside the recurrent operations and exposes KL. |
| Gaussian readouts | Use shared affine, moment and dispersion primitives where the output contract matches. Document GaussianNet's decoder and regressor roles from one implementation. | AffineMomentHead propagates input moments. PositiveGaussianHead constrains RUL location and scale. The diffusion head propagates variance rate. The Bayesian head collects sampled-weight KL. |
| Objectives | Retain shared Gaussian NLL, CRPS, squared error and KL operations. Adapt the same trapezoidal integral for newer NumPy. | Keep model-specific priors, reduction axes, likelihoods, normalization, censoring and weights. Sequential ELBO, Bayesian weight ELBO and time-displacement CRPS retain separate wrappers. |
| Training | Reuse ParameterSelection in Frozen. Keep optimizer state and stage ordering across training. | Joint observes existing trainable flags. Progressive, contrastive and scheduled readouts differ in parameter groups and update schedules. |
| Architecture | Assign complete networks to family catalogues. Keep EncodedRegressor as a reusable composition. Register the three reconstruction architectures with their supported estimators. | AE uses transferable vector features. Similarity reconstructs in the presence of a validity mask and compares a scalar health sequence. |

Reuse scope is explicit in `rulforge/components/_reuse.py`. Independent
fit and predict exercises verify the global declarations. WeightPosterior
and DeepEnsemble are reusable within their respective posterior and ensemble
protocols. BayesianLSTMCell and MaskedLSTMOutput remain internal architecture
references. CompactTemporalEncoder is experimental, with TorchQuantum
required for the quantum configuration.

The catalogue generator derives family tables from registered defaults
and verified replacement cases. A missing pair in the compatibility matrix
requires further evidence. Current consumer counts describe named/default
configurations and do not infer coverage from file locations.
