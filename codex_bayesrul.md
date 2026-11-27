# RULForge: BayesRUL Integration

## 1. Objective

Integrate the neural architectures and uncertainty
quantification methods described in BayesRUL into the
existing RULForge framework.

Preserve RULForge's existing modular architecture,
public API and predefined published methodologies.

Actually implement and validate the integration.

## 2. References

Repository:
https://github.com/lbasora/bayesrul

Publication:
https://doi.org/10.1016/j.ress.2024.110513

Preprint:
https://arxiv.org/abs/2302.04730

Upstream commit:
2943f4d85a1bb71910c100c956b32c3f6b595ceb

## 3. Environment

- Python 3.7.12
- PyTorch 1.0.1
- Conda environment: k40
- NVIDIA Tesla K40c

Do not install or upgrade dependencies.
Do not require sudo.
Do not introduce PyTorch Lightning, Hydra, Pyro or TyXe
as mandatory runtime dependencies.

Implement the required mathematical mechanisms using
native PyTorch whenever scientifically feasible.

## 4. Licensing

The inspected upstream repository has no explicit
license file or GitHub license designation.

Verify licensing independently.

Do not copy, translate or redistribute unlicensed
BayesRUL source code.

Implement the methods independently from their
published mathematical formulations.

Use upstream information to identify specifications,
configurations and behavioural requirements.

If sufficient specifications cannot be established,
document the limitation.

Preserve attribution and record all scientific sources.

## 5. Repository audit

Inspect the existing RULForge architecture before
implementing new components.

Pay particular attention to:

- Existing Bayesian LSTM implementations.
- Monte Carlo dropout.
- Probabilistic encoders and regressors.
- Gaussian negative log-likelihood.
- KL divergence.
- Variational inference.
- Ensemble functionality.
- Probabilistic evaluation.
- Inception architectures integrated from CeRULEo.

Identify overlapping functionality.

Reuse existing implementations when mathematically
equivalent.

Do not introduce parallel training or evaluation systems.

## 6. BayesRUL source analysis

Inspect the upstream:

- bayesrul/models/nets/
- bayesrul/models/bayesian.py
- bayesrul/models/frequentist.py
- bayesrul/models/deepens.py
- bayesrul/models/guides/
- bayesrul/conf/model/
- bayesrul/conf/experiment/
- bayesrul/conf/hpsearch/
- Training and prediction tasks.
- Evaluation utilities.

Distinguish experimental configurations from generic
architectural defaults.

Document relevant discrepancies between the paper
and the upstream implementation.

## 7. Neural architectures

Integrate:

- Linear.
- Conv.
- Conv2.
- Inception.

Extract reusable encoders and regression heads into
the existing architecture modules.

Important:

Linear is an architecture name and does not necessarily
represent a single affine transformation.

Inspect its complete topology.

Preserve:

- Tensor dimensions.
- Convolutional topology.
- Pooling.
- Activation functions.
- Dropout placement.
- Output parameterization.
- Initialization.
- Bias configuration.

Compare BayesRUL Inception with the existing CeRULEo
InceptionTime implementation.

Reuse equivalent neural building blocks without
assuming that these architectures are identical.

Handle PyTorch 1.0.1 incompatibilities such as newer
flatten operations and string-based convolution padding.

Validate minimum temporal and sensor dimensions.

Do not silently change convolutional kernels to support
incompatible datasets.

## 8. Uncertainty quantification methods

Integrate all six methods:

- Heteroscedastic Neural Networks (HNN).
- Deep Ensembles (DE).
- Monte Carlo Dropout (MCD).
- Local Reparameterization Trick (LRT).
- Flipout (FO).
- Radial Bayesian Neural Networks (RAD).

Separate uncertainty mechanisms from backbone
architectures wherever mathematically compatible.

Do not create independent copies of the same neural
backbone for each uncertainty method.

Preserve directly accessible predefined implementations
of the published benchmark methods.

Advanced customization must remain optional.

## 9. Heteroscedastic neural networks

Reuse existing probabilistic regressors where equivalent.

Implement the required Gaussian predictive mean and
positive standard deviation parameterization.

Preserve the documented output transformations.

Train using Gaussian negative log-likelihood.

Avoid introducing artificial epistemic uncertainty.

## 10. Deep ensembles

Implement a reusable ensemble training and inference
mechanism.

Ensure:

- Independent model initialization.
- Independent random seeds.
- Independent trainable parameters.
- Independent optimizer states.
- Independent checkpoints.
- Sequential GPU training.

Preserve original data sampling and training protocols.

Do not introduce bootstrap resampling unless supported
by the selected methodology or configuration.

Aggregate predictive distributions correctly.

Do not average model standard deviations directly.

Expose individual ensemble predictions and combined
predictive uncertainty.

## 11. Monte Carlo dropout

Reuse existing stochastic dropout functionality.

Enable dropout during stochastic inference while
keeping normalization layers in evaluation mode.

Do not call train() indiscriminately on the complete
model during inference.

Preserve original dropout placement and probabilities.

Support configurable stochastic sample counts.

Restore model state after inference.

Verify deterministic behaviour when dropout is disabled.

## 12. Variational Bayesian components

Inspect all existing Bayesian neural layers.

Implement reusable variational components for the
required neural operations, potentially including:

- Bayesian linear transformations.
- Bayesian convolutional transformations.
- Gaussian variational posteriors.
- Radial variational posteriors.
- Gaussian priors.
- Posterior sampling.
- KL divergence.
- Local reparameterization.
- Flipout perturbations.

Register all learnable posterior parameters correctly
as torch.nn.Parameter objects.

Distinguish posterior standard deviation from variance,
log variance and unconstrained scale parameters.

Preserve the Bayesian treatment of weights and biases.

Do not implement unsupported Bayesian operations
merely to populate an architecture registry.

Reject incompatible combinations explicitly.

## 13. Local Reparameterization Trick

Implement LRT from its original mathematical formulation.

Compute activation-level moments under the relevant
factorized posterior.

Sample activations using the reparameterization trick.

Preserve the original treatment of convolutional
and fully connected layers.

Verify analytical activation moments against
Monte Carlo weight sampling.

Do not confuse local reparameterization with ordinary
weight-space reparameterization.

## 14. Flipout

Implement Flipout using its original mathematical
formulation.

Preserve:

- Weight perturbation distribution.
- Independent pseudo-random sign transformations.
- Bias treatment.
- Gradient propagation.
- Batch-dependent perturbation semantics.

Verify expected activation moments.

Do not replace Flipout with ordinary independent
weight sampling or Monte Carlo dropout.

## 15. Radial variational inference

Implement the radial posterior from its scientific
formulation.

Verify:

- Radial sampling.
- Direction normalization.
- Posterior scale parameterization.
- Event dimensions.
- Entropy or density treatment.
- KL divergence estimation.
- Gradient propagation.

Investigate the upstream radial distribution's
sampling and density semantics.

Do not use the analytical Gaussian KL divergence
for a radial posterior without mathematical
justification.

Do not assume Gaussian log_prob remains valid
after changing the sampling distribution.

If the upstream implementation is inconsistent with
the published formulation, document the discrepancy.

Keep scientifically justified implementations distinct
from upstream-specific compatibility behaviour.

## 16. Bayesian training

Integrate variational training into the existing
RULForge trainer architecture.

Prefer reusable optimization strategies over
duplicated trainer classes.

Support:

- Gaussian negative log-likelihood.
- Negative ELBO minimization.
- Analytical Gaussian KL where applicable.
- Valid Monte Carlo KL estimation where applicable.
- Prior and posterior configuration.
- Multiple stochastic training samples.
- Deterministic pretraining where required.
- Posterior initialization from pretrained weights.
- Gradient clipping.
- Checkpointing.

Inspect the upstream ELBO normalization carefully.

Derive the relationship between:

- Dataset size.
- Mini-batch size.
- Likelihood scaling.
- Window length.
- Number of input features.
- KL regularization.

Preserve the intended objective and document its
mathematical definition.

Avoid accidental double normalization of KL or NLL.

Do not introduce arbitrary KL coefficients.

## 17. Uncertainty decomposition

Implement one shared predictive aggregation mechanism.

For stochastic conditional Gaussian predictions,
calculate:

Predictive mean:
    mean(mu_samples)

Aleatoric variance:
    mean(sigma_samples ** 2)

Epistemic variance:
    mean((mu_samples - predictive_mean) ** 2)

Total variance:
    aleatoric_variance + epistemic_variance

Predictive standard deviation:
    sqrt(total_variance)

Document population versus sample variance conventions.

Preserve upstream conventions when reproducing its
benchmark configuration.

Handle the single-sample case explicitly.

Prevent negative variances caused by numerical errors.

Expose:

- Point predictions.
- Total predictive uncertainty.
- Aleatoric uncertainty.
- Epistemic uncertainty.
- Conditional predictive distributions.
- Predictive samples where requested.

Distinguish Gaussian mixture predictions from
moment-matched Gaussian approximations.

Reuse the same aggregation mechanism for DE, MCD
and Bayesian posterior sampling.

## 18. Hyperparameters

Integrate all documented configurations into the
existing RULForge configuration system.

Include:

- Architecture parameters.
- Optimizer parameters.
- Learning rates.
- Prior parameters.
- Posterior initialization.
- Pretraining parameters.
- Dropout probabilities.
- Stochastic sample counts.
- Ensemble sizes.
- Gradient clipping.
- Loss normalization.
- Optuna search spaces.

Resolve inherited upstream configuration files.

Distinguish:

1. Original defaults.
2. Published optimal hyperparameters.
3. Hyperparameter search spaces.
4. Required but unspecified parameters.
5. RULForge-specific benchmark configurations.

Do not invent missing published optimal values.

Do not execute hyperparameter optimization.

## 19. Public API

Preserve the standard RULForge user-facing workflow.

Users must be able to select predefined BayesRUL
methods without assembling every component manually.

Support backbone customization where compatible.

Use the existing public API conventions.

Do not introduce a separate BayesRUL-specific
experiment interface.

Maintain compatibility with the existing
architecture and loss registries.

## 20. Evaluation integration

Reuse the existing unified Evaluator.

Inspect whether the following metrics already exist:

- RMSE.
- Gaussian NLL.
- CRPS.
- PICP.
- MPIW.
- Normalized MPIW.
- RMS calibration error.
- Sharpness.

Implement missing BayesRUL metrics in the existing
evaluation package when scientifically justified.

Preserve mathematical definitions and aggregation
conventions.

Support configurable metric subsets.

Report unavailable metrics as null with explicit reasons.

Distinguish mixture-based probabilistic evaluation
from Gaussian approximation-based evaluation.

Generate standard JSON reports.

Include uncertainty decomposition information without
duplicating prediction arrays unnecessarily.

## 21. Experimental validation

Implement automated unit tests for:

- Forward and backward propagation.
- Predictive distribution shapes.
- Parameter registration.
- Posterior sampling.
- Stochastic inference.
- Deterministic evaluation.
- LRT activation moments.
- Flipout activation moments.
- Gaussian KL correctness.
- Radial posterior correctness.
- ELBO normalization.
- Ensemble independence.
- Uncertainty decomposition.
- Numerical stability.
- Checkpoint serialization.

Use controlled synthetic tests with analytically
known results where possible.

Execute lightweight end-to-end tests on:

- N-CMAPSS representative available partition.
- C-MAPSS FD001.
- FEMTO1 with the default feature extractor.

N-CMAPSS is the original benchmark domain and must
be prioritized when available.

Test each supported backbone and uncertainty strategy.

Test all scientifically compatible combinations.

Do not silently modify incompatible architectures
to force dataset compatibility.

Record incompatibilities explicitly.

Execute GPU experiments sequentially.

Use reduced ensemble sizes and stochastic sample
counts for smoke tests only.

Preserve published configurations for full training.

Do not repeat expensive full training experiments.

Run regression tests for existing probabilistic
RULForge methods affected by shared changes.

## 22. Code organization

Follow the existing RULForge package structure.

Reuse:

- architectures/
- models/
- trainers/
- losses/
- configs/
- data utilities.
- evaluation/

Introduce an uncertainty module only if it provides
a coherent responsibility and avoids substantial
code duplication.

Do not create empty directories or trivial classes.

Keep model-specific compositions accessible in models/.

Keep reusable Bayesian layers within architectures/.

Keep mathematical objectives within losses/.

Keep optimization procedures within trainers/.

## 23. Cleanup

Remove superseded or duplicated active implementations
after successful regression testing.

Pay particular attention to existing:

- Bayesian layers.
- Gaussian regressors.
- MC dropout utilities.
- KL divergence implementations.
- Probabilistic losses.
- Predictive aggregation mechanisms.

Do not remove scientifically distinct methods.

Preserve existing public model names.

Do not delete historical experimental results,
datasets or the unused_code/ archive.

Do not reorganize unrelated modules unnecessarily.

## 24. Documentation

Add NumPy-style English docstrings compatible with
Sphinx autodoc and Napoleon.

Document:

- Mathematical formulation.
- Original publication.
- Tensor shapes.
- Hyperparameters.
- Prior and posterior semantics.
- Supported architectures.
- Prediction semantics.
- Uncertainty decomposition.
- Known limitations.
- Implementation differences.

Record the upstream commit SHA.

Explicitly document the absence of an upstream license
and independent implementation approach.

Do not claim verified reproduction unless supported
by actual validation evidence.

## 25. Deliverables

Generate:

reports/bayesrul_integration.md
reports/bayesrul_architecture_mapping.csv
reports/bayesrul_configurations.md
reports/bayesrul_validation.csv
reports/bayesrul_compatibility.csv
reports/bayesrul_scientific_review.md
reports/bayesrul_results.json
reports/progress.md

Report:

- Integrated architectures.
- Implemented uncertainty strategies.
- Reused existing components.
- Removed redundant implementations.
- Mathematical verification.
- Dependencies.
- Dataset compatibility.
- Validation results.
- Licensing restrictions.
- Deviations from the paper and upstream implementation.
- Reproduction instructions.

Update progress after each completed uncertainty method.

## 26. Execution order

1. Audit existing RULForge probabilistic functionality.
2. Establish independent scientific specifications.
3. Integrate the four backbone architectures.
4. Integrate HNN.
5. Integrate MCD.
6. Integrate Deep Ensembles.
7. Implement shared Bayesian components.
8. Integrate LRT and Flipout.
9. Integrate Radial variational inference.
10. Integrate evaluation and uncertainty decomposition.
11. Validate compatible configurations.
12. Remove redundant code.
13. Generate documentation and reports.

Actually implement the changes and execute tests.

Prioritize scientific fidelity over code reuse when
these objectives conflict.

Avoid unnecessary abstractions.

Do not fabricate experimental results.

Do not mark untested implementations as PASSED.

Upstream reference directory: 
