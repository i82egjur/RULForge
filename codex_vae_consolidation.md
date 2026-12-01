# RULForge: CVAE and RVAE Consolidation

## Objective

Review, compare and consolidate the following methods:

- cvae
- cvae_corrected
- rvae
- rvae_nahuel

Reduce redundant implementations while preserving
scientifically justified methodological differences.

Actually implement the justified changes.

## 1. CVAE vs Corrected CVAE

Locate all implementations and configurations associated
with both methods, including their encoders, regressors,
decoders, losses and training procedures.

Compare:

- Network architecture.
- Latent representation.
- Variational parameterization.
- Reparameterization trick.
- Reconstruction objective.
- KL divergence.
- Regression objective.
- Training stages.
- Hyperparameters.
- Inference behaviour.

Identify exactly what cvae_corrected corrects.

Classify each difference as:

- Mathematical correction.
- Implementation bug fix.
- Architectural modification.
- Hyperparameter modification.
- Unnecessary implementation difference.

Use the original scientific publication and its
implementation as references where available.

Retain a single canonical CVAE implementation.

Incorporate scientifically justified corrections into
the canonical CVAE.

If valid architectural differences exist, express them
through explicit configuration parameters.

Remove cvae_corrected as an independent implementation
and public predefined method.

Preserve its historical identifier through a compatibility
mapping when possible.

Do not silently change the behaviour of historical
checkpoints or claim numerical equivalence where the
correction intentionally changes the computation.

Document all intentional behavioural changes.

## 2. RVAE vs RVAE Nahuel

Perform an exhaustive comparison of both methodologies.

Inspect:

- Encoder.
- Decoder.
- Regression head.
- Latent distribution.
- Sampling procedure.
- ELBO formulation.
- Reconstruction loss.
- KL divergence.
- Regression loss.
- Loss weighting.
- Pretraining.
- Fine-tuning.
- Optimization.
- Uncertainty quantification.
- Censoring support.
- Hyperparameters.
- Prediction behaviour.

Trace the origin of rvae_nahuel through existing
references, configuration files, documentation and
Git history where available.

Determine whether rvae_nahuel introduces:

A. A genuinely different scientific methodology.

B. An architectural variant of RVAE.

C. A different training configuration.

D. Hyperparameter changes only.

E. Implementation corrections or redundant code.

Provide a mathematical comparison of their objectives.

Quantify:

- Trainable parameters.
- Architectural differences.
- Unique implementation lines.
- Additional computational complexity.
- Additional dependencies.
- Functional capabilities.

Do not assume methodological novelty simply because
the implementation has a different name.

## 3. RVAE consolidation decision

Apply the following decision rules:

- If differences are limited to hyperparameters:
  retain one RVAE implementation with different presets.

- If differences are architectural:
  parameterize the canonical RVAE implementation.

- If differences concern loss functions or training:
  reuse the existing modular losses and training protocols.

- If differences are implementation corrections:
  incorporate the justified corrections into RVAE.

- If rvae_nahuel introduces a genuinely distinct
  scientific methodology:
  retain it as a separate predefined method, but reuse
  all compatible architecture components.

- If no meaningful contribution is identified:
  remove rvae_nahuel as an independent public method,
  preserving historical compatibility where possible.

Do not eliminate a scientifically distinct method
merely to reduce the number of classes.

## 4. Numerical validation

Before refactoring, establish reproducible reference
cases for all four methods.

Compare before and after:

- Parameter counts.
- Forward outputs.
- Latent representations.
- Reconstruction outputs.
- Loss components.
- Gradients.
- Optimizer updates.
- Predictive outputs.
- Checkpoint compatibility.

Use identical seeds, inputs and weights.

Distinguish numerical equivalence from intentional
mathematical or implementation corrections.

Run targeted tests using synthetic data and existing
datasets where available.

Do not execute expensive full training benchmarks.

Do not claim empirical superiority without experimental
evidence.

## 5. Integration and cleanup

Update:

- Architecture registries.
- Model configurations.
- Training protocols.
- Public API.
- Historical aliases.
- Imports.
- Tests.
- Sphinx documentation.

Remove superseded implementations and unnecessary
method-specific classes.

Reuse existing encoders, regressors, decoders and
training components.

Do not introduce additional unnecessary abstractions.

Build Sphinx with warnings treated as errors.

## 6. Deliverables

Generate:

reports/vae_consolidation/CVAE_COMPARISON.md
reports/vae_consolidation/RVAE_COMPARISON.md
reports/vae_consolidation/component_mapping.csv
reports/vae_consolidation/validation.csv
reports/vae_consolidation/FINAL_REPORT.md

The final report must explicitly answer:

1. What did CVAE Corrected actually correct?
2. Which corrections were incorporated into CVAE?
3. What does RVAE Nahuel actually contribute?
4. Is that contribution architectural, mathematical,
   methodological or merely configurational?
5. Can RVAE Nahuel be reproduced using the canonical
   RVAE implementation?
6. Is there sufficient justification to retain it
   as an independent scientific method?
7. Which implementations were removed?
8. How many classes and lines of code were removed?
9. Which historical behaviours remain reproducible?

Actually implement the justified consolidation.

Prioritize scientific fidelity, simplicity and
maintainability over the number of available methods.
