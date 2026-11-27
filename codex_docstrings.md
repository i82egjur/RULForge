# RULForge: API Documentation Preparation

## Objective

Prepare the entire library for automatic generation of
web-based API documentation.

Use consistent NumPy-style Python docstrings in English.

## 1. Documentation coverage

Document every active public:

- Module.
- Class.
- Constructor.
- Function.
- Method.

Prioritize:

- models/
- architectures/
- trainers/
- losses/
- data/
- evaluation/
- Configuration utilities.
- Public API entry points.

Exclude unused_code/, caches and generated artifacts.

## 2. Docstring conventions

Follow NumPy-style docstrings with the following sections
where applicable:

- Short summary.
- Extended description.
- Parameters.
- Returns.
- Raises.
- Attributes.
- Notes.
- Examples.
- References.
- See Also.

Avoid unnecessary sections for trivial functions.

Document private methods only when their behaviour
is non-obvious or scientifically relevant.

## 3. Scientific documentation

For every published RUL method, document:

- Original publication and reference, when available.
- Learning paradigm.
- Default architecture.
- Training procedure.
- Mathematical objective.
- Expected input and output formats.
- Deterministic or probabilistic prediction.
- Supported configurations.
- Known methodological adaptations.

Do not invent references or claim exact reproduction
without supporting evidence.

For mathematical losses and evaluation metrics,
document equations using Sphinx-compatible LaTeX.

## 4. Tensor documentation

Explicitly document:

- Tensor shapes.
- Dimension semantics.
- Input and output data types.
- Distribution parameterization.
- Units where applicable.
- Required trajectory information.
- Feature extraction behaviour.

For example:

    x : torch.Tensor
        Sensor windows of shape (batch, time, channels).

## 5. Hyperparameters

Document every public hyperparameter:

- Purpose.
- Type.
- Default value.
- Valid range, when known.
- Relevant interactions with other parameters.

Ensure documented defaults match the actual configuration.

Do not duplicate entire configuration files in docstrings.

## 6. Public API usability

Provide minimal executable examples for published models.

Examples should demonstrate standard usage without
requiring users to manually assemble architectures,
losses and trainers.

Document advanced customization separately.

Use consistent terminology throughout the library.

## 7. Documentation generation

Ensure compatibility with:

- Sphinx autodoc.
- Sphinx autosummary.
- Sphinx napoleon.
- Sphinx mathjax.

Review public module exports and __all__ declarations.

Prepare docstrings for automatic API discovery.

Do not install documentation dependencies yet.
Do not generate the complete documentation website yet.

## 8. Code preservation

This is a documentation task.

Do not modify:

- Mathematical formulations.
- Neural architectures.
- Training procedures.
- Hyperparameter values.
- Public API behaviour.

Maintain Python 3.7 and PyTorch 1.0.1 compatibility.

## 9. Validation

Check:

- Python syntax.
- Public imports.
- Docstring coverage.
- Consistency between signatures and documentation.
- Valid references to classes and methods.
- Documented tensor dimensions.

Do not execute full training experiments.

## 10. Deliverables

Generate reports/documentation_coverage.json containing:

- Public modules documented.
- Public classes documented.
- Public functions documented.
- Public methods documented.
- Overall documentation coverage.
- Missing documentation.
- Unverified scientific references.

Generate reports/documentation_review.md with remaining
issues and recommendations for the future website.

Actually add the docstrings to the source code.
