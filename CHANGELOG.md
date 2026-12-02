# Changelog

## 0.1.0 (unreleased)

- Organizes estimators by methodological family and exposes reusable components and loss functions.
- Provides point, probabilistic, survival, representation-learning, and trajectory-similarity estimators.
- Adds a Python 3.7-compatible build configuration and bundles the existing CeRULEo attribution notice.
- Keeps observed outcomes in evaluation and gives every estimator a feature-only prediction signature.
- Documents statistical component contracts and registers complete reconstruction architectures for AE and Similarity.
- Preserves legacy PyTorch numerics and supports modern CPU spectral features, checkpoint loading, and evaluation.
- Adds a single validated GitHub Pages Actions pipeline with source and package-version metadata.
- Freezes canonical imports, callable signatures and registry selections in `public_api.json`.
- Adopts `DirectRegression(architecture="lstm")` and `encoder=` for representation injection. The previous `model=`, `backbone=`, `AE(preset=...)` and `Similarity(autoencoder=...)` spellings remain available with deprecation warnings.
- Generates family compatibility tables with evidence and verifies documentation examples against installed packages.
- Records tested dependency floors for the preserved Python 3.7 workflow and adds a provenance gate for stable publication.
