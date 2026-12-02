# Changelog

## 0.1.0 (unreleased)

- Organizes estimators by methodological family and exposes reusable components and loss functions.
- Provides point, probabilistic, survival, representation-learning, and trajectory-similarity estimators.
- Adds a Python 3.7-compatible build configuration and bundles the existing CeRULEo attribution notice.
- Keeps observed outcomes in evaluation and gives every estimator a feature-only prediction signature.
- Documents statistical component contracts and registers complete reconstruction architectures for AE and Similarity.
- Preserves legacy PyTorch numerics and supports modern CPU spectral features, checkpoint loading, and evaluation.
- Adds a single validated GitHub Pages Actions pipeline with source and package-version metadata.
