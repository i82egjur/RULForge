Overview
--------

Estimates predictor variability by fitting independent Gaussian regressors.

The default backbone is a convolutional encoder. A replacement backbone and
projector must yield a vector per observation. The Gaussian head returns
location and positive-scale columns.


:doc:`DeepEnsemble </models/direct_regression/probabilistic/DeepEnsembleRegression/DeepEnsemble>`.

Architecture
------------

.. image:: /_static/model-diagrams/conditional-gaussian.svg
   :alt: Sensor window. Convolution or substituted encoder → Gaussian readout → Conditional mean and scale → Mixture for stochastic variants
   :class: model-architecture

Training strategy
-----------------

Fit ``ensemble_size`` independently initialized members on observed RUL. Each member learns a conditional location and scale. See :ref:`loss-gaussian_nll` for the objective and reduction.

Input and output
----------------

Supply observed RUL aligned to ordered sensor windows. Each member supplies one Gaussian mixture component.
See :ref:`prediction-distributions` for layouts and mixture moments.

Usage
-----

.. code-block:: python

   import numpy as np

   from rulforge.methods import DeepEnsembleRegression

   rng = np.random.RandomState(7)
   X_train = rng.normal(size=(8, 11, 18)).astype(np.float32)
   y_train = np.arange(8, 0, -1, dtype=np.float32)
   X_test = rng.normal(size=(4, 11, 18)).astype(np.float32)

   model = DeepEnsembleRegression(epochs=1, device="cpu")
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   assert forecast["y_pred"].shape == (4,)

Custom composition
------------------

Use the temporal Inception selection with three effective sensor channels.
This example reuses the first three channels of the synthetic windows above.

.. code-block:: python

   adapted = DeepEnsembleRegression(epochs=1, device="cpu", backbone="devol_inception", ensemble_size=2)
   adapted.fit(X_train[..., :3], y_train)
   forecast = adapted.predict(X_test[..., :3])
   assert forecast["y_pred"].shape == (4,)

Component contracts and configuration
-------------------------------------

- **Default.** The :ref:`DeVolInceptionEncoder <api-Inception>` encoder (``devol_inception_18``) expects
  18 effective sensor features by default. Change its ``require_18_sensors``
  option in the registry mapping to adapt the fixed window geometry, or
  select a different backbone. :ref:`PositiveGaussianHead <api-PositiveGaussianHead>` (``positive_gaussian``)
  predicts a location and positive scale column.
- **Registered alternatives and custom components.** :ref:`PooledConv <api-PooledConv>` (``pooled_conv``) is a registered vector encoder.
  Use a :ref:`projector pipeline <api-ProjectorPipeline>` that yields one vector of
  known width per window. ``gaussian_mlp`` (:ref:`GaussianNet <api-GaussianNet>`) is a registered
  Gaussian head alternative. Use registered selections for independently constructed trainable parts and projectors, or supply a zero-argument ``member_factory`` that creates a fresh Gaussian predictor for each member. The factory path supplies its own components and feature extraction.
- **Training and inference.** Fit independently seeded members with :ref:`Gaussian NLL <api-NLLLoss>`.
  :ref:`DeepEnsemble <api-DeepEnsemble>` combines their conditional Gaussians.

References
----------

Basora, Viens, Chao and Olive (2024), A Benchmark on Uncertainty Quantification for Deep Learning Prognostics. `Publication <https://doi.org/10.1016/j.ress.2024.110513>`_. RULForge ports the uncertainty variants into its shared fitting and inference interfaces. `Upstream implementation <https://github.com/lbasora/bayesrul>`_.
