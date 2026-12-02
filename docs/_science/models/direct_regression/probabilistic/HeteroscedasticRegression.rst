Overview
--------

Estimates input-dependent observation noise with a single conditional Gaussian.

The default backbone is a convolutional encoder. A replacement backbone and
projector must yield a vector per observation. The Gaussian head returns
location and positive-scale columns.


Architecture
------------

.. image:: /_static/model-diagrams/conditional-gaussian.svg
   :alt: Sensor window. Convolution or substituted encoder → Gaussian readout → Conditional mean and scale → Mixture for stochastic variants
   :class: model-architecture

Training strategy
-----------------

Fit the location and positive scale with Gaussian negative log-likelihood. See :ref:`loss-gaussian_nll` for the objective and reduction.

Input and output
----------------

Supply observed RUL aligned to ordered sensor windows. The forecast provides the conditional mean as ``y_pred`` and a Gaussian distribution with ``mean`` and ``std``.
See :ref:`prediction-distributions` for layouts and mixture moments.

Usage
-----

.. code-block:: python

   import numpy as np

   from rulforge.methods import HeteroscedasticRegression

   rng = np.random.RandomState(7)
   X_train = rng.normal(size=(8, 11, 18)).astype(np.float32)
   y_train = np.arange(8, 0, -1, dtype=np.float32)
   X_test = rng.normal(size=(4, 11, 18)).astype(np.float32)

   model = HeteroscedasticRegression(epochs=1, device="cpu")
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   assert forecast["y_pred"].shape == (4,)

Custom composition
------------------

Use the temporal Inception selection with three effective sensor channels.
This example reuses the first three channels of the synthetic windows above.

.. code-block:: python

   adapted = HeteroscedasticRegression(epochs=1, device="cpu", backbone="devol_inception")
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
- **Registered alternatives and custom components.** :ref:`PooledConv <api-PooledConv>` (``pooled_conv``) or :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) supplies a vector.
  Use a :ref:`projector pipeline <api-ProjectorPipeline>` that yields one vector of
  known width per window. ``gaussian_mlp`` (:ref:`GaussianNet <api-GaussianNet>`) is a registered
  Gaussian head alternative. Custom modules must preserve the vector and Gaussian column contracts.
- **Training and inference.** Fit :ref:`Gaussian NLL <api-NLLLoss>` and return one conditional Gaussian per window.

References
----------

Basora, Viens, Chao and Olive (2024), A Benchmark on Uncertainty Quantification for Deep Learning Prognostics. `Publication <https://doi.org/10.1016/j.ress.2024.110513>`_. RULForge ports the uncertainty variants into its shared fitting and inference interfaces. `Upstream implementation <https://github.com/lbasora/bayesrul>`_.
