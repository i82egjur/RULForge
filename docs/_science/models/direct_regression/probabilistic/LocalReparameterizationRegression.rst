Overview
--------

Uses local reparameterization to sample Gaussian pre-activations from moments induced by the affine weight posterior.

The default backbone is a convolutional encoder. A replacement backbone and
projector must yield a vector per observation. The Gaussian head returns
location and positive-scale columns.


:doc:`VariationalAffine </models/direct_regression/specific_components/VariationalAffine>`.

Architecture
------------

.. image:: /_static/model-diagrams/conditional-gaussian.svg
   :alt: Sensor window. Convolution or substituted encoder → Gaussian readout → Conditional mean and scale → Mixture for stochastic variants
   :class: model-architecture

Training strategy
-----------------

The convolutional recipe can pretrain the deterministic mean path, then fits the weight posterior with a dataset-scaled weight ELBO. See :ref:`loss-negative_weight_elbo` for the objective and reduction.

For mean conditional Gaussian NLL :math:`\bar L_{\rm NLL}`,
weight divergence :math:`K_w`, training data-plate size :math:`N`, and
configured normalization divisor :math:`D_x`, the negative ELBO is

.. math::

   L=(\bar L_{\rm NLL}+K_w/N)/D_x.

The convolutional weight-posterior variants require a supported trainable
affine layer and zero dropout in the encoder backbone and head.

Input and output
----------------

Supply observed RUL aligned to ordered sensor windows. Stochastic passes supply conditional Gaussians for the predictive mixture.
See :ref:`prediction-distributions` for layouts and mixture moments.

Usage
-----

.. code-block:: python

   import numpy as np

   from rulforge.methods import LocalReparameterizationRegression

   rng = np.random.RandomState(7)
   X_train = rng.normal(size=(8, 11, 18)).astype(np.float32)
   y_train = np.arange(8, 0, -1, dtype=np.float32)
   X_test = rng.normal(size=(4, 11, 18)).astype(np.float32)

   model = LocalReparameterizationRegression(epochs=1, device="cpu", draws=3)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   assert forecast["y_pred"].shape == (4,)

Custom composition
------------------

Use the temporal Inception selection with three effective sensor channels.
This example reuses the first three channels of the synthetic windows above.

.. code-block:: python

   adapted = LocalReparameterizationRegression(epochs=1, device="cpu", draws=3, backbone="devol_inception")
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
- **Registered alternatives and custom components.** The registered Inception backbone can be adapted as described above. For a different
  backbone, supply a custom vector encoder built from supported operations.
  Use a :ref:`projector pipeline <api-ProjectorPipeline>` that yields one vector of
  known width per window. ``gaussian_mlp`` (:ref:`GaussianNet <api-GaussianNet>`) is a registered
  Gaussian head alternative. The weight-posterior path converts trainable ``Linear``, ``Conv1d`` and ``Conv2d`` layers in the backbone and head. It requires at least one convertible layer and zero dropout. Standard recurrent layers and other unsupported trainable operations in those modules are rejected.
- **Training and inference.** :ref:`Gaussian NLL <api-NLLLoss>` and :ref:`negative_weight_elbo <api-negative_weight_elbo>` fit the :ref:`VariationalAffine <api-VariationalAffine>` layers and :ref:`WeightPosterior <api-WeightPosterior>`. Prediction combines conditional Gaussians across posterior weight draws.

References
----------

Basora, Viens, Chao and Olive (2024), A Benchmark on Uncertainty Quantification for Deep Learning Prognostics. `Publication <https://doi.org/10.1016/j.ress.2024.110513>`_. RULForge ports the uncertainty variants into its shared fitting and inference interfaces. `Upstream implementation <https://github.com/lbasora/bayesrul>`_.
