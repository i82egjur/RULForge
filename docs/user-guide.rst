.. meta::
   :description: Prepare model inputs and select a remaining useful life estimation method.

User Guide
==========

Supply sensor windows as a floating-point array with shape ``(N, T, C)``.
Here ``N`` counts windows, ``T`` counts samples per window and ``C`` counts
sensor channels. For methods that use temporal order, pass one such array
per asset. Use a floating-point vector of ``N`` RUL targets for a point
regressor. Place each target at the end of its matching window and keep the
same time unit across all observations. Some recurrent methods instead
require a target at every step. Their method pages show the required shape.

Choose a point or probabilistic regressor for observed RUL. Use a
representation-learning method when the training protocol includes
reconstruction or a contrastive objective. Use a survival estimator when the
observed endpoint may be a censoring time.

- :doc:`Method contracts <models/index>`
- :doc:`Component contracts <components/index>`
- :doc:`Data and evaluation <data-and-evaluation>`
