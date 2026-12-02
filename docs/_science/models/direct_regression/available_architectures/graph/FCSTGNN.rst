Overview
--------

Represents sensor–patch pairs as nodes in moving spatial-temporal graphs. The two graph branches summarize windows of patch positions using independently configured movement and pooling.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/FC_STGNN.svg
   :alt: Sensor window. Sensor patches → Patch CNN and positions → Moving graph branch 1;Moving graph branch 2 → Concatenate and dense head
   :class: model-architecture

Default components include :doc:`regressor (dense_column) </components/regressors/deterministic/MLPHead>`.

Mathematical formulation
------------------------

The patch embedding combines a convolutional map, an affine map and positional encoding. The flattened outputs of both message-passing branches are concatenated. The window length must equal ``patch_size * num_patch``.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\frac{1}{B}\sum_{i=1}^B(\hat y_i-y_i)^2.

Training strategy
-----------------

Graph methodology with integrated feature extractor and readout. Point loss with optional graph penalties. Graph predictor and readout. Single stage.

Examples
--------

.. code-block:: python

   import numpy as np
   from rulforge.methods import DirectRegression

   rng = np.random.RandomState(4)
   T, C = 50, 14
   lengths = (4, 6)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = DirectRegression(architecture='FC_STGNN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Wang et al. (2024), Fully-Connected Spatial-Temporal Graph for Multivariate Time-Series Data. `Publication <https://arxiv.org/abs/2309.05305>`_. RULForge uses its shared graph preparation and regression loop.
