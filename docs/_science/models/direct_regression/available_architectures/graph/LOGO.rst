Overview
--------

Combines whole-window and patch-level sensor relationships. The shared graph supports regression and an auxiliary training penalty on nearby node features.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/LOGO.svg
   :alt: Sensor window. Window Pearson graph;Local patch dot-product graph → Graph attention fusion → Message passing and temporal layer;Smoothness inputs (fit) → Scalar readout
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

The global graph is repeated across patches and fused with patchwise dot-product correlations. Fit adds ``theta`` times :ref:`loss-graph_smoothness` evaluated on patch features and fused adjacency.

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

   model = DirectRegression(architecture='LOGO', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Wang et al., Local–Global Correlation Fusion-Based Graph Neural Network for Remaining Useful Life Prediction. `Catalogue source <https://ieeexplore.ieee.org/abstract/document/10322866>`_.
