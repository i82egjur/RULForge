Overview
--------

Learns a graph from gated sensor traces for each window. The data-dependent graph lets sensor interactions depend on the degradation state while the readout remains supervised point RUL regression.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/ASTGCNN.svg
   :alt: Sensor window. Gate;Temporal convolution → Adaptive distance graph → Chebyshev graph convolution → Flatten and linear head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

The gate fuses the original traces with the temporal-convolution result. Chebyshev filtering uses the resulting learned adjacency and the configured order :math:`K` before flattening the node features.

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

   model = DirectRegression(architecture='ASTGCNN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Zhang et al. (2020), Adaptive Spatio-Temporal Graph Convolutional Neural Network for Remaining Useful Life Estimation. `Catalogue source <https://doi.org/10.1109/IJCNN48605.2020.9206739>`_.
