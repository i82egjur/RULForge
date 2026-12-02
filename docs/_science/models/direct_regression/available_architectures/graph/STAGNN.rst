Overview
--------

Combines thresholded sensor relationships with graph attention and temporal processing. Fixed sensor and time geometry determines the features consumed by the scalar RUL head.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/STAGNN.svg
   :alt: Sensor window. Thresholded sensor graph → Graph convolutions and graph attention → Temporal convolutions and encoders → Flatten and scalar head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

Two graph convolution/attention pairs use the same window adjacency. Two temporal convolution/encoder pairs operate on the resulting tensor before flattening.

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

   model = DirectRegression(architecture='STAGNN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Huang, He and Sick (2024), Spatio-Temporal Attention Graph Neural Network for Remaining Useful Life Prediction. `Publication <https://arxiv.org/abs/2401.15964>`_. The local estimator uses the library's shared graph regression adapter.
