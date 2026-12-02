Overview
--------

Builds a sensor graph after temporal preprocessing, then reduces correlated node representations before scalar RUL regression.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/HierCorrPool.svg
   :alt: Sensor window. Temporal patch CNN → Dot-product node graph → Correlation pooling → Leaky-ReLU dense readout
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

The temporal features are reshaped to one vector per node and used for both dot-product graph construction and pooling. Bearing preprocessing can replace the historical STFT front end with the shared patch features.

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

   model = DirectRegression(architecture='HierCorrPool', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Wang et al., Multivariate Time Series Representation Learning via Hierarchical Correlation Pooling Boosted Graph Neural Network. `Catalogue source <https://personal.ntu.edu.sg/xlli/publication/TAI.pdf>`_.
