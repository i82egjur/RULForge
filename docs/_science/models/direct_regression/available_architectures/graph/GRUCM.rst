Overview
--------

Models unordered sensor-node interactions separately at each time step, then uses a recurrent layer to learn temporal changes in the pooled signal. RUL is regressed from the full GRU output.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/GRU_CM.svg
   :alt: Sensor window. Embed scalar sensor readings → Graph message passing within time → Sensor max and GRU → Flatten and linear head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

The sensor pooling is :math:`h_{bt,d}=\max_n g_{btn,d}`. All time steps are flattened after the GRU, giving width :math:`T H` for recurrent width :math:`H`. The fit API uses fixed geometry across splits.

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

   model = DirectRegression(architecture='GRU_CM', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Gupta et al. (2020), Handling Variable-Dimensional Time Series with Graph Neural Networks. `Publication <https://arxiv.org/abs/2007.00411>`_. The shared fit interface uses fixed window and sensor geometry.
