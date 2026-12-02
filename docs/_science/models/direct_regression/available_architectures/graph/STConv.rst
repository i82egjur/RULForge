Overview
--------

Uses graph and causal temporal branches to encode spatial and temporal structure. The branches are fused by a gated residual update before the scalar readout.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/ST_Conv.svg
   :alt: Sensor window. Pearson graph then CNN;Temporal convolution → Gated product and input residual → Flatten and scalar head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

For branch outputs :math:`c,t`, the update is :math:`x+\tanh(\theta_1t+\theta_2c)\,\operatorname{sigmoid}(\theta_3t+\theta_4c)`. The forward path invokes the first graph/CNN and temporal modules for both gate terms.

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

   model = DirectRegression(architecture='ST_Conv', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Wang et al. (2021), Spatio-temporal graph convolutional neural network for remaining useful life estimation of aircraft engines. `Publication <https://doi.org/10.1007/s42401-020-00070-x>`_. The local forward path reuses one graph and temporal block pair for both gate terms.
