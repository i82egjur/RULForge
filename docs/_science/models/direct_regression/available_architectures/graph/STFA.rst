Overview
--------

Applies graph attention inside each sensor patch and combines patch features with an attention summary before recurrent readout. A supplied sensor adjacency lets the model encode prior sensor relationships.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/STFA.svg
   :alt: Sensor window. Sensor patches and adjacency → Graph attention → Attention feature summary;Per-patch features → LSTM terminal state → Scalar head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

For patch features :math:`g`, the summary derives from :math:`\operatorname{softmax}(v(\tanh g))` and is flattened and repeated across patches. A custom adjacency must match the sensor order and node count.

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

   model = DirectRegression(architecture='STFA', batch_size=4, device="cpu", epochs=1, configuration={'sensor_adjacency': np.ones((14, 14), dtype='float32').tolist()})
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Kong et al. (2022), Spatio-Temporal Fusion Attention for Remaining Useful Life Prediction. `Catalogue source <https://doi.org/10.1109/TIM.2022.3184352>`_.
