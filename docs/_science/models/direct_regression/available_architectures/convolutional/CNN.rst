Overview
--------

Learns a fixed-width convolutional representation for scalar RUL regression. This baseline fits the encoder and head jointly from observed RUL.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/cnn-regression.svg
   :alt: Sensor window. Convolutional encoder → Normalized embedding → Dense point prediction
   :class: model-architecture

Default components include :doc:`encoder (convolutional) </components/encoders/convolutional/Encoder>`, :doc:`regressor (convolutional_mlp) </components/regressors/deterministic/MLPHead>`.

Mathematical formulation
------------------------

The preset uses norm-based RMSE, :math:`\Vert\hat y-y\Vert_2/\sqrt{B}`, on normalized targets. Convolution and flatten dimensions depend on the fitted window length.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\|\hat{\mathbf y}-\mathbf y\|_2/\sqrt{B}.

Training strategy
-----------------

Encoder and scalar point or Gaussian readout, or a preset predictor. Configured RUL objective and validation criterion. Predictor or selected downstream parameters. Optimizes the CNN encoder and regression head.

Examples
--------

.. code-block:: python

   import numpy as np
   from rulforge.methods import DirectRegression

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = DirectRegression(architecture='cnn', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

A model-specific publication has not been established.
