Overview
--------

Adapts InceptionTime's time-series feature extractor to RUL regression by replacing classification with a nonnegative scalar readout. Parallel kernel widths capture different temporal scales in a window.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/InceptionTime.svg
   :alt: Sensor window. Parallel temporal kernels;Pooled branch → Concatenation and residual blocks → Global time average → ReLU scalar head
   :class: model-architecture

Default components include ``inception_time`` encoder, :ref:`regressor (linear) <api-linear>`.

The constructor selection ``inception_time`` uses the integrated encoder shown above.

Mathematical formulation
------------------------

Inception blocks concatenate the convolution branches with a pooled branch. Configured residual paths bypass groups of blocks. Global mean pooling collapses time before the scalar head.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\frac{1}{B}\sum_{i=1}^B|\hat y_i-y_i|.

Training strategy
-----------------

Encoder and scalar point or Gaussian readout, or a preset predictor. Configured RUL objective and validation criterion. Predictor or selected downstream parameters. Single stage.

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

   model = DirectRegression(architecture='InceptionTime', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

References
----------

Ismail Fawaz et al. (2020), InceptionTime, Finding AlexNet for time series classification. `Publication <https://doi.org/10.1007/s10618-020-00710-y>`_. The CeRULEo port uses a scalar RUL head.
