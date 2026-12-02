Overview
--------

Extracts convolutional views over different temporal widths and combines them before scalar RUL regression. The view kernels set the temporal geometry independently of the dense regressor.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/MVCNN.svg
   :alt: Sensor window. Sensor-wise temporal views → Concatenate and flatten → Dense layers → ReLU scalar head
   :class: model-architecture

Default components include ``multiview_cnn`` encoder, :doc:`regressor (mlp) </components/regressors/deterministic/MLPHead>`.

The constructor selection ``multiview_cnn`` uses the integrated encoder shown above.

Mathematical formulation
------------------------

Parallel views with widths 2, 3 and 5 are part of the default architecture. The time extent after convolution determines the concatenated flattened width. The local model ports the CeRULEo architecture with a PyTorch fit loop.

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

   model = DirectRegression(architecture='MVCNN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

References
----------

Li, Ding and Sun (2018), as cited by CeRULEo. `Catalogue source <https://doi.org/10.1016/j.ress.2017.11.021>`_.
