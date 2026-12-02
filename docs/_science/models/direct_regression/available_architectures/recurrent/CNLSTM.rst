Overview
--------

Combines short-range temporal convolutions with recurrent layers over a projected sequence. The convolution stage extracts local features and the recurrent stage models how these features evolve across the window.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/CNLSTM.svg
   :alt: Sensor window. Temporal convolution and pooling → Projection to recurrent input → Stacked LSTMs and dense features → ReLU scalar head
   :class: model-architecture

Default components include ``recurrent_projection`` encoder, :ref:`regressor (linear) <api-linear>`.

The constructor selection ``recurrent_projection`` uses the integrated encoder shown above. Use ``input_shape=(T,C)`` and positive ``recurrent_widths`` and ``dense_widths``. ``dense_activation`` selects hidden dense activations and ``recurrent_dropout`` affects the recurrent gates. A positive two-element ``projection_shape`` optionally defines a replacement time-by-feature sequence. With ``convolution_layers > 0``, supply that shape, positive ``convolution_width``, ``kernel_size`` and ``pool_size``, and at least ``pool_size ** convolution_layers`` input steps. ``dropout`` applies to configured projection and dense layers.

Mathematical formulation
------------------------

The convolution-to-recurrence projection reshapes the encoded window according to ``projection_shape``. The native PyTorch port uses the shared training loop and fits a ReLU scalar head with MAE.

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

   model = DirectRegression(architecture='CNLSTM', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Native PyTorch port of the CeRULEo Keras catalog with local window preparation and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.

References
----------

Jayasinghe et al. (2019). `Catalogue source <https://doi.org/10.1109/ICIT.2019.8754956>`_.
