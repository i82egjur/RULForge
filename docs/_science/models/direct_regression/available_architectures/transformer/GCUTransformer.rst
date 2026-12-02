Overview
--------

Encodes the window along its temporal and sensor axes before learned gated fusion. This implementation uses the resulting features for point RUL rather than stochastic forecasting.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/gcu-transformer.svg
   :alt: Sensor window. Time stream;Sensor stream → Gated fusion → Dense features → Point head
   :class: model-architecture

Default components include :doc:`encoder (gated_transformer) </components/encoders/attention_transformer/GatedTransformerEncoder>`, :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

The two attention paths view different axes of the same fixed-size input. The fusion uses learned gates before the configured dense representation. Attention head geometry must agree with the embedding width.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\frac{1}{B}\sum_{i=1}^B(\hat y_i-y_i)^2.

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

   model = DirectRegression(architecture='transformer', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

GCUTransformer is the implementation name. The exact source paper is unresolved.

References
----------

A model-specific publication has not been established.
