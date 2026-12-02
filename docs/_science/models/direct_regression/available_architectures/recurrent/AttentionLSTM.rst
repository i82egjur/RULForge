Overview
--------

Learns sensor relevance before recurrence and then attends to the resulting sequence using decoder state. The decoder is part of inference and provides the representation for the scalar readout.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/lstm-attention.svg
   :alt: Sensor window. Sensor feature attention → LSTM sequence and states → Additive attention decoder → Linear RUL head
   :class: model-architecture

Default components include :doc:`encoder (lstm_state) </components/encoders/recurrent/LSTMEncoder>`, :ref:`regressor (linear) <api-linear>`, :doc:`decoder (seq2seq_lstm) </components/decoders/recurrent/Seq2SeqDecoder>`.

Mathematical formulation
------------------------

The decoder forms a weighted sum :math:`c=\sum_t a_t h_t` with weights from additive attention over encoder outputs. The raw state path is required by the decoder even when a projector is replaced.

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

   model = DirectRegression(architecture='attention', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

No unique source publication identified for the assembled attention model.

References
----------

A model-specific publication has not been established. See `Journal article <https://doi.org/10.1162/neco.1997.9.8.1735>`__.
