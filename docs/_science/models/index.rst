Import estimators from ``rulforge.methods``. Start with the
:doc:`DirectRegression fit and prediction example </models/direct_regression/deterministic/DirectRegression>`
for named architectures and component injection.

.. _sensor-inputs:

Sensor inputs
-------------

A labelled split is a pair ``(features, targets)``. Both values can be lists
ordered by asset. Each pre-windowed feature array has shape
``(windows, time, channels)``, with one target per window. A single 3-D
array is accepted as one trajectory. Supply one 2-D array per asset for
raw sensor histories, and set ``window_size`` in the model constructor.
The model aligns each window with the RUL at its endpoint.

.. code-block:: python

   from rulforge.methods import DirectRegression

   # Each load_split call returns separate arrays for each asset.
   X_train, y_train = reader.load_split("dev")
   X_val, y_val = reader.load_split("val")
   X_test, y_test = reader.load_split("test")

   model = DirectRegression(model='lstm')
   model.fit(X_train, y_train, validation_data=(X_val, y_val))
   forecast = model.predict(X_test, y_test)

The reader can come from `rul_datasets
<https://github.com/tilman151/rul-datasets>`_ or your own data pipeline.
Use the same window geometry and sensor ordering across splits. A single
terminal test target per asset selects the asset's final window.

For methods with an input-only stage, pass ordered sensor arrays through
``unlabelled``. Their time gaps use window indices where the original
sampler uses elapsed steps. CBHRL uses observed RUL differences and
requires labels for its representation stage.

RVAE and KoopmanVAE accept one Boolean censoring mask per trajectory,
with one entry per window. Their RUL objective uses only observed windows.
A masked training window may have a missing RUL value.
SRGAN accepts whole-trajectory masks and uses its censoring-aware
training objective. Masks refer to the windows after any raw-input
windowing. Use ``SensorPartitions`` when supplying explicit split metadata.

.. dropdown:: Advanced configuration

   ``validation_data=(X_val, y_val)`` provides a separate validation split.
   When omitted, the fit uses the training observations for validation.
   ``test_data=(X_test, y_test)`` stores a test split for ``predict()``.
   For independent prediction, call ``predict(X_test)`` or
   ``predict(X_test, y_test)``. Use ``terminal=True`` to score the last
   window of each supplied trajectory.

SAM-SVAE accepts targets at every step of a pre-windowed sequence,
with shape ``(windows, time)``. With raw histories, the model uses the
aligned targets at each step. With endpoint-only targets on pre-windowed
sequences, the existing sampler reconstructs earlier targets at unit intervals.


.. _evaluate-models:

Evaluation
----------

Supply observed test RUL to ``predict`` and pass the returned mapping to the
evaluator. Choose metrics that match the available outputs.

.. code-block:: python

   from rulforge import evaluate_predictions

   forecasts = model.predict(X_test, y_test)
   report = evaluate_predictions(**forecasts, metrics=["rmse"])

Use ``rmse``, ``mae`` or ``mse`` for point estimates. Probabilistic
forecasts support ``crps`` and other distribution-specific metrics.
RMSE roots the mean squared residual over aligned observations in the
original units. NASA and PHM 2012 scores require a dataset protocol, such as
``dataset={"name": "FD001", "protocol": "nasa"}``.
The :doc:`Survival guide </models/survival/index>` describes censoring-aware
scores.

.. autofunction:: rulforge.evaluate_predictions

Data contracts
--------------

.. autoclass:: rulforge.data.SensorPartitions

.. autoclass:: rulforge.data.FeatureExtractor
   :members: output_shape
