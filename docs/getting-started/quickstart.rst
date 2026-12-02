Quickstart
==========

After :doc:`installation`, download and run either script from any directory.

- :download:`direct_regression.py <examples/direct_regression.py>`
- :download:`custom_components.py <examples/custom_components.py>`

Fit and evaluate a point estimator
----------------------------------

Each synthetic asset has a feature array with shape
``(windows, time, channels)`` and one target per window. Targets correspond
to the end of each window. Training and evaluation use separate assets.

.. literalinclude:: examples/direct_regression.py
   :language: python

:class:`~rulforge.methods.DirectRegression` returns the predicted RUL under
``y_pred``. Call ``predict(X_test)`` for point forecasts and
``evaluate(X_test, y_test)`` for a metric report.

.. _quickstart-injection:

Inject components
-----------------

The :class:`~rulforge.components.encoders.LSTMEncoder` emits an eight-element vector
per window. Use a :class:`~rulforge.components.regressors.MLPHead` that accepts that
width and returns one RUL estimate per window.

.. literalinclude:: examples/custom_components.py
   :language: python

For raw histories and dataset splits, see the :doc:`notebooks` page.
For probabilistic forecasts and other methods, see :doc:`usage-examples`.
