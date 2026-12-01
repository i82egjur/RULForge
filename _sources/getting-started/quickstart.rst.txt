Quickstart
==========

After :doc:`installation`, run the examples below in the same Python session.

Fit and evaluate a point estimator
----------------------------------

Each synthetic asset has a feature array with shape
``(windows, time, channels)`` and one target per window. Targets correspond
to the end of each window. Training and evaluation use separate assets.

.. literalinclude:: examples/direct_regression.py
   :language: python

:class:`~rulforge.methods.DirectRegression` returns the predicted RUL under
``y_pred``. Passing observed targets to ``predict`` aligns them with
the predictions for :func:`~rulforge.evaluate_predictions`.

.. _quickstart-injection:

Inject components
-----------------

The :class:`~rulforge.components.LSTMEncoder` emits an eight-element vector
per window. Use a :class:`~rulforge.components.MLPHead` that accepts that
width and returns one RUL estimate per window.

.. literalinclude:: examples/custom_components.py
   :language: python

For raw histories and dataset splits, see the :doc:`notebooks` page.
For probabilistic forecasts and other methods, see :doc:`usage-examples`.
