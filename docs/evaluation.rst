Evaluation
==========

Supply observed test RUL to ``predict``, then pass its result to the evaluator.

.. code-block:: python

   from rulforge import evaluate_predictions

   forecasts = model.predict(X_test, y_test)
   report = evaluate_predictions(**forecasts, metrics=["rmse"])

The :doc:`metric-catalog` describes point, probabilistic, and
representation metrics. Select a metric that matches the model's outputs.

MSE, RMSE and MAE use the same point-error computations as the training
losses. RMSE takes the square root after aggregating all residuals in the
split. Gaussian and empirical CRPS reuse the training score definitions.
Gaussian NLL shares the Gaussian density calculation, including the
variance-floor option used by the BayesRUL reference score. The Gaussian
mixture NLL scores the marginal density across equally weighted components.
See :ref:`loss-mse`, :ref:`loss-mae`, :ref:`loss-gaussian_crps` and
:ref:`loss-gaussian_nll`.

.. dropdown:: Metric details

   .. autofunction:: rulforge.evaluate_predictions
      :noindex:

.. dropdown:: Event-time evaluation

   :doc:`survival` describes support for survival concordance, IPCW integrated
   Brier score, censored NLL and observed-failure metrics. Pass the prediction
   dictionary directly to ``evaluate_predictions`` to keep the censoring mask
   and landmark metadata.

Benchmark scores
----------------

NASA and PHM 2012 metrics require an explicit scoring protocol in dataset
metadata, for example ``dataset={"name": "FD001", "protocol": "nasa"}``. A dataset name alone
provides a report label.


Aggregation and unavailable values
----------------------------------

Training scores reduce on each optimizer batch using the selected objective
and any training normalization. Reporting MSE and RMSE reduce over aligned
observations in original units. In particular, RMSE roots the global mean
squared residual. An arithmetic mean of per-batch roots generally differs.
Point, interval and ordinary survival CRPS metrics score the observed
failures where applicable. Censored survival NLL and IPCW metrics use
follow-up and event information.

The evaluator records unavailable or undefined results as NaN with status and
reason. The JSON interface converts non-finite values to null. Use the
registered input contracts to interpret coverage, width, calibration and
representation scores. Reporting metrics can use NumPy, sorting, rank
comparisons and censoring estimates, and do not provide a differentiable
training interface.

.. toctree::
   :maxdepth: 1

   metric-catalog
