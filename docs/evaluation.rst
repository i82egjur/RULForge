Evaluation
==========

Use ``run.evaluate()`` to score the experiment's test split, or pass the
result of ``run.predict()`` as ``prediction=`` to reuse the same forecast.
Set ``validation=True`` to select the validation split. Select metrics
through ``evaluation.metrics`` in the experiment configuration or
``metrics=`` at evaluation time. To score external predictions, call
:func:`rulforge.evaluate_predictions`.

.. code-block:: python

   from rulforge import evaluate_predictions

   report = evaluate_predictions(
       [10, 25],
       distribution={"kind": "gaussian", "mean": [11, 23], "std": [1.5, 2.0]},
       metrics=["rmse", "nll", "picp", "triplet_accuracy"],
   )
   assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"
   assert report["metrics"]["representation"]["triplet_accuracy"]["value"] is None

Prediction inputs
-----------------

Pass aligned targets in dataset units with shape ``(N,)`` or ``(N, 1)``.
An available predictive mean takes precedence over an explicit point
prediction. A probabilistic forecast may expose only ``distribution`` alongside
``y_true``. Use ``distribution`` with one of these formats.

.. list-table::
   :header-rows: 1

   * - Kind
     - Fields
   * - ``gaussian``
     - ``mean`` and positive ``std`` with one entry per observation.
   * - ``gaussian_mixture``
     - Aligned ``loc`` and positive ``scale`` arrays shaped (components, N). Components have equal weight.
   * - ``samples``
     - ``samples`` shaped (draws, N).
   * - ``quantiles``
     - Increasing ``levels`` and noncrossing ``quantiles`` shaped (levels, N). A supplied ``mean`` can support point scores. Otherwise the evaluator integrates the quantile curve when endpoints are 0 and 1.
   * - ``interval``
     - Aligned ``lower``, ``upper`` and the supplied ``confidence``. An optional ``mean`` supports point scores.

Representation metrics use a ``(N, latent_features)`` matrix. They use
timestamps or observed RUL as reference coordinates and exclude rows marked
censored. Supply trajectory IDs for intra- and inter-trajectory scopes.
Trustworthiness requires enough eligible neighbours. These metrics describe
the geometry of latent representations, including the representation
concordance index.

Reports and availability
------------------------

Each requested metric reports a value, status and reason. Unsupported
prediction formats, missing operands, dataset protocol requirements or
degenerate data can make a metric unavailable. Such entries use ``None``
in Python and ``null`` in strict JSON. An invalid input shape, unknown metric
or invalid setting raises an error. The shared evaluator also reports
accuracy and Brier score for named binary auxiliary predictions when
aligned event labels and probabilities are supplied.

Use ``output_path=`` with a new file path to write a report. Choose
``evaluation_parameters`` for interval confidence, calibration and latent
pairing, or set the corresponding experiment parameters under
``evaluation.parameters``. The default confidence is 0.90. An explicit
interval is used at its supplied confidence. Predictive quantiles must
cover the requested interval levels. A Gaussian approximation is opt-in
at the evaluator level; individual presets can enable it in their default
settings. See :doc:`training/uncertainty` for mixture moments.

.. include:: _generated/metrics.inc
