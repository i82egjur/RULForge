Overview
--------

Fit one point estimate of remaining useful life per sensor window. Choose a
:ref:`complete architecture <direct-regression-architectures>`
by name to use its input preparation and training defaults, or supply an
initialized PyTorch module that maps windows to scalar predictions.

.. _direct-regression-selection:

Component injection
-------------------

For a composed predictor, provide an encoder and, optionally, a projector
and regressor. The projector sits between the encoder and the regressor
and can select a recurrent state, pool a sequence, or apply an ordered
transformation. Match the encoder output kind and width to the next
component's input. See :doc:`Projectors </components/projectors/index>`
for selection rules.

.. code-block:: python

   import numpy as np
   from rulforge.components.encoders import LSTMEncoder
   from rulforge.components.regressors import MLPHead
   from rulforge.components.networks import LSTM
   from rulforge.methods import DirectRegression

   rng = np.random.default_rng(4)
   X = [rng.normal(size=(n, 12, 3)).astype("float32") for n in (8, 10)]
   y = [np.arange(n - 1, -1, -1, dtype="float32") for n in (8, 10)]
   options = dict(epochs=1, batch_size=4, device="cpu")

   named = DirectRegression(architecture="lstm", **options).fit(X, y)
   predictions = named.predict(X, terminal=True)["y_pred"]

   injected = DirectRegression(architecture=LSTM(input_size=3), **options).fit(X, y)
   composed = DirectRegression(
       encoder=LSTMEncoder(3, hidden_dim=8),
       regressor=MLPHead(8, (4,)),
       **options,
   ).fit(X, y)
   assert predictions.shape == (2,)
   assert injected.predict(X, terminal=True)["y_pred"].shape == (2,)
   report = named.evaluate(X, y, metrics=["rmse"])
   assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"
   assert composed.predict(X, terminal=True)["y_pred"].shape == (2,)

Training and prediction
-----------------------

Fit on observed RUL. Named architectures select their objective, including
any applicable graph penalties. A custom optimizer, scheduler or gradient
clipping policy can be injected through ``optimization`` using
:doc:`Standard </components/training/Standard>`.

Supply pre-windowed ``(windows, time, channels)`` arrays in chronological
order, or pass raw sensor histories and set ``window_size`` in the
constructor. Point forecasts provide ``y_pred`` in the original target
units. The :ref:`evaluation example <evaluate-models>` shows how to
score predictions with aligned targets.

Component contracts and configuration
-------------------------------------

- **Default composition.** :ref:`StackedLSTM <api-StackedLSTM>` (``stacked_lstm``) with its original
  readout, :ref:`MLPHead <api-MLPHead>` (``mlp``), squared-error training and RMSE validation.
- **Registered alternatives.** Try :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) or :ref:`PooledConv <api-PooledConv>`
  (``pooled_conv``) for vector output, or :ref:`linear <api-linear>` (``linear``) for a point
  head. See :ref:`ProjectorPipeline <api-ProjectorPipeline>` for registered stages and their input kinds.
  Use a vector readout before a vector-to-point head.
- **User-supplied components.** Pass initialized PyTorch modules with matching
  kinds and widths. For a complete object, use ``architecture=`` on its own.
- **Training and inference.** Point objectives can be selected in the appropriate
  ``configuration["losses"]`` slots, such as :ref:`MAELoss <api-MAELoss>`
  for modular supervision. Use :ref:`Joint <api-Joint>` to train the composed network by default. Set
  ``configuration={"training": {"fine_tuning": "frozen"}}`` to use
  :ref:`Frozen <api-Frozen>` and fit only the composed point head. Use :ref:`Standard <api-Standard>` or a policy with
  ``configure`` and ``update`` via ``optimization=``. Use :ref:`AE <api-AE>` for a
  reconstruction pretraining workflow.
