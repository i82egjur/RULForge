Getting Started
===============

Choose a :doc:`predefined model <catalogs/models>` to run a complete RUL
methodology. Use :doc:`modular composition <architectures/index>` to
compare encoders, prediction heads and objectives.

Workflow A — fit a predefined model
------------------------------------

This example uses small independent synthetic trajectories. Each contains
eight ordered windows, each with six time steps and three sensor channels.
Use the same public call with ``"FD001"`` as the second argument and omit
``partitions=data`` to load the installed C-MAPSS FD001 dataset.

.. code-block:: python

   import numpy as np
   from rulforge import experiment
   from rulforge.data import SensorPartitions

   rng = np.random.RandomState(17)
   windows = [rng.normal(size=(8, 6, 3)).astype(np.float32) for _ in range(4)]
   targets = [np.arange(7, -1, -1, dtype=np.float32)]
   data = SensorPartitions(
       ([windows[0]], targets), ([windows[1]], targets), ([windows[2]], targets),
       pretraining=[windows[3]],
   )
   run = experiment(
       "stacked-lstm-mlp", partitions=data, device="cpu",
       overrides={"epochs": 1, "batch_size": 4},
   )
   run.fit()
   forecast = run.predict()
   report = run.evaluate(prediction=forecast, metrics=["rmse"])
   assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"

The forecast is aligned with observed RUL in dataset units. The evaluation
report groups metrics and includes their availability. See
:doc:`data` for dataset paths, preprocessing and split contracts.

Workflow B — compose a supervised predictor
---------------------------------------------

Reuse ``data`` from Workflow A. Select an encoder that returns a vector and
a point head that accepts it. The supervised protocol optimizes both
modules with observed RUL as the target.

.. code-block:: python

   spec = {
       "epochs": 1,
       "batch_size": 4,
       "architectures": {
           "encoder": {
               "name": "stacked_lstm",
               "hyperparameters": {"hidden_sizes": [5, 4], "dropout": 0.0},
           },
           "regressor": {"name": "mlp", "hyperparameters": {"hidden_dims": [6]}},
       },
       "training": {"protocol": "supervised"},
       "losses": {"supervised": "mse"},
       "evaluation": {"metrics": ["rmse"]},
   }
   run = experiment("modular", partitions=data, overrides=spec, device="cpu")
   run.fit()
   report = run.evaluate(prediction=run.predict())
   assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"

Add a decoder and reconstruction pretraining
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The input-only pool supplies sensor reconstruction targets. Set
``fine_tuning`` to ``frozen`` to fit the head while keeping the trained
encoder fixed. Use ``joint`` to update it alongside the head.
Here ``fit()`` would perform both stage calls in order.

.. code-block:: python

   reconstruction = dict(
       spec,
       pretrain_epochs=1,
       training={"protocol": "window_reconstruction", "fine_tuning": "frozen"},
       architectures=dict(
           spec["architectures"],
           decoder={
               "name": "recurrent",
               "hyperparameters": {"num_layers_lstm": 1, "num_hidden_lstm": 5},
           },
       ),
       losses=dict(spec["losses"], pretraining="mse"),
   )
   run = experiment("modular", partitions=data, overrides=reconstruction, device="cpu")
   run.pretrain()
   run.fine_tune()
   assert run.evaluate()["metrics"]["deterministic"]["rmse"]["status"] == "ok"

Prediction uses the encoder and head. The decoder is used in the
reconstruction stage. Use matching window geometry across training pools.

Swap the head and select metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Gaussian head returns conditional mean and standard deviation. Change
the loss with the head and request metrics that can score both point
forecasts and predictive distributions.

.. code-block:: python

   gaussian = dict(
       reconstruction,
       architectures=dict(reconstruction["architectures"], regressor="positive_gaussian"),
       losses=dict(reconstruction["losses"], supervised="gaussian_nll"),
       evaluation={"metrics": ["rmse", "nll"]},
   )
   run = experiment("modular", partitions=data, overrides=gaussian, device="cpu")
   run.fit()
   forecast = run.predict()
   assert (forecast["distribution"]["std"] > 0).all()
   report = run.evaluate(prediction=forecast)
   assert report["metrics"]["probabilistic"]["nll"]["status"] == "ok"

To compare point heads, set ``regressor="linear"`` in the supervised
configuration and keep the MSE objective.

Discover components and inspect settings
-----------------------------------------

.. code-block:: python

   from rulforge import (
       available_architectures, available_models, available_training_protocols,
       component_catalog, load_config, model_catalog,
   )

   print(available_models())
   print(available_architectures("encoder"))
   print(available_training_protocols(modular_only=True))
   print(component_catalog("regression_losses")["gaussian_nll"])
   print(tuple(model_catalog("rvae")["variants"]))
   assert load_config("rvae_nahuel", "FD001") == load_config(
       "rvae", "FD001", variant="latent-kl-readout",
   )
   resolved = load_config("modular", overrides=gaussian)

``load_config`` checks constructor options, representation compatibility,
the decoder contract and the operand group of each loss. For example,
a GRU head requires a sequence and cannot consume a stacked LSTM vector.
Geometry is checked again against the actual prepared data during assembly.

Settings merge shared defaults, preset defaults, shared dataset settings,
method-specific dataset settings and your overrides, in that order.
Pass a mapping or a saved JSON object to ``overrides``.
Save a fitted experiment with ``run.save_checkpoint(path)`` and restore it
with :func:`rulforge.load_model`. Supply the partitions and injected components
again when they were supplied at construction.
