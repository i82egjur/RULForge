API Reference
=============

Use the searchable canonical entries for :doc:`models <catalogs/models>`,
:doc:`architectures <architectures/index>` and :doc:`losses <losses/index>`.
Public methods, constructor defaults and implementation source links appear
at their defining entries.

Architecture contracts
----------------------

.. autoclass:: rulforge.architectures.encoders.BaseEncoder

.. autoclass:: rulforge.architectures.projector.BaseProjector

.. autoclass:: rulforge.architectures.projector.MaskedLSTMOutput
   :members: aligned_sequence

.. autoclass:: rulforge.architectures.regressors.BaseRegressor

.. autoclass:: rulforge.architectures.decoders.BaseDecoder

.. autoclass:: rulforge.losses.BaseLoss

Data and discovery
------------------

.. autoclass:: rulforge.data.SensorPartitions
   :members: evaluation_metadata, complete_trajectories, training_label_scale

.. autoclass:: rulforge.data.SurvivalTarget
   :members: from_endpoint

.. autoclass:: rulforge.data.TrajectoryMetadata
   :members: validate

.. autoclass:: rulforge.data.FeatureExtractor
   :members: forward, output_shape, output_channels, output_length, patch_end_values, patch_padding_mask

.. autofunction:: rulforge.model_catalog

.. autofunction:: rulforge.component_catalog

.. autofunction:: rulforge.available_models

.. autofunction:: rulforge.available_training_protocols

The protocol discovery function includes internal plans. The
:doc:`training/protocols` catalogue describes those used by public estimators.

.. autofunction:: rulforge.available_pretraining_losses

.. autofunction:: rulforge.available_regression_losses

.. autofunction:: rulforge.available_losses

Training contracts
------------------

.. autoclass:: rulforge.training.BaseTrainer
   :members: fit, pretrain, fine_tune, predict, save_checkpoint, load_checkpoint

.. autoclass:: rulforge.training.Stage

.. autoclass:: rulforge.training.LoaderPartitions

Prediction and evaluation
-------------------------

.. autoclass:: rulforge.inference.survival.SurvivalDistribution
   :members: survival, cdf, hazard, cumulative_hazard, density, event_mass, tail_mass, risk_score, mean, restricted_mean, median, quantiles, interval

.. autofunction:: rulforge.evaluate_predictions

.. autofunction:: rulforge.available_metrics

.. autoclass:: rulforge.Evaluator
   :members: evaluate
