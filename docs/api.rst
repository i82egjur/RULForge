API Reference
=============

Experiments and discovery
-------------------------

.. automodule:: rulforge
   :members:
   :imported-members:

.. automethod:: rulforge.evaluation.evaluator.Evaluator.evaluate

Architecture and objective builders
-----------------------------------

.. autofunction:: rulforge.architectures.build_encoder
.. autofunction:: rulforge.architectures.build_regressor
.. autofunction:: rulforge.architectures.build_decoder
.. autofunction:: rulforge.losses.build_loss

Data and training lifecycle
---------------------------

.. autofunction:: rulforge.data.load_partitions
.. autofunction:: rulforge.data.loading.segment_series_xy
.. autoclass:: rulforge.data.SensorPartitions
.. autoclass:: rulforge.data.TrajectoryMetadata
.. autoclass:: rulforge.data.FeatureExtractor
   :members: output_shape, output_channels, output_length

.. autoclass:: rulforge.trainers.BaseTrainer
   :members: fit, pretrain, fine_tune, predict, evaluate, save_checkpoint

.. autoclass:: rulforge.trainers.Stage
.. autoclass:: rulforge.trainers.LoaderPartitions

.. toctree::
   :maxdepth: 1

   implementations
   references
