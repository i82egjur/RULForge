Public API reference
====================

The :doc:`method catalogue </models/index>` links estimator constructors,
input contracts, and method-specific predictions. The
:doc:`component catalogue </components/index>` covers composition,
optimization, and evaluation.

A backbone transforms windows into learned features for a prediction head.
An encoder maps inputs to a representation and can be trained as part of a
standalone reconstruction or representation objective. A feature extractor
computes input features such as patch statistics before the encoder. A
regressor maps the resulting representation to a point or distributional
output. Model pages specify which outputs the next component accepts.

Component implementations accept sensor windows in (batch, time, channels).
An external encoder can provide ``output_kind`` and a positive
``output_size`` without inheriting a RULForge class. If it uses
``input_layout="channel_first"``, inject it at a consumer that documents
layout adaptation or wrap it in a PyTorch module that transposes its input.
An external projector or head can declare its accepted representation and
width. See the :doc:`extension contracts </components/contracts/index>`.

The :doc:`encoder catalogue </components/encoders/index>` distinguishes vector
and temporal representations, recurrent state, native directional GRU
readouts, independent directional streams, and convolutional feature maps.
Gaussian location with scale, Gaussian location with log variance, temporal
diffusion and Bayesian weight draws are separate output contracts. Estimator
composition checks the declared contracts before optimization.

.. autofunction:: rulforge.losses.available_losses

.. autofunction:: rulforge.available_losses

.. autofunction:: rulforge.losses.build_loss

Registry discovery
------------------

.. autofunction:: rulforge.available_methods

.. autofunction:: rulforge.method_catalog

.. autofunction:: rulforge.complete_architectures

.. autofunction:: rulforge.reconstruction_architectures

.. autofunction:: rulforge.component_catalog

.. autofunction:: rulforge.available_training_protocols

.. autofunction:: rulforge.available_pretraining_losses

.. autofunction:: rulforge.available_regression_losses

Evaluation and trajectory metadata
----------------------------------

.. autofunction:: rulforge.available_metrics

.. autoclass:: rulforge.Evaluator
   :members: evaluate, available_metrics

.. autoclass:: rulforge.data.TrajectoryMetadata
   :members: validate
