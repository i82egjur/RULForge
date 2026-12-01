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

.. autofunction:: rulforge.losses.available_losses

.. autofunction:: rulforge.losses.build_loss

Registry discovery
------------------

.. autofunction:: rulforge.available_methods

.. autofunction:: rulforge.method_catalog

.. autofunction:: rulforge.complete_architectures

.. autofunction:: rulforge.component_catalog

.. autofunction:: rulforge.available_training_protocols

Evaluation and trajectory metadata
----------------------------------

.. autoclass:: rulforge.Evaluator
   :members: evaluate, available_metrics

.. autoclass:: rulforge.data.TrajectoryMetadata
   :members: validate

Implement a custom method
-------------------------

A baseline estimator can share the feature-only prediction and metric
contracts without joining the internal trainer or registry. This example
learns the mean training RUL and predicts that value for each input window.
Its score gives a check against which a learned model can be compared under
the same split.

.. literalinclude:: examples/custom_method.py
   :language: python
