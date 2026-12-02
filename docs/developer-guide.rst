.. meta::
   :description: Extend RULForge with a predictor or a compatible neural component.

Developer Guide
===============

See the :download:`contribution guide </../CONTRIBUTING.md>` for local checks
and contribution workflow.

Implement a custom method
-------------------------

A baseline estimator can share the feature-only prediction and metric
contracts without joining the internal trainer or registry. This example
learns the mean training RUL and predicts that value for each input window.
Its score gives a check against which a learned model can be compared under
the same split.

.. literalinclude:: getting-started/examples/custom_method.py
   :language: python

Implement a custom component
----------------------------

The :ref:`quickstart composition example <quickstart-injection>` shows the
boundary between a temporal encoder and a scalar RUL head. An encoder that
supplies a vector per observation must expose the vector width expected by the
head. A sequence encoder needs a projector that converts its time-indexed
outputs to that vector before applying a vector head.
