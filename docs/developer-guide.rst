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

Release API and documentation checks
------------------------------------

The versioned ``public_api.json`` records canonical exports and live
signatures. After reviewing an intentional public change, regenerate the
manifest before rebuilding the component catalogue and compatibility
matrix. CI compares these files against the live package and configuration.

Python blocks in a documentation page share state in source order. The
validator also checks tutorial scripts, notebook cells, doctests, and the
README. A standalone block can opt into a fresh namespace with an
``example-policy: STANDALONE`` comment before its directive. Mark examples
of internal builders with ``DEVELOPMENT`` and give the reason. External
data and optional runtime requirements must use the corresponding explicit
skip policy and identify what is needed. The installed-package report
records the outcome of every block and included source.
