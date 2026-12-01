Usage Examples
==============

Use the :doc:`FD001 walkthrough <fd001>` to compare point, Gaussian,
reconstruction and semi-supervised estimators on run-to-failure data.
The :doc:`quickstart` introduces component composition.

Censored trajectory handling
----------------------------

At a common landmark, each asset supplies a sensor window ending at that
landmark. The observation endpoint is the last confirmed cycle. An event
indicator of 1 records a failure at the endpoint. An indicator of 0 records
right censoring and contributes the probability of surviving beyond the
observed residual duration. The held-out asset has a distinct identifier.

.. literalinclude:: examples/censoring.py
   :language: python

See the :doc:`survival guide </models/survival/index>` for method-specific
cohort restrictions and evaluation metrics.
