Loss Functions
==============

Pretraining objectives learn structure in sensor windows, time gaps, latent
coordinates or paired views. Regression objectives fit RUL forecasts or
participate in a joint prediction stage. The same implementation can serve
both purposes. Both indexes link to the shared :doc:`objective definitions <objectives>`.

An experiment accepts a loss identifier or a mapping with ``name`` and
``hyperparameters`` in an existing loss slot. The protocol supplies the
operands, and an optimization stage requires a scalar reduction. Calling
:func:`rulforge.losses.build_loss` directly also supports unreduced outputs
where the objective offers them.

.. toctree::
   :maxdepth: 1

   pretraining
   regression

.. toctree::
   :hidden:

   objectives
