Architectures
=============

An encoder maps a prepared sensor window to a latent representation. A
regressor maps that representation to RUL, predictive distribution parameters
or related targets. A decoder reconstructs a signal, generates a conditioned
window or participates in prediction, depending on the protocol.

The tables and constructor signatures follow :func:`rulforge.component_catalog`.
A matching representation is necessary. Input geometry, stage operands and
prediction semantics must also agree. ``B`` is batch size, ``T`` is time,
``C`` is the number of sensor channels and ``D`` is latent width.
The standalone builders accept a registry name or a mapping with ``name``
and ``hyperparameters``. In an experiment, the assembler supplies runtime
geometry from the data and preceding components.

.. toctree::
   :maxdepth: 1

   encoders
   regressors
   decoders
   auxiliary
