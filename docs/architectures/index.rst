Architectures
=============

An encoder produces features from the sensor window. A projector can change
their geometry or select a readout. Regressors use the resulting features
for prediction. Decoders produce reconstructed signals, or a task-specific
readout where the model explicitly uses an encoder–decoder architecture.

The shared layers under ``rulforge.architectures.components`` implement
attention, dense projections, layout and initialization primitives, and
Flipout. Model-owned components implement specialized operations such as
graph message passing, sequential latent inference, and Koopman transitions.
Their roles are described in the corresponding model pages.

.. toctree::
   :maxdepth: 1

   encoders
   projectors
   regressors
   decoders
