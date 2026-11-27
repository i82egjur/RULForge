Fine-tuning policies
====================

Generic modular composition accepts ``joint`` and ``frozen`` in
``training.fine_tuning``. Presets select the other policies together with
the stage plans and optimizers that use them.

.. _policy-joint:

Joint — ``joint``
-------------------

The downstream optimizer receives all currently trainable predictor
parameters. After modular reconstruction this updates the shared encoder
and RUL head together. The reconstruction decoder lies outside that predictor.

.. _policy-frozen:

Frozen encoder — ``frozen``
----------------------------

Disable encoder gradients and select only the head parameters for
downstream optimization. Modular reconstruction also keeps the frozen
encoder in evaluation mode during head fit. The original CVAE variant
copies the unlabelled encoder into the labelled branch and trains its GRU
readout on frozen intermediate features.

.. _policy-selected:

Selected modules — ``selected``
--------------------------------

Use the modules selected by the preset and freeze modules explicitly
designated by the stage. In the revised CVAE, downstream fitting updates the
labelled encoder and LSTM head after transfer. The decoder and unlabelled
encoder stay outside the regression optimization.

.. _policy-progressive:

Progressive unfreezing — ``progressive``
------------------------------------------

Start each epoch by freezing encoder parameters, then enable the blocks whose
one-based milestones have been reached. The optimizer already holds the
model parameters. The ordinal procedure supplies the schedule for its final
regression stage.

.. _policy-contrastive_readout:

Contrastive readout — ``contrastive_readout``
----------------------------------------------

Start with a fresh head and a frozen encoder. Once the one-based epoch
exceeds ``unfreeze_epoch`` the encoder enters training mode and can receive
gradients. The existing optimizer still contains only the readout, so
downstream updates remain head-only.

.. _policy-scheduled_readout:

Scheduled readout — ``scheduled_readout``
-------------------------------------------

Use separate readout and encoder optimizers. The encoder first remains
frozen. After ``unfreeze_epoch`` it can update and its learning rate follows
the configured step and decay, capped by the readout learning rate.
