Parameter selection and optimization
====================================

Joint training
--------------

The ordinary parameter selection includes the prediction path. End-to-end
objectives such as :doc:`/catalogs/models/rvae` additionally update the
reconstruction path. A stage with a restricted selection updates only the
parameters assigned to its optimizer. Freezing also matters for dropout and
normalization behaviour during a training stage.

Transfer and readout training
-----------------------------

* :doc:`/catalogs/models/cnn_autoencoder` copies the encoder from paired
  reconstruction into the point predictor. :doc:`/catalogs/models/ssl`
  shares its pretrained encoder with the supervised stage.
* :doc:`/catalogs/models/cvae` copies the reconstruction encoder into the
  labelled branch and trains the downstream recurrent head with both
  representations frozen.
* :doc:`/catalogs/models/rbm` transfers only the first convolutional
  filters and hidden biases from the RBM.
* :doc:`/catalogs/models/contrastive_loss` rebuilds the downstream readout
  and uses a scheduled transition from a frozen encoder to joint updating.
* :doc:`/catalogs/models/statistical-pseudo-labels` trains a teacher and
  then uses its predictions as targets for an independently initialized
  student.

Optimizer steps
---------------

Standard optimization clears gradients, differentiates the stage loss, clips
gradients when configured and steps the optimizer. Scheduler timing depends
on the configured policy. A scheduled head/encoder strategy can give each
component an independent optimizer without changing the representation
contract. The :doc:`adversarial protocol <protocols/adversarial_censoring>`
alternates component-specific updates for the discriminator and optional
generator.

Risk-set methods and DeepHit differentiate cohort objectives.
``batch_size`` limits a forward chunk in that path. Marginal survival
likelihoods optimize batches of windows with asset weights. See
:doc:`/survival` for sampling and normalization.
