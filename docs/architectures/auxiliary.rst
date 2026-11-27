Auxiliary components
====================

These components handle projection, latent dynamics, branch scoring or paired operations inside compatible presets.

.. _auxiliary-gaussian_latent_mlp:

gaussian_latent_mlp
-------------------

Parameterizes SAM's latent prior or posterior with a Gaussian MLP. :ref:`GaussianNet <impl-rulforge.architectures.regressors.gaussian.GaussianNet>`.

.. _auxiliary-koopman_projection:

koopman_projection
------------------

Maps latent coordinates to observables before dynamics fitting. :ref:`LatentProjection <impl-rulforge.architectures.components.koopman.LatentProjection>`.

.. _auxiliary-koopman_operator:

koopman_operator
----------------

Advances the observable vector through learned latent dynamics. :ref:`KoopmanOperator <impl-rulforge.architectures.components.koopman.KoopmanOperator>`.

.. _auxiliary-conditioned_koopman:

conditioned_koopman
-------------------

Builds an operator conditioned on the encoded state. :ref:`ConditionedOperator <impl-rulforge.architectures.components.koopman.ConditionedOperator>`.

.. _auxiliary-contrastive_projection:

contrastive_projection
----------------------

Projects recurrent embeddings for contrastive comparisons. :ref:`ProjectionHead <impl-rulforge.architectures.components.projection.ProjectionHead>`.

.. _auxiliary-pair_encoder:

pair_encoder
------------

Applies a shared encoder to paired windows and measures latent distance. :ref:`PairEncoder <impl-rulforge.architectures.compositions.PairEncoder>`.

.. _auxiliary-discriminator:

discriminator
-------------

Scores observed, censored or generated windows in the adversarial procedure. :ref:`RULDiscriminator <impl-rulforge.architectures.discriminator.RULDiscriminator>`.
