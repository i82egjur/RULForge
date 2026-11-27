Training and Fine-tuning
========================

**Supervision** describes the information available for learning. Complete
histories supply observed RUL. A censored training history ends before failure
and can contribute elapsed time, ordering, reconstruction targets or an
explicit censoring term when the sampler and objective support it. An
unlabelled window can supply its own reconstruction target.

A **training protocol** specifies the stages, batches, losses and transfers.
A **fine-tuning policy** selects which parameters the downstream optimizer
updates and when those updates begin. The same reconstruction protocol
can use a frozen or jointly trained encoder downstream.

.. code-block:: text

   Unlabelled windows -> encoder + decoder -> reconstruction loss
                            |
                     shared encoder weights
                            |
   Labelled windows   -> encoder + RUL head -> regression loss
                            |         |
                            +---------+-----> prediction

:class:`rulforge.trainers.BaseTrainer` exposes ``fit()`` for the full stage
plan and ``pretrain()`` and ``fine_tune()`` for separate execution. In a
joint protocol the combined objective runs in one stage. Check each protocol
before calling the stage methods independently.

.. toctree::
   :maxdepth: 1

   protocols
   fine-tuning
   uncertainty
