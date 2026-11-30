Learning and Training
=====================

Call ``fit`` with aligned external data. The model's learning protocol defines
the stages, declared targets and transferable state. Architecture controls the
forward graph, while the supervision regime describes which targets are
available in each stage. For instance, :doc:`/catalogs/models/contrastive_loss`
uses learned representations and labels in both stages.

A training stage selects parameters, creates an optimizer and evaluates its
own criterion. Use separate validation trajectories for checkpoint and early
stopping decisions. Without a validation split, many point models fall back
to training observations. ``history`` provides scores recorded by each stage.

.. toctree::
   :maxdepth: 1

   protocols
   fine-tuning
   parameter-selection
   optimization
