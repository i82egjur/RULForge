.. meta::
   :description: RULForge is a PyTorch library for remaining useful life estimation from sensor windows and asset trajectories.

.. container:: rulforge-wordmark

   .. raw:: html

      <svg class="rulforge-mark" viewBox="0 0 32 32" width="48" height="48" aria-hidden="true">
        <path d="M16 3L28 27H4Z M16 3V10" fill="none" stroke="currentColor" stroke-width="2"/>
        <path d="M16 10L8 27H16Z" fill="currentColor" opacity=".22"/>
        <path d="M16 10L24 27H16Z" fill="currentColor" opacity=".42"/>
      </svg>

   **RULForge** |rulforge-version|

A PyTorch Library for Remaining Useful Life Estimation
======================================================

.. rst-class:: rulforge-tagline

Modular, Methodologically Diverse and Research-Oriented

.. rst-class:: rulforge-home-links

:doc:`Quickstart <getting-started/quickstart>`
:doc:`Models <models/index>`
:doc:`Components <components/index>`
:doc:`API reference <getting-started/api>`
`GitHub repository <https://github.com/i82egjur/RULForge>`_

Welcome
-------

RULForge brings several remaining useful life (RUL) estimation methods into a
common PyTorch workflow. Instantiate an estimator directly, use a configured
neural architecture, or supply reusable components to suit your experiment.
The library accepts externally prepared sensor windows and ordered asset
histories. Its methods cover point prediction, probabilistic regression,
representation learning, survival analysis, and trajectory similarity.

The library is for researchers in prognostics and health management,
reliability and maintenance engineers working with condition-monitoring data,
and applied machine learning researchers comparing methods and architectures.

Capabilities
------------

The public API lists |method-count| estimator classes and
|component-count| component catalogue entries, including architectures,
objectives, training protocols, and evaluation metrics.

.. container:: rulforge-capabilities

   - :doc:`Deterministic estimation <models/direct_regression/deterministic/index>`

     Estimate one RUL value per sensor window.
   - :doc:`Probabilistic estimation <models/direct_regression/probabilistic/index>`

     Model predictive uncertainty using distributional heads or repeated draws.
   - :doc:`Representation learning <models/representation_learning/index>`

     Learn features for downstream RUL prediction.
   - :doc:`Semi-supervised learning <models/representation_learning/metric_learning/SSL>`

     Use sensor-only trajectories alongside labelled data.
   - :doc:`Survival and censoring <models/survival/index>`

     Estimate residual time-to-event distributions from observed and censored data.
   - :doc:`Similarity-based estimation <models/similarity/Similarity>`

     Match health trajectories against reference assets.
   - :doc:`Custom components <components/index>`

     Compose compatible encoders, projectors, and prediction heads.
   - :ref:`Unified evaluation <evaluate-models>`

     Score point forecasts, distributions, and survival outputs through one interface.

Installation
------------

From the root of the source checkout, install RULForge in your active Python
environment.

.. code-block:: bash

   python -m pip install --no-deps --no-build-isolation .

See :doc:`getting-started/installation` for dependencies, the Python requirement,
and the environment used to verify these examples.

Basic usage
-----------

Fit a point estimator on synthetic sensor windows and score its predictions
on a separate synthetic asset. The example uses one CPU epoch to demonstrate
the API.

.. literalinclude:: getting-started/examples/direct_regression.py
   :language: python

To choose the network components explicitly, use the next standalone example and
pass an initialized :class:`~rulforge.components.LSTMEncoder` and
:class:`~rulforge.components.MLPHead`.

.. literalinclude:: getting-started/examples/custom_components.py
   :language: python

See :class:`~rulforge.methods.DirectRegression` and
:func:`~rulforge.evaluate_predictions` for the public API.

.. include:: getting-started/tutorials.inc

Citation
--------

Cite the software version used in your experiment. The repository provides
`Citation File Format metadata <https://github.com/i82egjur/RULForge/blob/main/CITATION.cff>`_.

.. code-block:: bibtex

   @software{rulforge,
     author = {Egea, Rafael},
     title = {RULForge},
     version = {0.1.0},
     url = {https://github.com/i82egjur/RULForge}
   }

Public redistribution is pending license approval and a third-party code review.

Library architecture
--------------------

.. container:: rulforge-workflow

   .. image:: _static/rulforge-workflow.svg
      :alt: External data → Scientific method → Configurable components → Training and inference → RUL estimation
      :width: 290px

   **Methods** are trainable estimators. A method specifies how inputs and
   targets are used for fitting and which predictions are returned. See the
   :doc:`Models catalogue <models/index>`.

   **Components** are reusable elements of those estimators, including
   neural modules, objectives, and training strategies. Compatible components
   can be passed directly to method constructors. See the
   :doc:`Components catalogue <components/index>`.

Scientific references
---------------------

RULForge implements approaches from statistical survival analysis and
machine learning for prognostics. The linked model pages describe the
assumptions, objectives, and configurations of each method.

- :doc:`Cox proportional hazards <models/survival/CoxPH>` uses the
  proportional hazards framework described by David R. Cox (1972).
  `Regression Models and Life-Tables <https://doi.org/10.1111/j.2517-6161.1972.tb00899.x>`_.
- :doc:`Deep ensemble regression <models/direct_regression/probabilistic/DeepEnsembleRegression>`
  combines member predictions to quantify uncertainty. See Lakshminarayanan,
  Pritzel, and Blundell (2017).
  `Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles <https://papers.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html>`_.
- :doc:`Flipout regression <models/direct_regression/probabilistic/FlipoutRegression>`
  uses variational weight perturbations. See Wen et al. (2018).
  `Flipout: Efficient Pseudo-Independent Weight Perturbations on Mini-Batches <https://openreview.net/references/pdf?id=SJBO0vldG>`_.
- :doc:`Trajectory similarity <models/similarity/Similarity>` estimates RUL
  by matching health indicators against reference trajectories. See Qin et al.
  (2023) for supervised autoencoders in this setting.
  `A new supervised multi-head self-attention autoencoder for health indicator construction and similarity-based machinery RUL prediction <https://www.sciencedirect.com/science/article/pii/S1474034623001015>`_.

.. toctree::
   :hidden:

   getting-started/index
   models/index
   components/index
