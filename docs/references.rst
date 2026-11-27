Scientific references and provenance
=====================================

The :doc:`catalogs/models` gives each configuration's scientific source and
implementation provenance separately. A citation may describe a backbone
or objective that the local recipe adapts. Paper-level parity requires the
same data, preprocessing, optimization and evaluation protocol.

.. _reference-bayesrul:

BayesRUL
--------

Basora et al., *A benchmark on uncertainty quantification for deep learning
prognostics*. The local native PyTorch implementation was developed against
the behavior and architecture specifications of the pinned upstream revision
``2943f4d85a1bb71910c100c956b32c3f6b595ceb``. The prior integration audit
could not establish a source license for that revision. The benchmark
configuration and runtime recipe are separately inspectable.
`Publication <https://doi.org/10.1016/j.ress.2024.110513>`__ ·
`Upstream repository <https://github.com/lbasora/bayesrul>`__

.. _reference-ceruleo:

CeRULEo
-------

The native PyTorch port adapts the Keras architecture catalog at revision
``1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc``. The predefined model pages
record the individual architecture publications. The port preserves the
CeRULEo MIT notice.
`CeRULEo publication <https://joss.theoj.org/papers/10.21105/joss.05294>`__ ·
:download:`Bundled MIT notice <../third_party/licenses/CeRULEo-MIT.txt>` ·
`Upstream repository <https://github.com/lucianolorenti/ceruleo>`__

.. _reference-providence:

Providence
----------

Providence is a source of context for survival-based RUL prediction. The
current RULForge registries have point, Gaussian, evidential and multitask
readouts, plus censor-aware training recipes. They contain no registered
Providence survival readout or standalone survival likelihood.
`Upstream Providence project <https://github.com/rtx-corp-open-source/providence>`__

Architectural and mathematical antecedents
------------------------------------------

The links below describe building blocks. See the model catalog for the
specific model-level publications and unresolved associations.

.. _reference-lstm:

* Hochreiter and Schmidhuber, `Long Short-Term Memory <https://doi.org/10.1162/neco.1997.9.8.1735>`__.

.. _reference-gru:

* Cho et al., `Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation <https://arxiv.org/abs/1406.1078>`__.

.. _reference-transformer:

* Vaswani et al., `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`__.

.. _reference-attention:

* Bahdanau, Cho and Bengio, `Neural Machine Translation by Jointly Learning to Align and Translate <https://arxiv.org/abs/1409.0473>`__.

.. _reference-inception-time:

* Ismail Fawaz et al., `InceptionTime <https://doi.org/10.1007/s10618-020-00710-y>`__.

.. _reference-variational:

* Kingma and Welling, `Auto-Encoding Variational Bayes <https://arxiv.org/abs/1312.6114>`__.

.. _reference-koopman:

* Lusch, Kutz and Brunton, `Deep learning for universal linear embeddings of nonlinear dynamics <https://doi.org/10.1038/s41467-018-07210-0>`__.

.. _reference-rbm:

* Hinton, `Training Products of Experts by Minimizing Contrastive Divergence <https://doi.org/10.1162/089976602760128018>`__.

.. _reference-scoring:

* Gneiting and Raftery, `Strictly Proper Scoring Rules, Prediction, and Estimation <https://doi.org/10.1198/016214506000001437>`__. Ferro, `Fair scores for ensemble forecasts <https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf>`__.

.. _reference-evidential:

* Amini et al., `Deep Evidential Regression <https://arxiv.org/abs/1910.02600>`__.

.. _reference-ewc:

* Kirkpatrick et al., `Overcoming catastrophic forgetting in neural networks <https://doi.org/10.1073/pnas.1611835114>`__.

.. _reference-sinkhorn:

* Feydy et al., `Interpolating between Optimal Transport and MMD using Sinkhorn Divergences <https://proceedings.mlr.press/v89/feydy19a.html>`__.

.. _reference-supcr:

* `Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful Life Prediction <https://www.sciencedirect.com/science/article/pii/S0951832024002837>`__.

.. _reference-lrt:

* Kingma, Salimans and Welling, `Variational Dropout and the Local Reparameterization Trick <https://arxiv.org/abs/1506.02557>`__.

.. _reference-flipout:

* Wen et al., `Flipout <https://arxiv.org/abs/1803.04386>`__.

.. _reference-radial:

* Farquhar, Osborne and Gal, `Radial Bayesian Neural Networks <https://proceedings.mlr.press/v108/farquhar20a.html>`__.

.. _reference-dropout:

* Gal and Ghahramani, `Dropout as a Bayesian Approximation <https://proceedings.mlr.press/v48/gal16.html>`__.

.. _reference-ensemble:

* Lakshminarayanan, Pritzel and Blundell, `Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles <https://arxiv.org/abs/1612.01474>`__.

Unresolved model attributions
-----------------------------

The exact paper associations for the GCU-Transformer and LSTM–attention
assemblies, joint RVAE, both CVAE variants, SAM-SVAE, the Siamese preset and
the variational Koopman preset remain open. An antecedent citation describes
the named mathematical or architectural technique. The RULForge composition
and any local benchmark settings are given on the corresponding model page.
