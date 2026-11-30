References
==========

Model pages identify their attributed publication, local changes and upstream
code where established. The following sources cover objectives and methods
shared by multiple components.

Prediction, scoring and representation
---------------------------------------

.. _reference-scores:

* Tilmann Gneiting and Adrian E. Raftery (2007). Strictly Proper Scoring
  Rules, Prediction, and Estimation. `Journal article <https://doi.org/10.1198/016214506000001437>`__.
  Christopher A. T. Ferro (2014). Fair scores for ensemble forecasts.
  `Journal article <https://doi.org/10.1002/qj.2270>`__.

.. _reference-huber:

* Peter J. Huber (1964). Robust Estimation of a Location Parameter.
  `Journal article <https://doi.org/10.1214/aoms/1177703732>`__.

.. _reference-vae:

* Diederik P. Kingma and Max Welling (2014). Auto-Encoding Variational
  Bayes. `Conference paper <https://arxiv.org/abs/1312.6114>`__.

.. _reference-lstm:

* Sepp Hochreiter and Jürgen Schmidhuber (1997). Long Short-Term Memory.
  `Journal article <https://doi.org/10.1162/neco.1997.9.8.1735>`__.

.. _reference-blundell:

* Charles Blundell, Julien Cornebise, Koray Kavukcuoglu and Daan Wierstra
  (2015). Weight Uncertainty in Neural Networks.
  `Conference paper <https://proceedings.mlr.press/v37/blundell15.html>`__.
  Yeming Wen et al. (2018). Flipout.
  `Conference paper <https://openreview.net/forum?id=rJNpifWAb>`__.
  Sebastian Farquhar, Michael A. Osborne and Yarin Gal (2020).
  Radial Bayesian Neural Networks. `Conference paper <https://proceedings.mlr.press/v108/farquhar20a.html>`__.

.. _reference-evidential:

* Alexander Amini, Wilko Schwarting, Ava Soleimany and Daniela Rus (2020).
  Deep Evidential Regression. `Conference paper <https://proceedings.neurips.cc/paper/2020/hash/aab085461de182608ee9f607f3f7d18f-Abstract.html>`__.

.. _reference-cd:

* Geoffrey E. Hinton (2002). Training Products of Experts by Minimizing
  Contrastive Divergence. `Journal article <https://doi.org/10.1162/089976602760128018>`__.

.. _reference-rankncontrast:

* Kaiwen Zha et al. (2023). Rank-N-Contrast, learning continuous
  representations for regression. `Conference paper <https://arxiv.org/abs/2210.01189>`__.
  This is a methodological reference for ordering regression embeddings by label distance.

.. _reference-ewc:

* James Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in
  neural networks. `Journal article <https://doi.org/10.1073/pnas.1611835114>`__.

.. _reference-garmaev:

* Sergei Garmaev and Olga Fink (2024). Deep Koopman Operator-based
  degradation modelling. `Journal article <https://doi.org/10.1016/j.ress.2024.110351>`__.

.. _reference-bce:

* PyTorch. Binary cross-entropy with logits.
  `API and source <https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html>`__.

Survival analysis
-----------------

.. _reference-cox:

* David R. Cox (1972). Regression Models and Life-Tables.
  `Journal article <https://doi.org/10.1111/j.2517-6161.1972.tb00899.x>`__.

.. _reference-pycox:

* Håvard Kvamme, Ørnulf Borgan and Ida Scheel (2019). Time-to-Event
  Prediction with Neural Networks and Cox Regression.
  `Journal article <https://jmlr.org/papers/v20/18-424.html>`__.

.. _reference-continuous-discrete:

* Håvard Kvamme and Ørnulf Borgan (2021). Continuous and discrete-time
  survival prediction with neural networks.
  `Journal article <https://doi.org/10.1007/s10985-021-09532-6>`__.

.. _reference-deephit:

* Changhee Lee, William R. Zame, Jinsung Yoon and Mihaela van der Schaar
  (2018). DeepHit. `Conference paper <https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf>`__.

.. _reference-wtte:

* Egil Martinsson (2017). WTTE-RNN.
  `Thesis <https://hdl.handle.net/20.500.12380/253611>`__.

.. _reference-brier:

* Erika Graf, Claudia Schmoor, Willi Sauerbrei and Martin Schumacher (1999).
  Assessment and comparison of prognostic classification schemes for survival
  data. `Journal article <https://doi.org/10.1002/(SICI)1097-0258(19990915/30)18:17/18%3C2529::AID-SIM274%3E3.0.CO;2-5>`__.

Documentation presentation follows the shape-first API style of
`PyTorch <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>`_
and the implementation-focused methodology guides of
`scikit-learn <https://scikit-learn.org/stable/modules/gaussian_process.html>`__.
