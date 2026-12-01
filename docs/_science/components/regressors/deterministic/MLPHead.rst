Computation and interfaces
--------------------------

The default head takes ``(B, input width)`` and returns ``(B, 1)``.

.. dropdown:: Configured variants

   * ``mlp`` uses the ``point_column`` contract.
   * ``siamese_mlp`` uses the ``point_vector`` contract.
   * ``mlp_vector`` uses the ``point_vector`` contract.
   * ``dense_column`` uses the ``point_column`` contract.
   * ``recurrent_mlp`` uses the ``point_vector`` contract.
   * ``contrastive_mlp`` uses the ``point_vector`` contract.
   * ``tanh_mlp`` uses the ``point_column`` contract.
   * ``convolutional_mlp`` uses the ``point_vector`` contract.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead

   component = MLPHead(4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`DVGTformer </models/direct_regression/available_architectures/graph/DVGTformer>`, :doc:`FCSTGNN </models/direct_regression/available_architectures/graph/FCSTGNN>`, :doc:`HAGCN </models/direct_regression/available_architectures/graph/HAGCN>`, :doc:`MVCNN </models/direct_regression/available_architectures/convolutional/MVCNN>`, :doc:`Convolutional regression </models/direct_regression/available_architectures/convolutional/CNN>`, :doc:`Paired CNN reconstruction </models/representation_learning/reconstruction/AE>`, :doc:`USL </models/representation_learning/metric_learning/USL>`, :doc:`CBHRL </models/representation_learning/metric_learning/CBHRL>`, :doc:`KoopmanVAE </models/representation_learning/metric_learning/KoopmanVAE>`, :doc:`RBM </models/representation_learning/generative/RBM>`, :doc:`RVE </models/direct_regression/probabilistic/RVE>`, :doc:`Siamese </models/representation_learning/metric_learning/Siamese>`, :doc:`SSL </models/representation_learning/metric_learning/SSL>`, :doc:`Stacked LSTM regression </models/direct_regression/available_architectures/recurrent/LSTM>`.
