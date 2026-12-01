Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, output_size)``. Fixed window with 18 sensors under the default benchmark guard.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.direct_regression.variational.inception_conv2d.inception_conv2d import Inception

   windows = torch.randn(3, 11, 18)
   encoder = Inception(
       input_shape=(11, 18),
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Conditional Gaussian regression </models/direct_regression/probabilistic/index>`.
