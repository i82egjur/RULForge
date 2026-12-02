Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, output_size)``. Uses the final time step of the last LSTM on unmasked input.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.recurrent.stacked_lstm import StackedLSTM

   windows = torch.randn(3, 8, 4)
   encoder = StackedLSTM(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`USL </models/representation_learning/metric_learning/USL>`, :doc:`SRGAN </models/representation_learning/generative/SRGAN>`, :doc:`Stacked LSTM regression </models/direct_regression/available_architectures/recurrent/LSTM>`.
