Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, T, D) and (layers × directions, B, H)``. See constructor geometry.

Set ``input_dim`` and ``hidden_dim`` for the incoming channels and recurrent width. ``num_layers`` controls the number of recurrent layers. ``dropout`` applies between layers when multiple layers are used. ``bidirectional=True`` doubles the sequence feature width and stacks both directions' states.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.recurrent.gru_layer import GRUEncoder

   windows = torch.randn(3, 8, 4)
   encoder = GRUEncoder(
       input_dim=4,
       hidden_dim=8,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
