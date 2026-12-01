Computation and interfaces
--------------------------

The default head takes ``(B, T, input width)`` and returns ``(B, 1)``. with_representation returns the last GRU representation alongside RUL.

Set ``input_dim`` and ``hidden_dim`` for the incoming channels and recurrent width. ``num_layers`` controls the number of recurrent layers. ``dropout`` applies between layers when multiple layers are used. ``bidirectional=True`` doubles the sequence feature width and stacks both directions' states.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.regressors.deterministic.gru import GRUReadout

   component = GRUReadout(4, hidden_dim=8).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`CVAE </models/representation_learning/generative/CVAE>`.
