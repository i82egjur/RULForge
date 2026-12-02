Computation and interfaces
--------------------------

Flatten nonbatch axes, for example ``(B,T,D)`` to ``(B,T*D)``.

``output_size`` optionally declares the flattened width for a consumer. The forward pass derives the actual width from the input tensor.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.flatten import Flatten

   component = Flatten().eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
