Computation and interfaces
--------------------------

Pass through the provided tensor or structured representation.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.identity import Identity

   component = Identity().eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
