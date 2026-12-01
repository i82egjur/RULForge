Computation and interfaces
--------------------------

Select index −1 from a batch-first sequence ``(B,T,D)``, giving ``(B,D)``. Padded time positions count.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.last_step import LastStep

   component = LastStep().eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
