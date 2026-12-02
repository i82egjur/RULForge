Computation and interfaces
--------------------------

Return aligned location and dispersion tensors. Log variance is raw, scale is exponentiated clamped log scale plus a floor, and diffusion uses softplus.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.gaussian import GaussianProjection

   component = GaussianProjection(4, 3).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
