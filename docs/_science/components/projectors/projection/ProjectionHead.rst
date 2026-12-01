Computation and interfaces
--------------------------

Map vectors to a contrastive feature width using two affine layers with a hidden ReLU. The default hidden width is half the input width rounded down.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.projection_head import ProjectionHead

   component = ProjectionHead(4, proj_dim=3).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
