Computation and interfaces
--------------------------

Project the last latent dimension into Koopman observable coordinates.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.latent_projection import LatentProjection

   component = LatentProjection(4, 3).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
