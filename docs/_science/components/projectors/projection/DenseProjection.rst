Computation and interfaces
--------------------------

Apply the configured dense network along the last axis. Replaces its width with ``output_dim`` and preserves leading dimensions.

.. dropdown:: Configured variants

   * ``dense_projection``.
   * ``dense``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.dense_layer import DenseProjection

   component = DenseProjection(4, 3, hidden_dims=(6,)).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
