Computation and interfaces
--------------------------

Compose stages as ``f_n(...f_2(f_1(x)))``. An external module can declare optional input and output kinds and widths.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.pipeline import ProjectorPipeline

   component = ProjectorPipeline(["attention", "dense"], input_kind="sequence", input_size=4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
