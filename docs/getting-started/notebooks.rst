Notebooks
=========

:download:`Preparing sensor data <examples/preparing-sensor-data.ipynb>`
   Convert two synthetic asset histories to chronological windows and align
   each RUL target with the end of its window. Open the notebook with a
   Jupyter kernel that has NumPy installed.

See the :ref:`sensor input guide <sensor-inputs>` for raw
history inputs, validation splits, unlabelled data, and censoring masks.

Sensor preparation
------------------

The first cell creates independent training and test histories. The second
forms overlapping windows within each asset and aligns every target to the
last row in its window. Use the same channel order and window width for both
splits. Run the cells in order.

.. notebook-code:: examples/preparing-sensor-data.ipynb
