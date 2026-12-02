Example
-------

.. code-block:: python

   from rulforge.components.generic.training.rolling_validation_stop import RollingValidationStop

   stop = RollingValidationStop(window=3)
   decisions = [stop(value) for value in (1.0, 0.8, 0.7)]
   assert not any(decisions)
