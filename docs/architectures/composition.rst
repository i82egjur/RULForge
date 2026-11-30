Architecture Composition
========================

An encoder extracts features from sensor windows. A :doc:`projectors` stage
can select, pool, or transform that representation before it reaches a
regressor or decoder. The regressor predicts RUL. A decoder reconstructs
the input or produces a sequence.

Predefined model classes use their original projector by default. The
``projector`` constructor keyword replaces that readout at the encoder's
feature boundary on models that expose one. It accepts a registered name, a
configured selection, a PyTorch module, or an ordered list of these.
``None`` and an empty list both pass the raw features through. The consumer
must support the resulting representation.

An architecture can route its encoder output to multiple consumers. The
attention encoder-decoder sends the complete recurrent result to its decoder
and applies the projector to the representation reported alongside RUL.
The modular reconstruction protocol feeds its decoder from the encoder and
uses the projector on the separate regression path.

Use :func:`rulforge.component_catalog` with ``"projectors"`` to discover
registered names. See :doc:`projector-guide` for constructor syntax and
executable examples. Predefined model classes continue to use ``fit()``
and ``predict()``.

.. code-block:: python

   from rulforge.models import LSTM

   model = LSTM(hidden_dim=16, num_layers=2, projector=["attention", "dense"])
   # model.fit(X_train, y_train)
   # predictions = model.predict(X_test)
