Projector configuration
-----------------------

Import representation transformations from
``rulforge.components.generic.projectors``. The projector runs between the encoder
and its consumer. Each stage receives the previous stage's result and can
change its type, axes, or width. Encoder self-attention and intermediate
pooling used during feature extraction remain part of the encoder.

Native transformations implement :class:`~rulforge.components.generic.projectors.BaseProjector`.
A custom stage can use any ``torch.nn.Module`` that accepts the incoming
representation. Optional ``input_kind``, ``input_size``, ``output_kind``,
and ``output_size`` attributes let the pipeline check stage compatibility.

Selection and pooling
---------------------

- ``last_step`` selects the final time index, including padding.
- ``last_state`` selects the last recurrent layer's hidden state. It
  concatenates the forward and backward states for a bidirectional encoder
  and accepts the masked LSTM's restored state.
- ``temporal_average`` (alias ``mean_pooling``) reduces time or graph nodes.
  It also supports adaptive averaging into a fixed number of bins.

.. dropdown:: Selection and pooling parameters

   ``LastStep()`` accepts batch-first sequences and unpacked recurrent outputs.
   ``LastState(bidirectional=False)`` accepts native LSTM and GRU output tuples
   and ``MaskedLSTMOutput``. A registered stage infers the direction count
   from the encoder when available. For external ``LastState`` instances, set
   the flag to match the encoder.

   ``TemporalAverage(time_dim=-1, bins=None)`` averages all entries, including
   padding. Use ``time_dim=1`` for batch-first sequences and graph nodes or
   ``time_dim=-1`` for channel-first sequences. A registered stage uses the
   declared layout when ``time_dim`` is omitted. Setting ``bins`` retains the
   time axis.

Attention-based transformations
-------------------------------

- ``attention_pooling`` (alias ``attention``) learns an additive scorer and
  returns the weighted context vector.

.. dropdown:: Attention pooling parameters

   ``SelfAttentionPooling(input_size, attention_size, return_weights=True)``
   uses the full unmasked sequence. The registered selector infers
   ``input_size`` when available, defaults ``attention_size`` to 4, and
   returns the vector alone. Pass ``return_weights=False`` when constructing
   an instance for a vector pipeline. The class can also return the
   singleton-time context and attention weights as a tuple.

Dense transformations
---------------------

- ``linear`` applies a PyTorch affine map on the final axis.
- ``dense_projection`` (alias ``dense``) applies an affine map or MLP to
  vectors or independently to each step of a sequence.
- ``sequence_projection`` maps a vector to a fixed time-by-feature sequence.
- ``contrastive_projection`` creates a contrastive embedding.
- ``koopman_projection`` maps latent states into observable coordinates.

.. dropdown:: Dense projection parameters

   ``linear`` takes ``input_dim``, ``output_dim``, and ``bias`` in
   configuration. The public ``Linear`` class is PyTorch's
   `nn.Linear <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>`__
   and uses ``in_features`` and ``out_features``.

   ``DenseProjection(input_dim, output_dim, hidden_dims=(), activation="relu",
   dropout=None)`` also accepts bias, initialization, output activation,
   output dropout, and layer normalization options. A registered dense stage
   uses the incoming width for ``output_dim`` when omitted and known.

   ``SequenceProjection(input_size, hidden_size, dropout=None)`` takes a
   ``(time, features)`` pair for ``hidden_size``.
   ``ProjectionHead(input_dim, proj_dim=32, hidden_dim=None)`` uses a two-layer
   MLP. ``LatentProjection(latent_dim=32, koopman_dim=32)`` uses one affine
   map.

Probabilistic latent transformations
------------------------------------

- ``gaussian_projection`` returns diagonal latent parameters. It supports
  mean and log variance, location and positive scale, and location and a
  positive diffusion coefficient.

.. dropdown:: Gaussian projection parameters

   ``GaussianProjection(input_dim, output_dim, parameter="logvar")`` uses
   vector input by default. Set ``input_kind="sequence"`` for per-step log
   variance. Choose ``parameter="scale"`` or ``parameter="diffusion"`` for
   vector input. Optional keywords are ``bias``, ``min_sigma``,
   ``spectral``, and ``glorot_init``. The consumer decides how to sample or
   propagate these moments. The regressor owns predictive RUL distributions.

Other operations
----------------

- ``flatten`` flattens the nonbatch axes of a tensor.
- ``identity`` passes any representation through unchanged.

.. dropdown:: Flattening parameters

   ``Flatten(output_size=None)`` accepts the explicit flattened width when
   the next component needs that width at construction. It leaves the batch
   axis intact. ``Identity()`` preserves the same object and all its metadata.

Composition in Python
---------------------

An LSTM with a sequence readout produces a batch-first sequence. Supply
ordered modules, registry selections, or a mix of both as the projector.

.. code-block:: python

   from rulforge.components import LSTMEncoder
   from rulforge.components.generic.projectors import DenseProjection, SelfAttentionPooling
   from rulforge.methods import DirectRegression

   model = DirectRegression(
       backbone=LSTMEncoder(3, hidden_dim=8, readout="sequence"),
       projector=[
           DenseProjection(input_dim=8, output_dim=16, hidden_dims=(5,)),
           SelfAttentionPooling(input_size=16, attention_size=3, return_weights=False),
       ],
   )

The dense stage projects each time step. Attention then pools the projected
sequence into one vector per window for the RUL head. The equivalent
constructor option can be expressed with registered names and per-stage
options.

.. code-block:: python

   from rulforge.components import LSTMEncoder
   from rulforge.methods import DirectRegression

   model = DirectRegression(
       backbone=LSTMEncoder(3, hidden_dim=8, readout="sequence"),
       projector=[
           {"name": "dense_projection", "hyperparameters": {"output_dim": 16, "hidden_dims": [5]}},
           {"name": "attention_pooling", "hyperparameters": {"attention_size": 3}},
       ],
   )

Omit ``projector`` or use ``"original"`` for the model's default readout.
Use ``None`` or ``[]`` to pass raw features to a compatible consumer.
A vector-only regressor needs pooling or selection when the encoder
produces a sequence or recurrent state. See :doc:`ProjectorPipeline </components/projectors/ProjectorPipeline>`
for the standalone transformation module.

External module contract
------------------------

Implement ``forward(encoded)`` on a PyTorch ``nn.Module``. Its argument
is the encoder's raw feature representation or the previous stage's return
value. Return the representation expected by the following stage or
consumer. Tuples and named tuples travel as one argument. For example,
``MaskedLSTMOutput`` carries the sequence, recurrent states, validity mask,
lengths, and sorting metadata. A stage that transforms a masked sequence
must preserve or update the metadata used by the next stage. The pipeline
passes the value through as returned.

Optional ``input_kind`` (a name or tuple of names) and ``input_size``
describe the input representation and feature width. ``output_kind``
describes the result, for example ``"vector"``, ``"sequence"``, or
``"logvar_vector"``. Use ``"same"`` when the representation type is unchanged.
``output_size`` declares the result's feature width. Supply metadata when a
subsequent stage needs it to initialize weights or distinguish structured
representations with the same shape. A prebuilt consumer can work with an
external stage that leaves its metadata unspecified. Construction preserves
the supplied instance and weights. It does not execute the external
``forward`` to infer geometry.

A known type or width mismatch reports the stage, producing component, and
receiving contract. When metadata is unavailable, shape-dependent errors
can surface at runtime with the input value's shape.
