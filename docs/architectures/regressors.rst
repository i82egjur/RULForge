Regressors
==========

The head output is in training units. The experiment adapter returns predictions in dataset units. Survival heads are currently absent.

.. list-table:: Regressors
   :header-rows: 1

   * - Mechanism
     - Identifier
     - Input
     - Output
     - Key parameters
     - Compatible protocols
     - Reference
   * - Linear and pointwise
     - :ref:`linear <regressor-linear>`
     - (B, input width)
     - (B, 1)
     - ``input_dim``, ``activation``, ``glorot_init``
     - :ref:`graph_regression <protocol-graph_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`supervised_distillation <protocol-supervised_distillation>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - Linear and pointwise
     - :ref:`health_indicator <regressor-health_indicator>`
     - (B, T, input width) with validity handled by the caller
     - (B, T, 1)
     - ``input_dim``, ``activation``, ``glorot_init``
     - :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
     - —
   * - Linear and pointwise
     - :ref:`sigmoid_linear <regressor-sigmoid_linear>`
     - (B, input width)
     - (B, 1)
     - ``input_dim``
     - :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`
     - (B, input width)
     - (B, 1) or (B,) with the vector selector
     - ``input_dim``, ``hidden_dims``, ``activation``, ``dropout``, ``out_dim``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`dense_column <regressor-dense_column>`
     - (B, input width)
     - (B, 1)
     - ``input_dim``, ``hidden_dims``, ``activation``, ``named``, ``inplace``
     - :ref:`graph_regression <protocol-graph_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`variational_readout <protocol-variational_readout>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`recurrent_mlp <regressor-recurrent_mlp>`
     - (B, input width)
     - (B,)
     - ``input_dim``, ``dense_size1``, ``dense_size2``, ``dropout``, ``sigmoid``
     - :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`contrastive_mlp <regressor-contrastive_mlp>`
     - (B, input width)
     - (B,)
     - ``input_dim``, ``hidden_dim``, ``dropout``, ``activation``
     - :ref:`supervised <protocol-supervised>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Supcr <reference-supcr>`
   * - MLP
     - :ref:`affine <regressor-affine>`
     - (B, input width)
     - (B, 1)
     - ``prev``, ``hidden_dims``, ``dropout_p``, ``out_dim``
     - :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`koopman_mlp <regressor-koopman_mlp>`
     - (B, input width)
     - (B, 1)
     - ``prev``, ``hidden_dims``, ``dropout_p``, ``out_dim``
     - :ref:`supervised <protocol-supervised>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Koopman <reference-koopman>`
   * - MLP
     - :ref:`convolutional_mlp <regressor-convolutional_mlp>`
     - (B, input width)
     - (B,)
     - ``latent_dim``, ``dropout``
     - :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - MLP
     - :ref:`siamese_mlp <regressor-siamese_mlp>`
     - (B, input width)
     - (B,)
     - ``input_dim``, ``hidden_dim``, ``dropout``
     - :ref:`paired_regression <protocol-paired_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - Recurrent
     - :ref:`gru <regressor-gru>`
     - (B, T, input width)
     - (B, 1)
     - ``input_dim``, ``hidden_dim``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Gru <reference-gru>`
   * - Recurrent
     - :ref:`corrected_cvae_lstm <regressor-corrected_cvae_lstm>`
     - (B, T, input width)
     - (B, 1)
     - ``latent_dim``, ``dropout``, ``hidden_dim``, ``dense_dim``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Lstm <reference-lstm>`
   * - Probabilistic
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - (B, input width)
     - Two (B, 1) tensors
     - ``input_dim``, ``minimum``
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Bayesrul <reference-bayesrul>`
   * - Probabilistic
     - :ref:`gaussian_mlp <regressor-gaussian_mlp>`
     - (B, input width)
     - Two (B, output_dim) tensors with output_dim=1 for scalar RUL
     - ``input_dim``, ``output_dim``, ``hidden_dim``
     - :ref:`sequential_variational <protocol-sequential_variational>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Scoring <reference-scoring>`
   * - Probabilistic
     - :ref:`bayesian_mlp <regressor-bayesian_mlp>`
     - (B, input width)
     - Two (B, 1) tensors
     - ``input_dim``, ``dense_size1``, ``dense_size2``, ``min_std``, ``flipout``
     - :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
     - :ref:`Flipout <reference-flipout>`
   * - Probabilistic
     - :ref:`gaussian_linear <regressor-gaussian_linear>`
     - Two (B, input width) tensors with location and scale
     - Two (B,) tensors
     - ``input_dim``
     - :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
     - —
   * - Evidential and multitask
     - :ref:`evidential <regressor-evidential>`
     - (B, input width)
     - Four (B, 1) tensors
     - ``input_dim``
     - :ref:`adversarial_censoring <protocol-adversarial_censoring>`
     - :ref:`Evidential <reference-evidential>`
   * - Evidential and multitask
     - :ref:`rul_failure <regressor-rul_failure>`
     - (B, input width)
     - (B, 2)
     - ``input_dim``, ``rul_activation``, ``failure_activation``, ``glorot_init``
     - :ref:`multitask_supervised <protocol-multitask_supervised>`
     - :ref:`Ceruleo <reference-ceruleo>`

Linear and pointwise
--------------------

.. _regressor-linear:

linear
~~~~~~

Affine projection with an optional activation.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Linear``
:Implementation: :ref:`linear <impl-rulforge.architectures.regressors.dense.linear>`
:Constructor: ``(input_dim, activation=None, glorot_init=False)``
:Protocols: :ref:`graph_regression <protocol-graph_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`supervised_distillation <protocol-supervised_distillation>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('linear', input_dim=4)

.. _regressor-health_indicator:

health_indicator
~~~~~~~~~~~~~~~~

Shared scalar map applied at each valid time step. The surrounding predictor handles masking and RUL matching.

:Input: (B, T, input width) with validity handled by the caller
:Prediction: health indicator. (B, T, 1)
:Auxiliary: Similarity matching maps the trajectory to point RUL
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Linear``
:Implementation: :ref:`linear <impl-rulforge.architectures.regressors.dense.linear>`
:Constructor: ``(input_dim, activation=None, glorot_init=False)``
:Protocols: :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('health_indicator', input_dim=4)

.. _regressor-sigmoid_linear:

sigmoid_linear
~~~~~~~~~~~~~~

Affine scalar readout with a sigmoid output.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``SigmoidColumnHead``
:Implementation: :ref:`SigmoidColumnHead <impl-rulforge.architectures.regressors.evidential.SigmoidColumnHead>`
:Constructor: ``(input_dim)``
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('sigmoid_linear', input_dim=4)

MLP
---

.. _regressor-mlp:

.. _regressor-mlp_vector:

mlp / mlp_vector
~~~~~~~~~~~~~~~~

Configurable dense stack. Both selectors use the same class. The vector selector squeezes its final singleton dimension.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``MLPHead``
:Implementation: :ref:`MLPHead <impl-rulforge.architectures.regressors.dense.MLPHead>`
:Constructor: ``(input_dim, hidden_dims=(), activation='relu', dropout=None, out_dim=1, squeeze=False, glorot_init=False)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('mlp', hidden_dims=[6], input_dim=4)

   from rulforge.architectures import build_regressor

   component = build_regressor('mlp_vector', hidden_dims=[6], input_dim=4)

.. _regressor-dense_column:

dense_column
~~~~~~~~~~~~

Configurable dense projection to a point column.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`dense_column <impl-rulforge.architectures.regressors.dense.dense_column>`
:Constructor: ``(input_dim, hidden_dims=(100,), activation='relu', named=False, inplace=True, dropout=None)``
:Protocols: :ref:`graph_regression <protocol-graph_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`variational_readout <protocol-variational_readout>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('dense_column', input_dim=4)

.. _regressor-recurrent_mlp:

recurrent_mlp
~~~~~~~~~~~~~

Two-hidden-layer vector head commonly used after a recurrent encoder.

:Input: (B, input width)
:Prediction: point RUL. (B,)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`recurrent_mlp <impl-rulforge.architectures.regressors.dense.recurrent_mlp>`
:Constructor: ``(input_dim, dense_size1=32, dense_size2=16, dropout=0.2, sigmoid=False)``
:Protocols: :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('recurrent_mlp', input_dim=4)

.. _regressor-contrastive_mlp:

contrastive_mlp
~~~~~~~~~~~~~~~

Dense regression head fit after paired-view pretraining.

:Input: (B, input width)
:Prediction: point RUL. (B,)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`contrastive_mlp <impl-rulforge.architectures.regressors.dense.contrastive_mlp>`
:Constructor: ``(input_dim, hidden_dim, dropout, activation='ReLU')``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Supcr <reference-supcr>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('contrastive_mlp', hidden_dim=6, dropout=0.1, input_dim=4)

.. _regressor-affine:

affine
~~~~~~

Affine composition on the prediction path with a separate diagonal-Gaussian moment propagation method.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Auxiliary: distribution_parameters also propagates diagonal Gaussian latent moments
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``RegressorHead``
:Implementation: :ref:`RegressorHead <impl-rulforge.architectures.regressors.gaussian.RegressorHead>`
:Constructor: ``(prev, hidden_dims=(32, 16), dropout_p=0.2, out_dim=1)``
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('affine', input_dim=4)

.. _regressor-koopman_mlp:

koopman_mlp
~~~~~~~~~~~

Dense observable-to-RUL readout used in the variational dynamics composition.

:Input: (B, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`koopman_mlp <impl-rulforge.architectures.regressors.dense.koopman_mlp>`
:Constructor: ``(prev=32, hidden_dims=(200,), dropout_p=0.2, out_dim=1)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Koopman <reference-koopman>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('koopman_mlp', input_dim=4)

.. _regressor-convolutional_mlp:

convolutional_mlp
~~~~~~~~~~~~~~~~~

Dense head on a fixed-width convolutional embedding.

:Input: (B, input width)
:Prediction: point RUL. (B,)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`convolutional_mlp <impl-rulforge.architectures.regressors.dense.convolutional_mlp>`
:Constructor: ``(latent_dim, dropout=0.2)``
:Protocols: :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('convolutional_mlp', input_dim=4)

.. _regressor-siamese_mlp:

siamese_mlp
~~~~~~~~~~~

Shared dense readout applied to each endpoint by the paired predictor.

:Input: (B, input width)
:Prediction: point RUL. (B,)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`siamese_mlp <impl-rulforge.architectures.regressors.dense.siamese_mlp>`
:Constructor: ``(input_dim, hidden_dim=64, dropout=0.5)``
:Protocols: :ref:`paired_regression <protocol-paired_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('siamese_mlp', input_dim=4)

Recurrent
---------

.. _regressor-gru:

gru
~~~

Reduces a sequence to a GRU hidden state and maps it to point RUL.

:Input: (B, T, input width)
:Prediction: point RUL. (B, 1)
:Auxiliary: with_representation returns the last GRU representation alongside RUL
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``GRUReadout``
:Implementation: :ref:`GRUReadout <impl-rulforge.architectures.regressors.sequence.GRUReadout>`
:Constructor: ``(input_dim, hidden_dim=50)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Gru <reference-gru>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('gru', input_dim=4)

.. _regressor-corrected_cvae_lstm:

corrected_cvae_lstm
~~~~~~~~~~~~~~~~~~~

Runs a downstream LSTM on latent mean sequences before dense regression.

:Input: (B, T, input width)
:Prediction: point RUL. (B, 1)
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``RULRegressor``
:Implementation: :ref:`RULRegressor <impl-rulforge.architectures.regressors.sequence.RULRegressor>`
:Constructor: ``(latent_dim=7, dropout=0.5, hidden_dim=32, dense_dim=8)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('corrected_cvae_lstm', input_dim=4)

Probabilistic
-------------

.. _regressor-positive_gaussian:

positive_gaussian
~~~~~~~~~~~~~~~~~

Predicts conditional mean and positive standard deviation.

:Input: (B, input width)
:Prediction: probabilistic RUL. Two (B, 1) tensors
:Distribution: Gaussian mean and positive standard deviation
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``PositiveGaussianHead``
:Implementation: :ref:`PositiveGaussianHead <impl-rulforge.architectures.regressors.gaussian.PositiveGaussianHead>`
:Constructor: ``(input_dim, minimum=1e-09)``
:Protocols: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('positive_gaussian', input_dim=4)

.. _regressor-gaussian_mlp:

gaussian_mlp
~~~~~~~~~~~~

Predicts Gaussian location and positive scale with dense layers.

:Input: (B, input width)
:Prediction: probabilistic RUL. Two (B, output_dim) tensors with output_dim=1 for scalar RUL
:Distribution: Gaussian mean and positive standard deviation
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``GaussianNet``
:Implementation: :ref:`GaussianNet <impl-rulforge.architectures.regressors.gaussian.GaussianNet>`
:Constructor: ``(input_dim, output_dim, hidden_dim=128)``
:Protocols: :ref:`sequential_variational <protocol-sequential_variational>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Scoring <reference-scoring>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('gaussian_mlp', output_dim=1, input_dim=4)

.. _regressor-bayesian_mlp:

bayesian_mlp
~~~~~~~~~~~~

Predicts conditional Gaussian moments for a single Flipout draw.

:Input: (B, input width)
:Prediction: probabilistic RUL. Two (B, 1) tensors
:Distribution: Gaussian mean and positive standard deviation
:Auxiliary: Flipout weight KL and per-draw prediction. The enclosing predictor aggregates draws.
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``BayesianHead``
:Implementation: :ref:`BayesianHead <impl-rulforge.architectures.regressors.bayesian.BayesianHead>`
:Constructor: ``(input_dim, dense_size1=32, dense_size2=16, min_std=0.0001, flipout=None)``
:Protocols: :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
:Reference: :ref:`Flipout <reference-flipout>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('bayesian_mlp', input_dim=4)

.. _regressor-gaussian_linear:

gaussian_linear
~~~~~~~~~~~~~~~

Maps a diffusion encoder's location and scale to Gaussian RUL parameters.

:Input: Two (B, input width) tensors with location and scale
:Prediction: probabilistic RUL. Two (B,) tensors
:Distribution: Gaussian mean and positive standard deviation
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``GaussianRegressionHead``
:Implementation: :ref:`GaussianRegressionHead <impl-rulforge.architectures.regressors.gaussian.GaussianRegressionHead>`
:Constructor: ``(input_dim)``
:Protocols: :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('gaussian_linear', input_dim=4)

Evidential and multitask
------------------------

.. _regressor-evidential:

evidential
~~~~~~~~~~

Predicts normal-inverse-gamma parameters. Gamma is the location, nu scales evidence, and alpha and beta parameterize the inverse-gamma variance.

:Input: (B, input width)
:Prediction: probabilistic RUL. Four (B, 1) tensors
:Distribution: Normal-inverse-gamma gamma, nu, alpha, beta
:Auxiliary: The adversarial predictor exposes the point location through its evaluation adapter
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``EvidentialHead``
:Implementation: :ref:`EvidentialHead <impl-rulforge.architectures.regressors.evidential.EvidentialHead>`
:Constructor: ``(input_dim)``
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`
:Reference: :ref:`Evidential <reference-evidential>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor('evidential', input_dim=4)

.. _regressor-rul_failure:

rul_failure
~~~~~~~~~~~

Predicts RUL and a separate near-term failure probability for the configured horizon.

:Input: (B, input width)
:Prediction: multitask. (B, 2)
:Auxiliary: Binary failure-window probabilities
:Limitation: Use a fixed input width matching the latent features. A standalone call returns the raw head output.

:Module class: ``RULFailureHeads``
:Implementation: :ref:`RULFailureHeads <impl-rulforge.architectures.regressors.dense.RULFailureHeads>`
:Constructor: ``(input_dim, rul_activation, failure_activation, glorot_init)``
:Protocols: :ref:`multitask_supervised <protocol-multitask_supervised>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_regressor

   component = build_regressor(
       'rul_failure',
       rul_activation='elu',
       failure_activation='sigmoid',
       glorot_init=True,
       input_dim=4,
   )
