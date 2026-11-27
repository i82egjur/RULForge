Architecture implementation API
===============================

Constructor documentation for the architecture catalogs. Prefer the registered builders for selecting components by identifier.

Registered model assemblies
---------------------------

These names identify composed network classes used by the experiment assembler. Use the predefined catalog for user-facing selectors.

.. list-table:: Assemblies
   :header-rows: 1

   * - Architecture identifier
     - Implementation
   * - .. _assembly-ASTGCNN:
       
       ``ASTGCNN``
     - :ref:`ASTGCNN <impl-rulforge.architectures.graph.astgcnn.ASTGCNN>`
   * - .. _assembly-CNLSTM:
       
       ``CNLSTM``
     - :ref:`CNLSTM <impl-rulforge.models.ceruleo.CNLSTM>`
   * - .. _assembly-DVGTformer:
       
       ``DVGTformer``
     - :ref:`DVGTformer <impl-rulforge.architectures.graph.dvgtformer.DVGTformer>`
   * - .. _assembly-FC_STGNN:
       
       ``FC_STGNN``
     - :ref:`FCSTGNN <impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN>`
   * - .. _assembly-GRU_CM:
       
       ``GRU_CM``
     - :ref:`GRUCM <impl-rulforge.architectures.graph.gru_cm.GRUCM>`
   * - .. _assembly-HAGCN:
       
       ``HAGCN``
     - :ref:`HAGCN <impl-rulforge.architectures.graph.hagcn.HAGCN>`
   * - .. _assembly-HierCorrPool:
       
       ``HierCorrPool``
     - :ref:`HierCorrPool <impl-rulforge.architectures.graph.hiercorrpool.HierCorrPool>`
   * - .. _assembly-InceptionTime:
       
       ``InceptionTime``
     - :ref:`InceptionTime <impl-rulforge.models.ceruleo.InceptionTime>`
   * - .. _assembly-LOGO:
       
       ``LOGO``
     - :ref:`LOGO <impl-rulforge.architectures.graph.logo.LOGO>`
   * - .. _assembly-MSWRLRCN:
       
       ``MSWRLRCN``
     - :ref:`MSWRLRCN <impl-rulforge.models.ceruleo.MSWRLRCN>`
   * - .. _assembly-MVCNN:
       
       ``MVCNN``
     - :ref:`MVCNN <impl-rulforge.models.ceruleo.MVCNN>`
   * - .. _assembly-MultiScaleConvolutional:
       
       ``MultiScaleConvolutional``
     - :ref:`MultiScaleConvolutional <impl-rulforge.models.ceruleo.MultiScaleConvolutional>`
   * - .. _assembly-MultiTaskRUL:
       
       ``MultiTaskRUL``
     - :ref:`MultiTaskRUL <impl-rulforge.models.ceruleo.MultiTaskRUL>`
   * - .. _assembly-RGCNU:
       
       ``RGCNU``
     - :ref:`RGCNU <impl-rulforge.architectures.graph.rgcnu.RGCNU>`
   * - .. _assembly-STAGNN:
       
       ``STAGNN``
     - :ref:`STAGNN <impl-rulforge.architectures.graph.stagnn.STAGNN>`
   * - .. _assembly-STFA:
       
       ``STFA``
     - :ref:`STFA <impl-rulforge.architectures.graph.stfa.STFA>`
   * - .. _assembly-STGNN:
       
       ``STGNN``
     - :ref:`STGNN <impl-rulforge.architectures.graph.stgnn.STGNN>`
   * - .. _assembly-ST_Conv:
       
       ``ST_Conv``
     - :ref:`STConv <impl-rulforge.architectures.graph.st_conv.STConv>`
   * - .. _assembly-XCM:
       
       ``XCM``
     - :ref:`XCM <impl-rulforge.models.ceruleo.XCM>`
   * - .. _assembly-XiangQiangJianQiao:
       
       ``XiangQiangJianQiao``
     - :ref:`XiangQiangJianQiao <impl-rulforge.models.ceruleo.XiangQiangJianQiao>`
   * - .. _assembly-bayesian_rul:
       
       ``bayesian_rul``
     - :ref:`BayesianRUL <impl-rulforge.architectures.encoders.bayesian_lstm.BayesianRUL>`
   * - .. _assembly-cnn_autoencoder:
       
       ``cnn_autoencoder``
     - :ref:`AutoencoderPretraining <impl-rulforge.models.cnn_autoencoder.AutoencoderPretraining>`
   * - .. _assembly-cnn_baseline:
       
       ``cnn_baseline``
     - :ref:`CNNRUL <impl-rulforge.models.cnn.CNNRUL>`
   * - .. _assembly-corrected_cvae:
       
       ``corrected_cvae``
     - :ref:`CorrectedCVAERUL <impl-rulforge.models.cvae_corrected.CorrectedCVAERUL>`
   * - .. _assembly-cvae_rul:
       
       ``cvae_rul``
     - :ref:`CVAERUL <impl-rulforge.models.cvae.CVAERUL>`
   * - .. _assembly-gan:
       
       ``gan``
     - :ref:`SRGANRUL <impl-rulforge.models.gan.SRGANRUL>`
   * - .. _assembly-gated_transformer:
       
       ``gated_transformer``
     - :ref:`GCU_Transformer <impl-rulforge.models.transformer.GCU_Transformer>`
   * - .. _assembly-gaussian_rul:
       
       ``gaussian_rul``
     - :ref:`GaussianRUL <impl-rulforge.models.bayesrul.GaussianRUL>`
   * - .. _assembly-koopman:
       
       ``koopman``
     - :ref:`KIDM <impl-rulforge.models.koopman.KIDM>`
   * - .. _assembly-nahuel_rvae:
       
       ``nahuel_rvae``
     - :ref:`NahuelRVAE <impl-rulforge.models.rvae_nahuel.NahuelRVAE>`
   * - .. _assembly-ranking_rul:
       
       ``ranking_rul``
     - :ref:`RankingRUL <impl-rulforge.models.proposal.RankingRUL>`
   * - .. _assembly-recurrent_rul:
       
       ``recurrent_rul``
     - :ref:`RecurrentRUL <impl-rulforge.models.lstm.RecurrentRUL>`
   * - .. _assembly-seq2seq:
       
       ``seq2seq``
     - :ref:`EncoderDecoder <impl-rulforge.models.attention.EncoderDecoder>`
   * - .. _assembly-sequential_vae:
       
       ``sequential_vae``
     - :ref:`SAMSVAE <impl-rulforge.models.sam_svae.SAMSVAE>`
   * - .. _assembly-siamese:
       
       ``siamese``
     - :ref:`SiameseNetwork <impl-rulforge.models.siamese.SiameseNetwork>`
   * - .. _assembly-similarity_autoencoder:
       
       ``similarity_autoencoder``
     - :ref:`SMSAE <impl-rulforge.models.similarity.SMSAE>`
   * - .. _assembly-student:
       
       ``student``
     - :ref:`StudentModel <impl-rulforge.models.pseudo_labels.StudentModel>`
   * - .. _assembly-teacher:
       
       ``teacher``
     - :ref:`TeacherModel <impl-rulforge.models.pseudo_labels.TeacherModel>`
   * - .. _assembly-temporal_pooling_rul:
       
       ``temporal_pooling_rul``
     - :ref:`TemporalPoolingRUL <impl-rulforge.models.temporal.TemporalPoolingRUL>`

.. _impl-rulforge.architectures.components.koopman.ConditionedOperator:

ConditionedOperator
-------------------

.. autoclass:: rulforge.architectures.components.koopman.ConditionedOperator

.. _impl-rulforge.architectures.components.koopman.KoopmanOperator:

KoopmanOperator
---------------

.. autoclass:: rulforge.architectures.components.koopman.KoopmanOperator

.. _impl-rulforge.architectures.components.koopman.LatentProjection:

LatentProjection
----------------

.. autoclass:: rulforge.architectures.components.koopman.LatentProjection

.. _impl-rulforge.architectures.components.projection.ProjectionHead:

ProjectionHead
--------------

.. autoclass:: rulforge.architectures.components.projection.ProjectionHead

.. _impl-rulforge.architectures.compositions.PairEncoder:

PairEncoder
-----------

.. autoclass:: rulforge.architectures.compositions.PairEncoder

.. _impl-rulforge.architectures.decoders.conditional.ConditionalGenerator:

ConditionalGenerator
--------------------

.. autoclass:: rulforge.architectures.decoders.conditional.ConditionalGenerator

.. _impl-rulforge.architectures.decoders.convolutional.Decoder:

Decoder
-------

.. autoclass:: rulforge.architectures.decoders.convolutional.Decoder

.. _impl-rulforge.architectures.decoders.recurrent.AttentionDecoder:

AttentionDecoder
----------------

.. autoclass:: rulforge.architectures.decoders.recurrent.AttentionDecoder

.. _impl-rulforge.architectures.decoders.recurrent.KoopmanDecoder:

KoopmanDecoder
--------------

.. autoclass:: rulforge.architectures.decoders.recurrent.KoopmanDecoder

.. _impl-rulforge.architectures.decoders.recurrent.Seq2SeqDecoder:

Seq2SeqDecoder
--------------

.. autoclass:: rulforge.architectures.decoders.recurrent.Seq2SeqDecoder

.. _impl-rulforge.architectures.decoders.similarity.SimilarityDecoder:

SimilarityDecoder
-----------------

.. autoclass:: rulforge.architectures.decoders.similarity.SimilarityDecoder

.. _impl-rulforge.architectures.decoders.variational_dense.corrected_cvae_mlp:

corrected_cvae_mlp
------------------

.. autofunction:: rulforge.architectures.decoders.variational_dense.corrected_cvae_mlp

.. _impl-rulforge.architectures.decoders.variational_dense.cvae_mlp:

cvae_mlp
--------

.. autofunction:: rulforge.architectures.decoders.variational_dense.cvae_mlp

.. _impl-rulforge.architectures.discriminator.RULDiscriminator:

RULDiscriminator
----------------

.. autoclass:: rulforge.architectures.discriminator.RULDiscriminator

.. _impl-rulforge.architectures.encoders.bayesian_lstm.BayesianLSTM:

BayesianLSTM
------------

.. autoclass:: rulforge.architectures.encoders.bayesian_lstm.BayesianLSTM

.. _impl-rulforge.architectures.encoders.bayesian_lstm.BayesianRUL:

BayesianRUL
-----------

.. autoclass:: rulforge.architectures.encoders.bayesian_lstm.BayesianRUL

.. _impl-rulforge.architectures.encoders.bayesrul.Conv:

Conv
----

.. autoclass:: rulforge.architectures.encoders.bayesrul.Conv

.. _impl-rulforge.architectures.encoders.bayesrul.Conv2:

Conv2
-----

.. autoclass:: rulforge.architectures.encoders.bayesrul.Conv2

.. _impl-rulforge.architectures.encoders.bayesrul.Inception:

Inception
---------

.. autoclass:: rulforge.architectures.encoders.bayesrul.Inception

.. _impl-rulforge.architectures.encoders.bayesrul.Linear:

Linear
------

.. autoclass:: rulforge.architectures.encoders.bayesrul.Linear

.. _impl-rulforge.architectures.encoders.convolutional.Encoder:

Encoder
-------

.. autoclass:: rulforge.architectures.encoders.convolutional.Encoder

.. _impl-rulforge.architectures.encoders.gated_transformer.GatedTransformerEncoder:

GatedTransformerEncoder
-----------------------

.. autoclass:: rulforge.architectures.encoders.gated_transformer.GatedTransformerEncoder

.. _impl-rulforge.architectures.encoders.nahuel_rvae.MaskedVariationalLSTM:

MaskedVariationalLSTM
---------------------

.. autoclass:: rulforge.architectures.encoders.nahuel_rvae.MaskedVariationalLSTM

.. _impl-rulforge.architectures.encoders.probabilistic_lstm.diffusion_lstm:

diffusion_lstm
--------------

.. autofunction:: rulforge.architectures.encoders.probabilistic_lstm.diffusion_lstm

.. _impl-rulforge.architectures.encoders.probabilistic_lstm.gaussian_lstm:

gaussian_lstm
-------------

.. autofunction:: rulforge.architectures.encoders.probabilistic_lstm.gaussian_lstm

.. _impl-rulforge.architectures.encoders.projected_recurrent.ResidualShrinkageLSTM:

ResidualShrinkageLSTM
---------------------

.. autoclass:: rulforge.architectures.encoders.projected_recurrent.ResidualShrinkageLSTM

.. _impl-rulforge.architectures.encoders.projected_recurrent.catalog_lstm:

catalog_lstm
------------

.. autofunction:: rulforge.architectures.encoders.projected_recurrent.catalog_lstm

.. _impl-rulforge.architectures.encoders.projected_recurrent.conv_projected_lstm:

conv_projected_lstm
-------------------

.. autofunction:: rulforge.architectures.encoders.projected_recurrent.conv_projected_lstm

.. _impl-rulforge.architectures.encoders.qdr.CompactTemporalEncoder:

CompactTemporalEncoder
----------------------

.. autoclass:: rulforge.architectures.encoders.qdr.CompactTemporalEncoder

.. _impl-rulforge.architectures.encoders.ranking.RankingAttentionEncoder:

RankingAttentionEncoder
-----------------------

.. autoclass:: rulforge.architectures.encoders.ranking.RankingAttentionEncoder

.. _impl-rulforge.architectures.encoders.rbm.ConvolutionalRBM:

ConvolutionalRBM
----------------

.. autoclass:: rulforge.architectures.encoders.rbm.ConvolutionalRBM

.. _impl-rulforge.architectures.encoders.recurrent.StackedLSTM:

StackedLSTM
-----------

.. autoclass:: rulforge.architectures.encoders.recurrent.StackedLSTM

.. _impl-rulforge.architectures.encoders.recurrent.bidirectional_lstm:

bidirectional_lstm
------------------

.. autofunction:: rulforge.architectures.encoders.recurrent.bidirectional_lstm

.. _impl-rulforge.architectures.encoders.recurrent.koopman_lstm:

koopman_lstm
------------

.. autofunction:: rulforge.architectures.encoders.recurrent.koopman_lstm

.. _impl-rulforge.architectures.encoders.recurrent.last_state_lstm:

last_state_lstm
---------------

.. autofunction:: rulforge.architectures.encoders.recurrent.last_state_lstm

.. _impl-rulforge.architectures.encoders.recurrent.seq2seq_lstm:

seq2seq_lstm
------------

.. autofunction:: rulforge.architectures.encoders.recurrent.seq2seq_lstm

.. _impl-rulforge.architectures.encoders.sequential.SAMBiGRU:

SAMBiGRU
--------

.. autoclass:: rulforge.architectures.encoders.sequential.SAMBiGRU

.. _impl-rulforge.architectures.encoders.siamese.PooledConv:

PooledConv
----------

.. autoclass:: rulforge.architectures.encoders.siamese.PooledConv

.. _impl-rulforge.architectures.encoders.similarity.SimilarityEncoder:

SimilarityEncoder
-----------------

.. autoclass:: rulforge.architectures.encoders.similarity.SimilarityEncoder

.. _impl-rulforge.architectures.encoders.temporal_convolution.XCMEncoder:

XCMEncoder
----------

.. autoclass:: rulforge.architectures.encoders.temporal_convolution.XCMEncoder

.. _impl-rulforge.architectures.encoders.temporal_convolution.inception_time:

inception_time
--------------

.. autofunction:: rulforge.architectures.encoders.temporal_convolution.inception_time

.. _impl-rulforge.architectures.encoders.temporal_convolution.multiscale_conv:

multiscale_conv
---------------

.. autofunction:: rulforge.architectures.encoders.temporal_convolution.multiscale_conv

.. _impl-rulforge.architectures.encoders.temporal_convolution.multiview_cnn:

multiview_cnn
-------------

.. autofunction:: rulforge.architectures.encoders.temporal_convolution.multiview_cnn

.. _impl-rulforge.architectures.encoders.temporal_convolution.temporal_conv:

temporal_conv
-------------

.. autofunction:: rulforge.architectures.encoders.temporal_convolution.temporal_conv

.. _impl-rulforge.architectures.encoders.variational_dense.corrected_cvae:

corrected_cvae
--------------

.. autofunction:: rulforge.architectures.encoders.variational_dense.corrected_cvae

.. _impl-rulforge.architectures.encoders.variational_dense.cvae_features:

cvae_features
-------------

.. autofunction:: rulforge.architectures.encoders.variational_dense.cvae_features

.. _impl-rulforge.architectures.graph.astgcnn.ASTGCNN:

ASTGCNN
-------

.. autoclass:: rulforge.architectures.graph.astgcnn.ASTGCNN

.. _impl-rulforge.architectures.graph.dvgtformer.DVGTformer:

DVGTformer
----------

.. autoclass:: rulforge.architectures.graph.dvgtformer.DVGTformer

.. _impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN:

FCSTGNN
-------

.. autoclass:: rulforge.architectures.graph.fc_stgnn.FCSTGNN

.. _impl-rulforge.architectures.graph.gru_cm.GRUCM:

GRUCM
-----

.. autoclass:: rulforge.architectures.graph.gru_cm.GRUCM

.. _impl-rulforge.architectures.graph.hagcn.HAGCN:

HAGCN
-----

.. autoclass:: rulforge.architectures.graph.hagcn.HAGCN

.. _impl-rulforge.architectures.graph.hiercorrpool.HierCorrPool:

HierCorrPool
------------

.. autoclass:: rulforge.architectures.graph.hiercorrpool.HierCorrPool

.. _impl-rulforge.architectures.graph.logo.LOGO:

LOGO
----

.. autoclass:: rulforge.architectures.graph.logo.LOGO

.. _impl-rulforge.architectures.graph.rgcnu.RGCNU:

RGCNU
-----

.. autoclass:: rulforge.architectures.graph.rgcnu.RGCNU

.. _impl-rulforge.architectures.graph.st_conv.STConv:

STConv
------

.. autoclass:: rulforge.architectures.graph.st_conv.STConv

.. _impl-rulforge.architectures.graph.stagnn.STAGNN:

STAGNN
------

.. autoclass:: rulforge.architectures.graph.stagnn.STAGNN

.. _impl-rulforge.architectures.graph.stfa.STFA:

STFA
----

.. autoclass:: rulforge.architectures.graph.stfa.STFA

.. _impl-rulforge.architectures.graph.stgnn.STGNN:

STGNN
-----

.. autoclass:: rulforge.architectures.graph.stgnn.STGNN

.. _impl-rulforge.architectures.regressors.bayesian.BayesianHead:

BayesianHead
------------

.. autoclass:: rulforge.architectures.regressors.bayesian.BayesianHead

.. _impl-rulforge.architectures.regressors.dense.MLPHead:

MLPHead
-------

.. autoclass:: rulforge.architectures.regressors.dense.MLPHead

.. _impl-rulforge.architectures.regressors.dense.RULFailureHeads:

RULFailureHeads
---------------

.. autoclass:: rulforge.architectures.regressors.dense.RULFailureHeads

.. _impl-rulforge.architectures.regressors.dense.contrastive_mlp:

contrastive_mlp
---------------

.. autofunction:: rulforge.architectures.regressors.dense.contrastive_mlp

.. _impl-rulforge.architectures.regressors.dense.convolutional_mlp:

convolutional_mlp
-----------------

.. autofunction:: rulforge.architectures.regressors.dense.convolutional_mlp

.. _impl-rulforge.architectures.regressors.dense.dense_column:

dense_column
------------

.. autofunction:: rulforge.architectures.regressors.dense.dense_column

.. _impl-rulforge.architectures.regressors.dense.koopman_mlp:

koopman_mlp
-----------

.. autofunction:: rulforge.architectures.regressors.dense.koopman_mlp

.. _impl-rulforge.architectures.regressors.dense.linear:

linear
------

.. autofunction:: rulforge.architectures.regressors.dense.linear

.. _impl-rulforge.architectures.regressors.dense.recurrent_mlp:

recurrent_mlp
-------------

.. autofunction:: rulforge.architectures.regressors.dense.recurrent_mlp

.. _impl-rulforge.architectures.regressors.dense.siamese_mlp:

siamese_mlp
-----------

.. autofunction:: rulforge.architectures.regressors.dense.siamese_mlp

.. _impl-rulforge.architectures.regressors.evidential.EvidentialHead:

EvidentialHead
--------------

.. autoclass:: rulforge.architectures.regressors.evidential.EvidentialHead

.. _impl-rulforge.architectures.regressors.evidential.SigmoidColumnHead:

SigmoidColumnHead
-----------------

.. autoclass:: rulforge.architectures.regressors.evidential.SigmoidColumnHead

.. _impl-rulforge.architectures.regressors.gaussian.GaussianNet:

GaussianNet
-----------

.. autoclass:: rulforge.architectures.regressors.gaussian.GaussianNet

.. _impl-rulforge.architectures.regressors.gaussian.GaussianRegressionHead:

GaussianRegressionHead
----------------------

.. autoclass:: rulforge.architectures.regressors.gaussian.GaussianRegressionHead

.. _impl-rulforge.architectures.regressors.gaussian.PositiveGaussianHead:

PositiveGaussianHead
--------------------

.. autoclass:: rulforge.architectures.regressors.gaussian.PositiveGaussianHead

.. _impl-rulforge.architectures.regressors.gaussian.RegressorHead:

RegressorHead
-------------

.. autoclass:: rulforge.architectures.regressors.gaussian.RegressorHead

.. _impl-rulforge.architectures.regressors.sequence.GRUReadout:

GRUReadout
----------

.. autoclass:: rulforge.architectures.regressors.sequence.GRUReadout

.. _impl-rulforge.architectures.regressors.sequence.RULRegressor:

RULRegressor
------------

.. autoclass:: rulforge.architectures.regressors.sequence.RULRegressor

.. _impl-rulforge.models.attention.EncoderDecoder:

EncoderDecoder
--------------

.. autoclass:: rulforge.models.attention.EncoderDecoder

.. _impl-rulforge.models.bayesrul.GaussianRUL:

GaussianRUL
-----------

.. autoclass:: rulforge.models.bayesrul.GaussianRUL

.. _impl-rulforge.models.ceruleo.CNLSTM:

CNLSTM
------

.. autofunction:: rulforge.models.ceruleo.CNLSTM

.. _impl-rulforge.models.ceruleo.InceptionTime:

InceptionTime
-------------

.. autofunction:: rulforge.models.ceruleo.InceptionTime

.. _impl-rulforge.models.ceruleo.MSWRLRCN:

MSWRLRCN
--------

.. autofunction:: rulforge.models.ceruleo.MSWRLRCN

.. _impl-rulforge.models.ceruleo.MVCNN:

MVCNN
-----

.. autofunction:: rulforge.models.ceruleo.MVCNN

.. _impl-rulforge.models.ceruleo.MultiScaleConvolutional:

MultiScaleConvolutional
-----------------------

.. autofunction:: rulforge.models.ceruleo.MultiScaleConvolutional

.. _impl-rulforge.models.ceruleo.MultiTaskRUL:

MultiTaskRUL
------------

.. autofunction:: rulforge.models.ceruleo.MultiTaskRUL

.. _impl-rulforge.models.ceruleo.XCM:

XCM
---

.. autoclass:: rulforge.models.ceruleo.XCM

.. _impl-rulforge.models.ceruleo.XiangQiangJianQiao:

XiangQiangJianQiao
------------------

.. autofunction:: rulforge.models.ceruleo.XiangQiangJianQiao

.. _impl-rulforge.models.cnn.CNNRUL:

CNNRUL
------

.. autoclass:: rulforge.models.cnn.CNNRUL

.. _impl-rulforge.models.cnn_autoencoder.AutoencoderPretraining:

AutoencoderPretraining
----------------------

.. autoclass:: rulforge.models.cnn_autoencoder.AutoencoderPretraining

.. _impl-rulforge.models.cvae.CVAERUL:

CVAERUL
-------

.. autoclass:: rulforge.models.cvae.CVAERUL

.. _impl-rulforge.models.cvae_corrected.CorrectedCVAERUL:

CorrectedCVAERUL
----------------

.. autoclass:: rulforge.models.cvae_corrected.CorrectedCVAERUL

.. _impl-rulforge.models.gan.SRGANRUL:

SRGANRUL
--------

.. autoclass:: rulforge.models.gan.SRGANRUL

.. _impl-rulforge.models.koopman.KIDM:

KIDM
----

.. autoclass:: rulforge.models.koopman.KIDM

.. _impl-rulforge.models.lstm.RecurrentRUL:

RecurrentRUL
------------

.. autoclass:: rulforge.models.lstm.RecurrentRUL

.. _impl-rulforge.models.proposal.RankingRUL:

RankingRUL
----------

.. autoclass:: rulforge.models.proposal.RankingRUL

.. _impl-rulforge.models.pseudo_labels.StudentModel:

StudentModel
------------

.. autoclass:: rulforge.models.pseudo_labels.StudentModel

.. _impl-rulforge.models.pseudo_labels.TeacherModel:

TeacherModel
------------

.. autoclass:: rulforge.models.pseudo_labels.TeacherModel

.. _impl-rulforge.models.rvae_nahuel.NahuelRVAE:

NahuelRVAE
----------

.. autoclass:: rulforge.models.rvae_nahuel.NahuelRVAE

.. _impl-rulforge.models.sam_svae.SAMSVAE:

SAMSVAE
-------

.. autoclass:: rulforge.models.sam_svae.SAMSVAE

.. _impl-rulforge.models.siamese.SiameseNetwork:

SiameseNetwork
--------------

.. autoclass:: rulforge.models.siamese.SiameseNetwork

.. _impl-rulforge.models.similarity.SMSAE:

SMSAE
-----

.. autoclass:: rulforge.models.similarity.SMSAE

.. _impl-rulforge.models.temporal.TemporalPoolingRUL:

TemporalPoolingRUL
------------------

.. autoclass:: rulforge.models.temporal.TemporalPoolingRUL

.. _impl-rulforge.models.transformer.GCU_Transformer:

GCU_Transformer
---------------

.. autoclass:: rulforge.models.transformer.GCU_Transformer
