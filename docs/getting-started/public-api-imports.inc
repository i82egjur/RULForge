Canonical imports
-----------------

.. list-table::
   :header-rows: 1

   * - Import
     - Role
   * - ``from rulforge import Evaluator``
     - discovery and evaluation
   * - ``from rulforge import __version__``
     - metadata
   * - ``from rulforge import available_losses``
     - discovery and evaluation
   * - ``from rulforge import available_methods``
     - discovery and evaluation
   * - ``from rulforge import available_metrics``
     - discovery and evaluation
   * - ``from rulforge import available_pretraining_losses``
     - discovery and evaluation
   * - ``from rulforge import available_regression_losses``
     - discovery and evaluation
   * - ``from rulforge import available_training_protocols``
     - discovery and evaluation
   * - ``from rulforge import complete_architectures``
     - discovery and evaluation
   * - ``from rulforge import component_catalog``
     - discovery and evaluation
   * - ``from rulforge.components.contracts import BaseDecoder``
     - contracts
   * - ``from rulforge.components.contracts import BaseEncoder``
     - contracts
   * - ``from rulforge.components.contracts import BaseLoss``
     - contracts
   * - ``from rulforge.components.contracts import BaseProjector``
     - contracts
   * - ``from rulforge.components.contracts import BaseRULModel``
     - contracts
   * - ``from rulforge.components.contracts import BaseRegressor``
     - contracts
   * - ``from rulforge.components.decoders import AttentionDecoder``
     - decoders
   * - ``from rulforge.components.decoders import KoopmanDecoder``
     - decoders
   * - ``from rulforge.components.decoders import MLPDecoder``
     - decoders
   * - ``from rulforge.components.decoders import Seq2SeqDecoder``
     - decoders
   * - ``from rulforge.components.decoders import SimilarityDecoder``
     - decoders
   * - ``from rulforge.components.decoders import TemporalConvDecoder``
     - decoders
   * - ``from rulforge.components.distributions import SurvivalDistribution``
     - distributions
   * - ``from rulforge.components.distributions import WeightPosterior``
     - distributions
   * - ``from rulforge.components.encoders import CompactTemporalEncoder``
     - encoders
   * - ``from rulforge.components.encoders import ConvolutionalRBM``
     - encoders
   * - ``from rulforge.components.encoders import DeVolInceptionEncoder``
     - encoders
   * - ``from rulforge.components.encoders import DenseVariationalEncoder``
     - encoders
   * - ``from rulforge.components.encoders import FlipoutLSTMEncoder``
     - encoders
   * - ``from rulforge.components.encoders import GRUEncoder``
     - encoders
   * - ``from rulforge.components.encoders import GatedTransformerEncoder``
     - encoders
   * - ``from rulforge.components.encoders import LSTMEncoder``
     - encoders
   * - ``from rulforge.components.encoders import MaskedVariationalLSTM``
     - encoders
   * - ``from rulforge.components.encoders import PooledConv``
     - encoders
   * - ``from rulforge.components.encoders import ProbabilisticLSTM``
     - encoders
   * - ``from rulforge.components.encoders import SAMBiGRU``
     - encoders
   * - ``from rulforge.components.encoders import SimilarityEncoder``
     - encoders
   * - ``from rulforge.components.encoders import StackedLSTM``
     - encoders
   * - ``from rulforge.components.encoders import TemporalConvEncoder``
     - encoders
   * - ``from rulforge.components.inference import DeepEnsemble``
     - inference
   * - ``from rulforge.components.inference import TrajectorySimilarity``
     - inference
   * - ``from rulforge.components.inference import dropout_inference``
     - inference
   * - ``from rulforge.components.inference import gaussian_moments``
     - inference
   * - ``from rulforge.components.inference import predict_health_indicator``
     - inference
   * - ``from rulforge.components.inference import prediction_interval``
     - inference
   * - ``from rulforge.components.layers import LinearFlipout``
     - layers
   * - ``from rulforge.components.layers import MultiHeadSelfAttention``
     - layers
   * - ``from rulforge.components.layers import SameConv1d``
     - layers
   * - ``from rulforge.components.layers import SameConv2d``
     - layers
   * - ``from rulforge.components.layers import VariationalAffine``
     - layers
   * - ``from rulforge.components.losses import BCEWithLogitsLoss``
     - losses
   * - ``from rulforge.components.losses import CRPSLoss``
     - losses
   * - ``from rulforge.components.losses import CoxLikelihood``
     - losses
   * - ``from rulforge.components.losses import DiscreteLikelihood``
     - losses
   * - ``from rulforge.components.losses import GaussianKL``
     - losses
   * - ``from rulforge.components.losses import MAELoss``
     - losses
   * - ``from rulforge.components.losses import NLLLoss``
     - losses
   * - ``from rulforge.components.losses import SmoothL1Loss``
     - losses
   * - ``from rulforge.components.losses import SquaredErrorLoss``
     - losses
   * - ``from rulforge.components.losses import TemporalDisplacementCRPSLoss``
     - losses
   * - ``from rulforge.components.losses import WeibullLikelihood``
     - losses
   * - ``from rulforge.components.losses import bayesian_gaussian``
     - losses
   * - ``from rulforge.components.losses import evidential_nll``
     - losses
   * - ``from rulforge.components.losses import ewc_penalty``
     - losses
   * - ``from rulforge.components.losses import gan_censored``
     - losses
   * - ``from rulforge.components.losses import graph_smoothness``
     - losses
   * - ``from rulforge.components.losses import koopman_consistency``
     - losses
   * - ``from rulforge.components.losses import negative_weight_elbo``
     - losses
   * - ``from rulforge.components.losses import pooling_kl``
     - losses
   * - ``from rulforge.components.losses import rbm_contrastive_divergence``
     - losses
   * - ``from rulforge.components.losses import sequential_elbo``
     - losses
   * - ``from rulforge.components.losses import siamese_mae``
     - losses
   * - ``from rulforge.components.losses import similarity_reconstruction``
     - losses
   * - ``from rulforge.components.losses import supcr_loss``
     - losses
   * - ``from rulforge.components.losses import variational_mse``
     - losses
   * - ``from rulforge.components.networks import ASTGCNN``
     - networks
   * - ``from rulforge.components.networks import AttentionLSTM``
     - networks
   * - ``from rulforge.components.networks import AutoencoderPretraining``
     - networks
   * - ``from rulforge.components.networks import CNLSTM``
     - networks
   * - ``from rulforge.components.networks import CNN``
     - networks
   * - ``from rulforge.components.networks import ConditionalGenerator``
     - networks
   * - ``from rulforge.components.networks import DVGTformer``
     - networks
   * - ``from rulforge.components.networks import DistillationRegressor``
     - networks
   * - ``from rulforge.components.networks import EncodedRegressor``
     - networks
   * - ``from rulforge.components.networks import FCSTGNN``
     - networks
   * - ``from rulforge.components.networks import GCUTransformer``
     - networks
   * - ``from rulforge.components.networks import GRUCM``
     - networks
   * - ``from rulforge.components.networks import GaussianRUL``
     - networks
   * - ``from rulforge.components.networks import HAGCN``
     - networks
   * - ``from rulforge.components.networks import HierCorrPool``
     - networks
   * - ``from rulforge.components.networks import InceptionTime``
     - networks
   * - ``from rulforge.components.networks import LOGO``
     - networks
   * - ``from rulforge.components.networks import LSTM``
     - networks
   * - ``from rulforge.components.networks import LSTMAutoencoder``
     - networks
   * - ``from rulforge.components.networks import MVCNN``
     - networks
   * - ``from rulforge.components.networks import RGCNU``
     - networks
   * - ``from rulforge.components.networks import RULDiscriminator``
     - networks
   * - ``from rulforge.components.networks import SMSAE``
     - networks
   * - ``from rulforge.components.networks import STAGNN``
     - networks
   * - ``from rulforge.components.networks import STConv``
     - networks
   * - ``from rulforge.components.networks import STFA``
     - networks
   * - ``from rulforge.components.networks import STGNN``
     - networks
   * - ``from rulforge.components.operators import ConditionedOperator``
     - operators
   * - ``from rulforge.components.operators import GaussianRegressionHead``
     - operators
   * - ``from rulforge.components.operators import KoopmanOperator``
     - operators
   * - ``from rulforge.components.projectors import DenseProjection``
     - projectors
   * - ``from rulforge.components.projectors import Flatten``
     - projectors
   * - ``from rulforge.components.projectors import GaussianProjection``
     - projectors
   * - ``from rulforge.components.projectors import Identity``
     - projectors
   * - ``from rulforge.components.projectors import LastState``
     - projectors
   * - ``from rulforge.components.projectors import LastStep``
     - projectors
   * - ``from rulforge.components.projectors import LatentProjection``
     - projectors
   * - ``from rulforge.components.projectors import Linear``
     - projectors
   * - ``from rulforge.components.projectors import ProjectionHead``
     - projectors
   * - ``from rulforge.components.projectors import ProjectorPipeline``
     - projectors
   * - ``from rulforge.components.projectors import SelfAttentionPooling``
     - projectors
   * - ``from rulforge.components.projectors import SequenceProjection``
     - projectors
   * - ``from rulforge.components.projectors import TemporalAverage``
     - projectors
   * - ``from rulforge.components.regressors import AffineMomentHead``
     - regressors
   * - ``from rulforge.components.regressors import BayesianHead``
     - regressors
   * - ``from rulforge.components.regressors import EvidentialHead``
     - regressors
   * - ``from rulforge.components.regressors import GRUReadout``
     - regressors
   * - ``from rulforge.components.regressors import GaussianNet``
     - regressors
   * - ``from rulforge.components.regressors import LeastSquaresReadout``
     - regressors
   * - ``from rulforge.components.regressors import MLPHead``
     - regressors
   * - ``from rulforge.components.regressors import PositiveGaussianHead``
     - regressors
   * - ``from rulforge.components.regressors import RULRegressor``
     - regressors
   * - ``from rulforge.components.regressors import SigmoidColumnHead``
     - regressors
   * - ``from rulforge.components.regressors import SurvivalHead``
     - regressors
   * - ``from rulforge.components.regressors import WeibullPHHead``
     - regressors
   * - ``from rulforge.components.training import Alternating``
     - training
   * - ``from rulforge.components.training import Frozen``
     - training
   * - ``from rulforge.components.training import Joint``
     - training
   * - ``from rulforge.components.training import ParameterSelection``
     - training
   * - ``from rulforge.components.training import Progressive``
     - training
   * - ``from rulforge.components.training import ReadoutAfterContrastive``
     - training
   * - ``from rulforge.components.training import RollingValidationStop``
     - training
   * - ``from rulforge.components.training import ScheduledReadout``
     - training
   * - ``from rulforge.components.training import Standard``
     - training
   * - ``from rulforge.data import FeatureExtractor``
     - data
   * - ``from rulforge.data import SensorPartitions``
     - data
   * - ``from rulforge.data import SurvivalTarget``
     - data
   * - ``from rulforge.data import TrajectoryMetadata``
     - data
   * - ``from rulforge import evaluate_predictions``
     - discovery and evaluation
   * - ``from rulforge.losses import build_loss``
     - losses
   * - ``from rulforge import method_catalog``
     - discovery and evaluation
   * - ``from rulforge.methods import AE``
     - estimator
   * - ``from rulforge.methods import CBHRL``
     - estimator
   * - ``from rulforge.methods import CVAE``
     - estimator
   * - ``from rulforge.methods import CoxPH``
     - estimator
   * - ``from rulforge.methods import DeepEnsembleRegression``
     - estimator
   * - ``from rulforge.methods import DeepHit``
     - estimator
   * - ``from rulforge.methods import DirectRegression``
     - estimator
   * - ``from rulforge.methods import DiscreteWeibullRUL``
     - estimator
   * - ``from rulforge.methods import FlipoutRegression``
     - estimator
   * - ``from rulforge.methods import HeteroscedasticRegression``
     - estimator
   * - ``from rulforge.methods import KIDM``
     - estimator
   * - ``from rulforge.methods import KoopmanVAE``
     - estimator
   * - ``from rulforge.methods import LocalReparameterizationRegression``
     - estimator
   * - ``from rulforge.methods import MCDropoutRegression``
     - estimator
   * - ``from rulforge.methods import RBM``
     - estimator
   * - ``from rulforge.methods import RVAE``
     - estimator
   * - ``from rulforge.methods import RVE``
     - estimator
   * - ``from rulforge.methods import RadialVariationalRegression``
     - estimator
   * - ``from rulforge.methods import SAMSVAE``
     - estimator
   * - ``from rulforge.methods import SRGAN``
     - estimator
   * - ``from rulforge.methods import SSL``
     - estimator
   * - ``from rulforge.methods import Siamese``
     - estimator
   * - ``from rulforge.methods import Similarity``
     - estimator
   * - ``from rulforge.methods import StatisticalPseudoLabels``
     - estimator
   * - ``from rulforge.methods import USL``
     - estimator
   * - ``from rulforge.methods import WeibullRUL``
     - estimator
   * - ``from rulforge import reconstruction_architectures``
     - discovery and evaluation
