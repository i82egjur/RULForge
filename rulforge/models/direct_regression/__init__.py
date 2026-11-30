"""Direct regression RUL methods."""

from .._fitting import _FittableModel
from .cnn.cnn import CNN
from .graph.astgcnn.model import ASTGCNN
from .graph.dvgtformer.model import DVGTformer
from .graph.fc_stgnn.model import FCSTGNN
from .graph.gru_cm.model import GRUCM
from .graph.hagcn.model import HAGCN
from .graph.logo.model import LOGO
from .graph.rgcnu.model import RGCNU
from .graph.stagnn.model import STAGNN
from .graph.st_conv.model import STConv
from .graph.stfa_model import STFA
from .graph.stgnn_model import STGNN
from .graph.hiercorrpool.model import HierCorrPool
from .lstm.lstm import LSTM
from .multiview import MVCNN
from .seq2seq.seq2seq import AttentionLSTM
from .transformer.transformer import GCUTransformer


__all__ = [
    "ASTGCNN", "AttentionLSTM", "CNN", "CNLSTM", "DVGTformer", "FCSTGNN",
    "GCUTransformer", "GRUCM", "HAGCN", "HierCorrPool", "InceptionTime",
    "LOGO", "LSTM", "MVCNN",
    "RGCNU", "STAGNN", "STConv", "STFA", "STGNN",
]

from .cnlstm import CNLSTM
from .inception import InceptionTime
