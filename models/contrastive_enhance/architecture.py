import torch
import torch.nn as nn

class ContrastiveLSTM_prev(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        """
        Arquitectura basada únicamente en LSTM para RUL prediction.
        - input_dim: número de features por timestamp
        - hidden_dim: dimensión de la capa oculta de LSTM y proyección
        - num_layers: número de capas LSTM
        - dropout: dropout entre capas LSTM
        """
        super().__init__()
        # LSTM como extractor de características temporales
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        # MLP ligero sobre la última hidden state
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Regresor final a un valor de RUL
        self.regressor = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: tensor (batch_size, seq_len, input_dim)
        retorna: tensor (batch_size,) con la predicción de RUL
        """
        # Paso por LSTM
        outputs, (h_n, c_n) = self.lstm(x)
        # h_n[-1] es la última hidden state de la última capa
        h_last = h_n[-1]  # (batch_size, hidden_dim)
        # Proyecto características
        feat = self.projector(h_last)
        # Regresión final
        rul_pred = self.regressor(feat).squeeze(-1)
        return rul_pred


class ContrastiveLSTM(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=100,
            num_layers=2,
            batch_first=True
        )
        self.projector = nn.Sequential(
            nn.Linear(100, 50),
            nn.ReLU()
        )
        self.regressor = nn.Linear(50, 1)
        nn.init.zeros_(self.regressor.bias)
        nn.init.kaiming_uniform_(self.regressor.weight, nonlinearity='relu')


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        outputs, (h_n, _) = self.lstm(x)
        h_last = outputs[:,-1,:]
        feat = self.projector(h_last)
        rul_pred = self.regressor(feat).squeeze(-1)
        return rul_pred
