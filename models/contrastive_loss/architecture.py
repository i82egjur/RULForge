import torch
import torch.nn as nn

class SimpleContrastiveLSTM(nn.Module):
    """
    Encoder LSTM sin proyector: devuelve un embedding de tamaño `hidden_dim`.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, input_dim)
        _, (h_n, _) = self.lstm(x)
        emb = h_n[-1]  # último estado oculto de la última capa: (B, hidden_dim)
        return emb


class ProjectionHead(nn.Module):
    """
    MLP para mapear hidden_dim -> proj_dim (espacio contrastivo).
    """
    def __init__(
        self,
        input_dim: int,   # == hidden_dim
        proj_dim: int = 32,
        hidden_dim: int = None
    ):
        super().__init__()
        hidden = hidden_dim or (input_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim)
        return self.net(x)  # (B, proj_dim)


class RegressionHead(nn.Module):
    """
    Cabezal de regresión hidden_dim -> hidden_dim//2 -> 1
    """
    def __init__(
        self,
        input_dim: int,   # == hidden_dim
        hidden_dim: int = 32,
        output_dim: int = 1
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim)
        y = self.net(x)
        return y.squeeze(-1)  # (B,)
