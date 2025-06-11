
import torch
from torch import nn, optim

class TeacherModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        # take last time step
        h = out[:, -1, :]
        return self.regressor(h)


class StudentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=2):
        super().__init__()
        self.lstm_inc = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.regressor = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm_inc(x)
        h = out[:, -1, :]
        return self.regressor(h)
