import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from models.pseudoLabel.architecture import *



def train(train_loader, val_loader, test_loader=None, scaler_RUL=None, device=torch.device('cpu')):
    """
    Train the teacher and student models with online distillation.

    Args:
        train_loader, val_loader, test_loader: DataLoaders
        method (str): Keyword to select training strategy.
        scaler_RUL: fitted scaler
        device: computation device

    Returns:
        trained student model
    """
    # 1. Initialize teacher and train offline
    input_dim = next(iter(train_loader))[0].shape[-1]
    teacher = TeacherModel(input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer_t = optim.Adam(teacher.parameters(), lr=1e-3)
    # TODO: add adaptation losses (MMD, CORAL) if method requires

    # Offline teacher training
    for epoch in range(10):
        teacher.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            pred = teacher(Xb)
            loss = criterion(pred.squeeze(), yb)
            optimizer_t.zero_grad()
            loss.backward()
            optimizer_t.step()
    
    # 2. Initialize student
    student = StudentModel(input_dim).to(device)
    optimizer_s = optim.Adam(student.parameters(), lr=1e-4)

    # 3. Online distillation loop over sequential blocks (emulated by val_loader here)
    for Xb, yb in val_loader:
        Xb, yb = Xb.to(device), yb.to(device)
        # Pseudo-labels via stochastic process: placeholder
        pseudo = yb  # TODO: replace with Wiener process posterior
        # Soft-labels from teacher
        with torch.no_grad():
            soft = teacher(Xb).squeeze()
        # Student update
        student.train()
        pred_s = student(Xb).squeeze()
        alpha = 0.5
        loss_s = alpha * criterion(pred_s, soft) + (1 - alpha) * criterion(pred_s, pseudo)
        optimizer_s.zero_grad()
        loss_s.backward()
        optimizer_s.step()

    return student
