
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.contrastive_loss.architecture import *
from data_management.contrastive_enhanced import RULDataset
from models.contrastive_enhance.contrastive_utils import *
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from models.contrastive_loss.losses import *

class CombinedModel(nn.Module):
    """Wrapper que une encoder contrastivo y cabezal de regresión."""
    def __init__(self, encoder: nn.Module, reg_head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.reg_head = reg_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.encoder(x)            # (B, hidden_dim)
        return self.reg_head(emb)  # (B,)


def unscale_rul(scaled_tensor: torch.Tensor, scaler_RUL: MinMaxScaler) -> torch.Tensor:
    """
    Deshace la normalización MinMaxScaler sobre un tensor de RUL escalado [0,1].
    scaler_RUL: MinMaxScaler entrenado sobre las RUL originales.
    scaled_tensor: tensor PyTorch con valores en [0,1].
    Devuelve un tensor con la RUL en su escala original.
    """
    rul_min   = scaler_RUL.data_min_[0]
    rul_range = scaler_RUL.data_max_[0] - rul_min
    return scaled_tensor * rul_range + rul_min


def train_contrastive(
    train_loaders,
    val_loaders,
    device: torch.device = torch.device('cpu'),
    pretrain_epochs: int = 100,
    lr: float = 1e-2,
    early_stopping_patience: int = 20,
    test_loader=None,
    scaler_RUL: MinMaxScaler = None
) -> nn.Module:

    # Determinar input_dim de forma única
    sup_train_loader, ctr_train_loader = train_loaders
    sup_val_loader,   ctr_val_loader   = val_loaders
    lambda_anchor = 1
    # 1) Instanciar encoder + projector
    # obtener input_dim del batch supervisado
    x0, _ = next(iter(sup_train_loader))
    input_dim  = x0.shape[-1]   # num_features
    hidden_dim = 64
    proj_dim   = 32

    # 1) encoder + proyector separados
    encoder   = SimpleContrastiveLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        dropout=0.1
    ).to(device)

    projector = ProjectionHead(
        input_dim=hidden_dim,
        proj_dim=proj_dim
    ).to(device)
    optim_ctr = torch.optim.Adam(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=lr, weight_decay=1e-5
    )
    sched_ctr = torch.optim.lr_scheduler.ReduceLROnPlateau(optim_ctr, 'min', factor=0.5, patience=10, verbose=True)

    best_ctr_loss = float('inf')
    patience_ctr = 0

    # ——— Pre-entrenamiento contrastivo ———
    for epoch in range(1, pretrain_epochs + 1):
        encoder.train(); projector.train()
        total_loss = 0.0
        for (v1, v2), rul in ctr_train_loader:
            v1, v2, rul = v1.to(device), v2.to(device), rul.to(device)
            z1 = projector(encoder(v1))
            z2 = projector(encoder(v2))
            loss_c = supcr_loss(z1, z2, rul)
            emb  = encoder(v1)
            loss_a = anchor_loss(emb, rul)
            loss = loss_c + lambda_anchor * loss_a

            optim_ctr.zero_grad()
            loss.backward()
            optim_ctr.step()

            total_loss += loss.item() * v1.size(0)
        avg_loss = total_loss / len(ctr_train_loader.dataset)

        # Validación contrastiva
        encoder.eval(); projector.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (v1, v2), rul in ctr_val_loader:
                v1, v2, rul = v1.to(device), v2.to(device), rul.to(device)
                z1 = projector(encoder(v1))
                z2 = projector(encoder(v2))
                val_loss += supcr_loss(z1, z2, rul).item() * v1.size(0)
        avg_val_loss = val_loss / len(ctr_val_loader.dataset)
        sched_ctr.step(avg_val_loss)

        if avg_val_loss < best_ctr_loss:
            best_ctr_loss = avg_val_loss
            best_state = {
                'enc': encoder.state_dict(),
                'proj': projector.state_dict()
            }
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= early_stopping_patience:
                print(f"[Contrastive] Early stopping at epoch {epoch}")
                break

        print(f"[Contrastive E{epoch}] train={avg_loss:.4f}  val={avg_val_loss:.4f}")

    # Cargar mejor encoder + proj
    encoder.load_state_dict(best_state['enc'])
    projector.load_state_dict(best_state['proj'])

    # 2) Congelar encoder y proyector
    for p in encoder.parameters():   p.requires_grad = False
    for p in projector.parameters(): p.requires_grad = False

    # 3) Entrenar cabezal de regresión
    reg_head = RegressionHead(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim // 2
        ).to(device)
    optim_reg = torch.optim.Adam(reg_head.parameters(), lr=lr, weight_decay=1e-5)
    sched_reg = torch.optim.lr_scheduler.ReduceLROnPlateau(optim_reg, 'min', factor=0.5, patience=5, verbose=True)

    best_rmse = float('inf')
    patience_reg = 0

    for epoch in range(1, pretrain_epochs + 1):
        reg_head.train()
        for x, rul in sup_train_loader:
            x, rul = x.to(device), rul.to(device)
            emb = encoder(x)                          # (B, hidden_dim)
            y_pred = reg_head(emb)         # (B,)
            loss = F.mse_loss(y_pred, rul)
            optim_reg.zero_grad()
            loss.backward()
            optim_reg.step()
         # — Validación —  
        reg_head.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, rul_scaled in sup_val_loader:
                x = x.to(device)
                # 1) Recuperar RUL original
                y_true_orig = unscale_rul(rul_scaled.to(device), scaler_RUL).cpu().numpy()
                # 2) Predicción escalada -> original
                y_pred_scaled = reg_head(encoder(x)).cpu()
                y_pred_orig   = unscale_rul(y_pred_scaled, scaler_RUL).numpy()

                preds.append(y_pred_orig)
                trues.append(y_true_orig)

        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        rmse = np.sqrt(np.mean((trues - preds)**2))
        sched_reg.step(rmse)

        if rmse < best_rmse:
            best_rmse = rmse
            best_reg_state = reg_head.state_dict()
            patience_reg = 0
        else:
            patience_reg += 1
            if patience_reg >= early_stopping_patience // 2:
                print(f"[Regression] Early stopping at epoch {epoch}")
                break

        print(f"[Regression E{epoch}] val RMSE: {rmse:.3f}")

    # Cargar mejor cabezal
    reg_head.load_state_dict(best_reg_state)

    return CombinedModel(encoder, reg_head)