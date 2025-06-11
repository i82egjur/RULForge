from typing import Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import random
import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.contrastive_enhance.architecture import ContrastiveLSTM
from data_management.contrastive_enhanced import RULDataset
from models.contrastive_enhance.contrastive_utils import *

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler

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
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device = torch.device('cpu'),
    pretrain_epochs: int = 100,
    contrastive_epochs: int = 400,
    lr: float = 1e-3,
    alpha_E: float = 10.0,
    alpha_A: float = 50.0,
    anchor_update_freq: int = 10,
    early_stopping_patience: int = 50,
    test_loader=None,
    scaler_RUL: MinMaxScaler = None
) -> nn.Module:
    
    
    # Asumimos que train_loader.anchor_windows y anchor_ruls ya existen
    anchor_windows = train_loader.anchor_windows.to(device)
    anchor_ruls    = train_loader.anchor_ruls.to(device)

    # Modelo y optimizador
    input_dim = anchor_windows.shape[-1]
    model = ContrastiveLSTM(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)


    anchor_ds = RULDataset(anchor_windows.cpu().numpy(),
                           anchor_ruls.cpu().numpy())
    anchor_loader = DataLoader(anchor_ds,
                               batch_size=anchor_windows.shape[0],
                               shuffle=True)
    best_val = float('inf')
    patience = 0
    for epoch in range(pretrain_epochs):
        model.train()
        for x, y in anchor_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = compute_anchor_loss(pred, y)
            loss.backward()
            optimizer.step()

        # validación en escala ORIGINAL
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                # des-normalizar
                p_un = unscale_rul(pred, scaler_RUL)
                y_un = unscale_rul(y,      scaler_RUL)
                val_losses.append(F.mse_loss(pred, y).item())
        avg_val = sum(val_losses) / len(val_losses)

        if avg_val < best_val:
            best_val = avg_val
            best_state = model.state_dict()
            patience = 0
        else:
            patience += 1
            if patience >= early_stopping_patience:
                print("Early stopping pretraining.")
                break
        print(f"[Pretrain {epoch+1}/{pretrain_epochs}] val RMSE orig: {avg_val:.4f}")

    # cargar mejor modelo preentrenado
    model.load_state_dict(best_state)

    # ------------------------------------------------
    # 2) CALCULO DE FISHER INFO y THETA_STAR para EWC
    # ------------------------------------------------
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    model.eval()
    for x, y in anchor_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = compute_anchor_loss(pred, y)
        loss.backward()
        for n, p in model.named_parameters():
            fisher[n] += p.grad.detach() ** 2
    for n in fisher:
        fisher[n] /= len(anchor_loader)
    theta_star = {n: p.detach().clone() for n, p in model.named_parameters()}

    # -------------------------------
    # 3) CONTRASTIVE + EWC + ANCHOR
    # -------------------------------
    best_val = float('inf')
    patience = 0
    model.train()

    for epoch in range(contrastive_epochs):
        print(f"[Contrastive {epoch+1}/{contrastive_epochs}]")
        for batch_idx, (x_i, x_j, delta) in enumerate(train_loader):
            x_i, x_j, delta = x_i.to(device), x_j.to(device), delta.to(device)
            optimizer.zero_grad()

            # Contrastive loss
            out_i = model(x_i)
            out_j = model(x_j)
            out_i    = unscale_rul(out_i, scaler_RUL)
            out_j  = unscale_rul(out_j,    scaler_RUL)
            delta  = unscale_rul(delta,    scaler_RUL)

            loss_C = compute_contrastive_loss(out_i, out_j, delta)

            # Anchor loss (si toca según freq) en escala original
            anchor_pred = model(anchor_windows)
            pred_un    = unscale_rul(anchor_pred, scaler_RUL)
            target_un  = unscale_rul(anchor_ruls,    scaler_RUL)
            loss_E = ewc_penalty(model, fisher, theta_star)

            if batch_idx % anchor_update_freq == 0:
                loss_A = compute_anchor_loss(pred_un, target_un)
                loss = loss_C + alpha_A * loss_A + alpha_E * loss_E

            else:
                #loss_A = torch.tensor(0.0, device=device)
                loss = loss_C + alpha_E * loss_E

            # EWC penalty
            # Pérdida total
            #loss = loss_C + alpha_A * loss_A + alpha_E * loss_E
            loss.backward()
            optimizer.step()

        # validación en escala original
        
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_idx, (x_i, x_j, delta) in enumerate(val_loader):
                x_i, x_j, delta = x_i.to(device), x_j.to(device), delta.to(device)
                optimizer.zero_grad()

                # Contrastive loss
                out_i = model(x_i)
                out_j = model(x_j)
                out_i    = unscale_rul(out_i, scaler_RUL)
                out_j  = unscale_rul(out_j,    scaler_RUL)
                delta  = unscale_rul(delta,    scaler_RUL)
                loss_C = compute_contrastive_loss(out_i, out_j, delta)

                # Anchor loss (si toca según freq) en escala original
                anchor_pred = model(anchor_windows)
                pred_un    = unscale_rul(anchor_pred, scaler_RUL)
                target_un  = unscale_rul(anchor_ruls,    scaler_RUL)
                loss_E = ewc_penalty(model, fisher, theta_star)

                if batch_idx % anchor_update_freq == 0:
                    loss_A = compute_anchor_loss(pred_un, target_un)
                    loss = loss_C + alpha_A * loss_A + alpha_E * loss_E

                else:
                    #loss_A = torch.tensor(0.0, device=device)
                    loss = loss_C + alpha_E * loss_E


                # EWC penalty

                # Pérdida total
                val_losses.append(loss.item())
        avg_val = sum(val_losses) / len(val_losses)

        if avg_val < best_val:
            best_val = avg_val
            best_state = model.state_dict()
            patience = 0
        else:
            patience += 1
            if patience >= early_stopping_patience:
                print("Early stopping contrastive.")
                break
        print(f"  val RMSE orig: {avg_val:.4f}")
        model.train()

    model.load_state_dict(best_state)
    return model