import torch
from torch.utils.data import DataLoader
import math

def compute_loss(x_pred: torch.Tensor,
                 x_true: torch.Tensor,
                 l_pred: torch.Tensor,
                 l_true: torch.Tensor,
                 omega1: float,
                 omega2: float) -> torch.Tensor:
    """
    L = ω1 * MSE(x_pred, x_true)
      + ω2 * MSE(l_pred, l_true)
    """
    mse = torch.nn.MSELoss()
    recon_loss = mse(x_pred, x_true)
    # l_pred: [B, T, 1], l_true: [B, T] -> unsqueeze to match
    supervise_loss = mse(l_pred.squeeze(-1), l_true)
    return omega1 * recon_loss + omega2 * supervise_loss


class Trainer:
    def __init__(self, model: torch.nn.Module, optimizer, cfg, device):
        self.model = model
        self.opt = optimizer
        self.cfg = cfg
        self.device = device

    def train_epoch(self, loader: DataLoader) -> float:
        """
        One epoch training loop over 'loader'.
        Returns average training loss.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for x_batch, h_batch, mask in loader:
            x_batch = x_batch.to(self.device)
            h_batch = h_batch.to(self.device)
            mask = mask.to(self.device)

            # Forward
            x_pred, l_pred = self.model(x_batch, mask=mask)

            # Compute loss
            loss = compute_loss(
                x_pred, x_batch,
                l_pred, h_batch,
                self.cfg.OMEGA_1, self.cfg.OMEGA_2
            )

            # Backward
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(1, n_batches)

    def validate_epoch(self, loader: DataLoader) -> float:
        """
        One epoch validation loop over 'loader'.
        Returns average validation loss.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for x_batch, h_batch, mask in loader:
                x_batch = x_batch.to(self.device)
                h_batch = h_batch.to(self.device)
                mask = mask.to(self.device)

                x_pred, l_pred = self.model(x_batch, mask=mask)

                loss = compute_loss(
                    x_pred, x_batch,
                    l_pred, h_batch,
                    self.cfg.OMEGA_1, self.cfg.OMEGA_2
                )

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(1, n_batches)

    def fit(self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int):
        """
        Full training loop: alternates train/val, saves best model.
        """
        best_val_loss = float('inf')
        best_epoch = -1

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)

            print(f"Epoch {epoch}/{epochs} — "
                  f"Train Loss: {train_loss:.4f} — "
                  f"Val Loss: {val_loss:.4f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(self.model.state_dict(), "best_model.pth")
                print(f"  ↳ New best model saved at epoch {epoch}")

        print(f"Training complete. Best val loss {best_val_loss:.4f} at epoch {best_epoch}")