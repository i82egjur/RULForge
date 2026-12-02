"""Public access to the registered optimization objectives."""

from .components._loss_registry import available_losses, build_loss

__all__ = ["available_losses", "build_loss"]
