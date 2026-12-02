"""Resolve the device used by a RUL experiment."""
import torch


def select_device(device=None):
    """Use an explicit device or select CUDA when available."""
    return torch.device(device if device is not None else
                        ("cuda" if torch.cuda.is_available() else "cpu"))


def move_batch(batch, device):
    """Transfer tensors in nested tuples, lists and dictionaries."""
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, (tuple, list)):
        return tuple(move_batch(value, device) for value in batch)
    if isinstance(batch, dict):
        return {key: move_batch(value, device) for key, value in batch.items()}
    return batch
