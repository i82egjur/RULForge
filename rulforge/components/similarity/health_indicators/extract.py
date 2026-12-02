"""Extract aligned health trajectories from padded model inputs."""

import torch


def predict_health_indicator(model, loader, device):
    """Predict health indicator.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    loader : iterable or None
        Batches matching the model's sampling contract.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU.

    Returns
    -------
    list of numpy.ndarray
        One chronological health-indicator vector per trajectory.
    """
    model.eval()
    H_pred = []
    with torch.no_grad():
        for x_batch, _, mask in loader:
            x_batch = x_batch.to(device)
            mask    = mask.to(device)
            # forward en la parte encoder → obtenemos l_pred
            _, l_pred, _, mask = model(x_batch, mask=mask, return_context=True)
            # l_pred: [B, T, 1] → pásalo a numpy y quita la última dim
            H_pred.extend([seq[valid].cpu().numpy() for seq, valid in zip(l_pred.squeeze(-1), mask)])
    return H_pred
