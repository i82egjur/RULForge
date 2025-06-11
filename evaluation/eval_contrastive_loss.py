import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.preprocessing import minmax_scale
def evaluate_rmse(model, test_loader, device=torch.device("cpu"), scaler_RUL=None) -> float:
    """
    Evalúa el RMSE del modelo sobre el test_loader.
    Asume que cada muestra en el loader es (window, true_rul).
    """
    model.eval()
    preds = []
    targets = []

    with torch.no_grad():
        for x, y_true in test_loader:
            x = x.to(device)
            y_true = y_true.to(device)
            y_pred = model(x)
            preds.append(y_pred.cpu().numpy())
            targets.append(y_true.cpu().numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    #preds = minmax_scale(preds, feature_range=(np.min(targets), np.max(targets)))

    targets_diff = np.diff(targets) > 0
    #targets = targets[:-1][targets_diff]
    #preds = preds[:-1][targets_diff]
    if scaler_RUL is not None:
        targets = scaler_RUL.inverse_transform(targets.reshape(-1, 1)).flatten()
        preds = scaler_RUL.inverse_transform(preds.reshape(-1, 1)).flatten()
    
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    print(rmse)



    #quit()


    print(targets)
    print(preds)

   
    plt.plot(preds)
    plt.plot(targets)
    plt.show()

    return rmse