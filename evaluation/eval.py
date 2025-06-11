from evaluation import eval_contrastive_enhanced
from evaluation import eval_similarity
from evaluation import eval_contrastive_loss


import torch

def eval_method(method, test_loader, model, train_loader=None, scaler_RUL=None):
    if method == "similarity":
        
        HI_training = eval_similarity.extract_hi_training(model, train_loader)
        return eval_similarity.eval_method_similarity(test_loader, HI_training)
    
    if method == "contrastive-enhanced":
        return eval_contrastive_enhanced.evaluate_rmse(model, test_loader, device=torch.device("cpu"), scaler_RUL=scaler_RUL)
    if method == "contrastive-loss":
        return eval_contrastive_loss.evaluate_rmse(model, test_loader, device=torch.device("cpu"), scaler_RUL=scaler_RUL)
