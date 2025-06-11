from models import similarity 
from models import contrastive_enhance 
from models import contrastive_loss 
from models import pseudoLabel 


def train_method(train_loader, val_loader, test_loader, method, scaler_RUL=None):
    if method == "similarity":
        model = similarity.model_similarity.train_method_similarity(train_loader, val_loader)

    if method == "contrastive-enhanced":
        model = contrastive_enhance.trainer.train_contrastive(train_loader, val_loader, test_loader=test_loader, scaler_RUL=scaler_RUL)

    if method == "contrastive-loss":
        model = contrastive_loss.trainer_loss.train_contrastive(train_loader, val_loader, test_loader=test_loader, scaler_RUL=scaler_RUL)
    
    if method == "statistical-pseudo-labels":
        model = pseudoLabel.trainer.train(train_loader, val_loader, test_loader=test_loader, scaler_RUL=scaler_RUL)




    return model