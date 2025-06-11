from data_management.data_loading import load_data
from data_management.data_preprocessing import preprocess_data_method

from models.models import train_method
from evaluation.eval import eval_method




def main(method, dataset_name):
    results = {}
    X_train, y_train, X_test, y_test, fail_unit, cycles_col = load_data(dataset_name)

    
    train_loader, val_loader, test_loader, scaler_RUL = preprocess_data_method(X_train, y_train, X_test, y_test, 30, fail_unit, cycles_col, method)
  
    model = train_method(train_loader, val_loader, test_loader, method, scaler_RUL=scaler_RUL)
    rmse = eval_method(method, test_loader, model, train_loader, scaler_RUL)

    results[method] = rmse




if __name__ == "__main__":
    #main("similarity", "FD001")
    main("contrastive-loss", "FD001")