import pandas as pd
import numpy as np
import torch
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from data_management.preprocessing_similarity import preprocess_data_similarity
from data_management.contrastive_enhanced import preprocess_contrastive
from data_management.contrastive_loss import preprocess_contrastive_loss
from data_management.statistical import preprocess



def preprocesado_simple(X_train, X_test, fail_unit, cycles_col):
    features = [c for c in X_train.columns if c not in [fail_unit, cycles_col]]

    features_con_datos = []
    for c in features:
        if X_train[c].isna().sum()/X_train.shape[0] < 0.7:
            features_con_datos.append(c)

    features = [fail_unit, cycles_col]
    for c in features_con_datos:
        ha_sido_0 = False
        for f in X_train[fail_unit].unique():
            mask = X_train[fail_unit] == f 
            escalado = (X_train.loc[mask, c] - X_train.loc[mask, c].mean()) / X_train.loc[mask, c].std()
            if escalado.std() < 0.1:
                ha_sido_0 = True
        if not ha_sido_0:
            features.append(c)

    X_train = X_train[features].interpolate().bfill().ffill()
    X_test = X_test[features].ffill().bfill()
    return X_train, X_test



def preprocess_data_method(X_train: pd.DataFrame,
                                    y_train: pd.Series,
                                    X_test: pd.DataFrame,
                                    y_test: pd.Series,
                                    t: int, fail_unit, cycles_col, method):
    X_train, X_test = preprocesado_simple(X_train, X_test, fail_unit, cycles_col)


    if method == "similarity":
        train_loader, val_loader, test_loader = preprocess_data_similarity(
                                                                            X_train,
                                                                            X_test,
                                                                            batch_size=32,
                                                                            z_thresh=3.0,
                                                                            alpha=2.0,
                                                                            val_ratio=0.2,
                                                                            seed=42,
                                                                            fail_unit=fail_unit,
                                                                            cycles_col=cycles_col
                                                                        )
        scaler_RUL = None
    if method == "contrastive-enhanced":
        train_loader, val_loader, test_loader, scaler_RUL = preprocess_contrastive(X_train,
                                                                        y_train,
                                                                        X_test,
                                                                        y_test,
                                                                        t,
                                                                        fail_unit,
                                                                        cycles_col)
    if method == "contrastive-loss":
        train_loader, val_loader, test_loader, scaler_RUL = preprocess_contrastive_loss(X_train,
                                                                        y_train,
                                                                        X_test,
                                                                        y_test,
                                                                        t,
                                                                        fail_unit,
                                                                        cycles_col)

    if method == "statistical-pseudo-labels":
        train_loader, val_loader, test_loader, scaler_RUL = preprocess(X_train,
                                                                        y_train,
                                                                        X_test,
                                                                        y_test,
                                                                        t,
                                                                        fail_unit,
                                                                        cycles_col)

        
    return train_loader, val_loader, test_loader, scaler_RUL