# Ensemble Selection

import os
import sys
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from math import inf
from sklearn.metrics import mean_squared_error
from pandas.plotting import parallel_coordinates
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint, uniform, loguniform
from xgboost import XGBRegressor

# Update the system path to include the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

# Import custom preprocessing and helper functions
from preprocessing import *
from training.helper_functions import *
from training.ensemble_helper_functions import *


def main():
    # Load data required for the ensemble model training and prediction
    models = ['rf', 'xgboost', 'lgbm', 'mlp', 'svm', 'ridge', 'lasso', 'elasticnet', 'ransac', 'individual_sarima']
    train_test_preds, forecast, test_preds, train_preds = load_data_for_ensemble(models)

    # Prepare the dataset for training and validation
    # Split data into features (X) and target (y)
    X = train_preds.drop(columns=['real_demand', 'product_id'])
    y = train_preds[['datetime', 'real_demand']]

    # Define the cutoff date for the validation set (needed for XGBoost and LightGBM)
    cutoff_test = pd.to_datetime('2022-01-01')
    X_train2 = X[X['datetime'] <= cutoff_test]
    y_train2 = y[y['datetime'] <= cutoff_test]
    X_val = X[X['datetime'] > cutoff_test]
    y_val = y[y['datetime'] > cutoff_test]

    # Drop the datetime column for model training
    X_train = X.drop(columns=['datetime'])
    y_train = y.drop(columns=['datetime'])
    X_train2 = X_train2.drop(columns=['datetime'])
    y_train2 = y_train2.drop(columns=['datetime'])
    X_val = X_val.drop(columns=['datetime'])
    y_val = y_val.drop(columns=['datetime'])

    ############################################################################################################

    # Ensemble Selection - Random Forest
    with open('models/rf/rf_hyperparameters.json', 'r') as f:
        param_dist_rf = json.load(f)

    # Convert hyperparameters to an iterable format
    param_dist_rf_iterable = {k: [v] for k, v in param_dist_rf.items()}

    # Perform random search cross-validation for Random Forest
    random_search_rf, best_model, X_train, y_train = search_cv(
        RandomForestRegressor(),
        X_train,
        y_train,
        param_dist_rf_iterable,
        'models/ensemble/ensemble_selection/rf_model.pkl',
        'models/ensemble/ensemble_selection/rf_hyperparameters.json',
        n_iter=1,
        num_folds=5,
        search='random_search',
        compressed=True
    )

    # Save the results of the random search
    results = save_results(random_search_rf, 'models/ensemble/ensemble_selection/rf_random_search_results.csv', param_dist_rf_iterable)

    ############################################################################################################

    # Ensemble Selection - LightGBM
    with open('models/lgbm/lgbm_hyperparameters.json', 'r') as f:
        param_dist_lgbm = json.load(f)

    # Convert hyperparameters to an iterable format
    param_dist_lgbm_iterable = {k: [v] for k, v in param_dist_lgbm.items()}

    # Perform random search cross-validation for LightGBM
    random_search_lgbm, best_model, X_train2, y_train2 = search_cv(
        LGBMRegressor(objective='regression', metric='rmse', early_stopping_round=10),
        X_train2,
        y_train2,
        param_dist_lgbm_iterable,
        'models/ensemble/ensemble_selection/lgbm_model.pkl',
        'models/ensemble/ensemble_selection/lgbm_hyperparameters.json',
        n_iter=1,
        num_folds=5,
        validation=True,
        X_val=X_val,
        y_val=y_val,
        lgbm=True
    )

    # Save the results
    results = save_results(random_search_lgbm, 'models/ensemble/ensemble_selection/lgbm_random_search_results.csv', param_dist_lgbm_iterable)

    ############################################################################################################

    # Ensemble Selection - XGBoost
    with open('models/xgboost/xgboost_hyperparameters.json', 'r') as f:
        param_dist_xgboost = json.load(f)

    # Convert hyperparameters to an iterable format
    param_dist_xgboost_iterable = {k: [v] for k, v in param_dist_xgboost.items()}

    # Perform random search cross-validation for XGBoost 
    random_search_xgboost, best_model, X_train2, y_train2 = search_cv(
        XGBRegressor(eval_metric='rmse', early_stopping_rounds=10),
        X_train2,
        y_train2,
        param_dist_xgboost_iterable,
        'models/ensemble/ensemble_selection/xgboost_model.pkl',
        'models/ensemble/ensemble_selection/xgboost_hyperparameters.json',
        n_iter=1,
        num_folds=5,
        validation=True,
        X_val=X_val,
        y_val=y_val
    )

    # Save the results of the random search
    results = save_results(random_search_xgboost, 'models/ensemble/ensemble_selection/xgboost_random_search_results.csv', param_dist_xgboost_iterable)


if __name__ == '__main__':
    main()
