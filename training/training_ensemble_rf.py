# Ensemble Selection

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *
from training.ensemble_helper_functions import *
from pandas.plotting import parallel_coordinates
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint, uniform, loguniform
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from math import inf
from sklearn.metrics import mean_squared_error


def main():
    # List of model names for ensemble
    models = ['rf', 'xgboost', 'lgbm', 'mlp', 'svm', 'ridge', 'lasso', 'elasticnet', 'ransac', 'individual_sarima']

    # Load predictions for ensemble models
    train_test_preds, forecast, test_preds, train_preds = load_data_for_ensemble(models)

    # Extract features for ensemble
    (datetime_train, datetime_test, datetime_forecast, datetimes,
     product_id_train, product_id_test, product_id_forecast, product_ids,
     y_train, y_test, base_model_features) = extract_features_for_ensemble(train_preds, test_preds, forecast)

    # 1st model (as is)
    # Get the features for the first model
    X_train_1 = train_preds[base_model_features]
    X_test_1 = test_preds[base_model_features]
    X_forecast_1 = forecast[base_model_features]
    X_train_test_preds_1 = train_test_preds[base_model_features]

    # Hyperparameter distribution for RandomForestRegressor
    param_dist = {
        'n_estimators': randint(250, 671),
        'max_features': ["sqrt"],
        'max_depth': randint(12, 38),
        'min_samples_split': randint(3, 13),
        'min_samples_leaf': randint(7, 15),
        'bootstrap': [True]
    }

    # Perform RandomizedSearchCV for hyperparameter optimization
    random_search, best_model, X_train_1, y_train = search_cv(
        RandomForestRegressor(), X_train_1, y_train, param_dist,
        'models/ensemble/ensemble_rf/rf_model.pkl', 'models/ensemble/ensemble_rf/rf_hyperparameters.json',
        n_iter=50, num_folds=5, search='random_search', compressed=True)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/ensemble/ensemble_rf/rf_random_search_results.csv', param_dist)

    # Parallel coordinate plot - You can comment it out if you only have n_iter = 1
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_n_estimators': 'n_estimators', 'param_max_depth': 'max_depth',
                                      'param_min_samples_split': 'min_samples_split', 'param_min_samples_leaf': 'min_samples_leaf'})
    for param in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['param_max_features', 'param_bootstrap', 'std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/ensemble/ensemble_rf/rf_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all_1 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_rf/rf_train_preds.csv',
                                   'models/ensemble/ensemble_rf/rf_test_preds.csv', RandomForestRegressor,
                                   'models/ensemble/ensemble_rf/rf_model_refit.pkl', 'models/ensemble/ensemble_rf/rf_all_y_preds.csv',
                                   'models/ensemble/ensemble_rf/rf_predictions.csv', 'models/ensemble/ensemble_rf/rf_train_test_preds.png',
                                   'models/ensemble/ensemble_rf/rf_forecast.png', X_train_1, y_train, X_test_1, y_test,
                                   X_forecast_1, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train,
                                   product_id_test, product_ids, product_id_forecast, compressed=True, ensemble=True,
                                   train_test_preds=X_train_test_preds_1)

    # Feature importance plot top 15
    feature_importance_plot(best_model, X_all_1, 'models/ensemble/ensemble_rf/rf_feature_importance.json',
                            'models/ensemble/ensemble_rf/rf_feature_importance.png')


if __name__ == '__main__':
    main()
