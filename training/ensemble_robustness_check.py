# Ensemble Selection
# This script is used to run a robustness check for the ensemble model.
# We iteratively increase the number of features for the random forest ensemble to see if the validation error increases
import os
import sys
import numpy as np
import pandas as pd
from math import inf
from sklearn.metrics import mean_squared_error
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from training.ensemble_helper_functions import *
from preprocessing import *
from training.helper_functions import *


# We iteratively increase the number of features for the random forest ensemble to see if the validation error increases
# Results: The more features we include, the higher the validation error becomes
# Important note: due to computational resources the code is currently set up to only run for two robustness checks. 
# To run for the other two robustness checks, please set first_two_robustness_checks to False in the main function.

def main(first_two_robustness_checks=True):
    # List of model names for ensemble
    models = ['rf', 'xgboost', 'lgbm', 'mlp', 'svm', 'ridge', 'lasso', 'elasticnet', 'ransac', 'individual_sarima']

    # Load predictions for ensemble models
    train_test_preds, forecast, test_preds, train_preds = load_data_for_ensemble(models)

    # Extract features for ensemble
    (datetime_train, datetime_test, datetime_forecast, datetimes,
     product_id_train, product_id_test, product_id_forecast, product_ids,
     y_train, y_test, base_model_features) = extract_features_for_ensemble(train_preds, test_preds, forecast)

    # Add new features for robustness check
    (train_preds, test_preds, train_test_preds, forecast,
     first_5_percent, first_20_percent, first_50_percent, first_100_percent) = add_new_features_for_robustness_check(
        train_preds, test_preds, train_test_preds, forecast)

    # Hyperparameter distribution for RandomForestRegressor
    param_dist = {
        'n_estimators': [308],
        'max_features': ["sqrt"],
        'max_depth': [23],
        'min_samples_split': [3],
        'min_samples_leaf': [7],
        'bootstrap': [True]
    }

    if first_two_robustness_checks:
        # Run ensemble model for each percentile feature - this case first 5 %
        run_model_iteration(train_preds, test_preds, forecast, train_test_preds, 1, base_model_features,
                            first_5_percent, param_dist, y_train, y_test, datetime_train, datetime_test,
                            datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)

        # Run ensemble model for each percentile feature - this case first 20 %
        run_model_iteration(train_preds, test_preds, forecast, train_test_preds, 2, base_model_features,
                            first_20_percent, param_dist, y_train, y_test, datetime_train, datetime_test,
                            datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)

    else:
        # Run ensemble model for each percentile feature - this case first 50 %
        run_model_iteration(train_preds, test_preds, forecast, train_test_preds, 3, base_model_features,
                            first_50_percent, param_dist, y_train, y_test, datetime_train, datetime_test,
                            datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)

        # Run ensemble model for each percentile feature - this case 100 %
        run_model_iteration(train_preds, test_preds, forecast, train_test_preds, 4, base_model_features,
                            first_100_percent, param_dist, y_train, y_test, datetime_train, datetime_test,
                            datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)


if __name__ == '__main__':
    main(False)
