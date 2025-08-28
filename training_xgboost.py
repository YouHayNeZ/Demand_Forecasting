# XGBoost model

# Import necessary libraries
from scipy.stats import uniform, randint
import matplotlib.pyplot as plt
from scipy.stats import uniform, randint, loguniform
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *


def main():
    # Preprocess data
    data, train, val, test, forecast, X_train, y_train, X_val, y_val, X_test, y_test, X_forecast, datetime_train, datetime_val, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_val, product_id_test, product_ids, product_id_forecast = create_pipeline(
        validation=True)

    # HP tuning
    # Define the range of hyperparameters
    param_dist = {
        'n_estimators': randint(600, 1400),
        'learning_rate': uniform(0.001, 0.1),
        'max_depth': randint(10, 80),
        'min_child_weight': randint(30, 90),
        'subsample': uniform(0.6, 0.3),
        'colsample_bytree': uniform(0.5, 0.5),
        'colsample_bylevel': uniform(0.2, 0.8),
        'reg_lambda': uniform(0.0001, 10.0),
        'reg_alpha': uniform(0.0001, 0.6),
        'scale_pos_weight': uniform(5.0, 15.0),
        'gamma': uniform(0.0001, 7.0)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(XGBRegressor(eval_metric='rmse', early_stopping_rounds=10), X_train, y_train, param_dist,
                                                            'models/xgboost/xgboost_model.pkl', 'models/xgboost/xgboost_hyperparameters.json',
                                                            n_iter=500, num_folds=5, validation=True, X_val=X_val, y_val=y_val)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/xgboost/xgboost_random_search_results.csv', param_dist)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_n_estimators': 'n_estimators', 'param_learning_rate': 'learning_rate', 'param_max_depth': 'max_depth',
                                      'param_min_child_weight': 'min_child_weight', 'param_subsample': 'subsample',
                                      'param_colsample_bytree': 'colsample_bytree', 'param_colsample_bylevel': 'colsample_bylevel',
                                      'param_reg_lambda': 'reg_lambda', 'param_reg_alpha': 'reg_alpha', 'param_scale_pos_weight': 'scale_pos_weight',
                                      'param_gamma': 'gamma'})
    for param in ['n_estimators', 'learning_rate', 'max_depth', 'min_child_weight', 'subsample', 'colsample_bytree', 'colsample_bylevel', 'reg_lambda',
                  'reg_alpha', 'scale_pos_weight', 'gamma']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/xgboost/xgboost_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/xgboost/xgboost_train_preds.csv', 'models/xgboost/xgboost_test_preds.csv', XGBRegressor,
                                 'models/xgboost/xgboost_model_refit.pkl', 'models/xgboost/xgboost_all_y_preds.csv', 'models/xgboost/xgboost_predictions.csv',
                                 'models/xgboost/xgboost_train_test_preds.png', 'models/xgboost/xgboost_forecast.png', X_train, y_train, X_test, y_test,
                                 X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast,
                                 early_stopping=True, hyperparameters_path='models/xgboost/xgboost_hyperparameters.json')

    # Feature importance plot top 15
    feature_importance_plot(best_model, X_all, 'models/xgboost/xgboost_feature_importance.json', 'models/xgboost/xgboost_feature_importance.png')


if __name__ == '__main__':
    main()
