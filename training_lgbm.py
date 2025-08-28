# Import necessary libraries
import matplotlib.pyplot as plt
from scipy.stats import uniform, randint, loguniform
from lightgbm import LGBMRegressor
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *


def clean_feature_names(features):
    # needed as LGBM cannot deal with special characters in feature names
    return [feature.replace(" ", "_")
            .replace(".", "_")
            .replace("/", "_")
            .replace(":", "_")
            .replace(",", "_")
            .replace("-", "_")
            .replace("(", "_")
            .replace(")", "_")
            .replace('"', '_')
            .replace('\'', '_')
            for feature in features]


def main():
    # Preprocess data
    data, train, val, test, forecast, X_train, y_train, X_val, y_val, X_test, y_test, X_forecast, datetime_train, datetime_val, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_val, product_id_test, product_ids, product_id_forecast = create_pipeline(
        validation=True)

    # # Clean feature names
    X_train.columns = clean_feature_names(X_train.columns)
    X_val.columns = clean_feature_names(X_val.columns)
    X_test.columns = clean_feature_names(X_test.columns)
    X_forecast.columns = clean_feature_names(X_forecast.columns)

    # HP tuning
    # Define the range of hyperparameters
    # This is not the right range of hyperparameters anymore for reproducibility...
    # param_dist = {
    #     'n_estimators': randint(575, 700),
    #     'learning_rate': uniform(0.0223, 0.0015),  
    #     'max_depth': randint(15, 16),  
    #     'num_leaves': randint(75, 110),  
    #     'reg_lambda': uniform(4.2, 1.0),  
    #     'min_child_weight': randint(38, 19),
    #     'feature_fraction': uniform(0.65, 0.1),
    #     'bagging_fraction': uniform(0.65, 0.15), 
    #     'bagging_freq': [1],
    # }
    # these were the best parameters found by the random search
    param_dist = {
        'n_estimators': [579],
        'learning_rate': [0.022403],
        'max_depth': [18],
        'num_leaves': [76],
        'reg_lambda': [5.113003],
        'min_child_weight': [41],
        'feature_fraction': [0.664076],
        'bagging_fraction': [0.768054],
        'bagging_freq': [1],
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(LGBMRegressor(objective='regression', metric='rmse', early_stopping_round=10), X_train, y_train,
                                                            param_dist, 'models/lgbm/lgbm_model.json', 'models/lgbm/lgbm_hyperparameters.json',
                                                            n_iter=1, num_folds=5, validation=True, X_val=X_val, y_val=y_val, lgbm=True)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/lgbm/lgbm_random_search_results.csv', param_dist)

    # Check for NaN values and handle them
    if results.isnull().values.any():
        print("Warning: NaN values found in the results. Filling NaN values with 0.")
        results = results.fillna(0)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_n_estimators': 'n_estimators',
                                      'param_learning_rate': 'learning_rate',
                                      'param_max_depth': 'max_depth',
                                      'param_num_leaves': 'num_leaves',
                                      'param_reg_lambda': 'reg_lambda',
                                      'param_min_child_weight': 'min_child_weight',
                                      'param_feature_fraction': 'feature_fraction',
                                      'param_bagging_fraction': 'bagging_fraction',
                                      'param_bagging_freq': 'bagging_freq'})

    params_to_scale = ['n_estimators', 'learning_rate', 'max_depth', 'num_leaves', 'reg_lambda', 'min_child_weight', 'feature_fraction', 'bagging_fraction',
                       'bagging_freq']

    # Scale only the existing parameters
    for param in params_to_scale:
        if param in results.columns:
            results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/lgbm/lgbm_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/lgbm/lgbm_train_preds.csv', 'models/lgbm/lgbm_test_preds.csv', LGBMRegressor,
                                 'models/lgbm/lgbm_model_refit.json', 'models/lgbm/lgbm_all_y_preds.csv', 'models/lgbm/lgbm_predictions.csv',
                                 'models/lgbm/lgbm_train_test_preds.png', 'models/lgbm/lgbm_forecast.png', X_train, y_train, X_test, y_test, X_forecast,
                                 datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast,
                                 early_stopping=True, hyperparameters_path='models/lgbm/lgbm_hyperparameters.json')

    # Feature importance plot top 15
    feature_importance_plot(best_model, X_all, 'models/lgbm/lgbm_feature_importance.json', 'models/lgbm/lgbm_feature_importance.png')


if __name__ == '__main__':
    main()
