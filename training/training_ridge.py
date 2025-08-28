# Bayesian Ridge Regression

# Import necessary libraries
from scipy.stats import uniform, randint
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import matplotlib.pyplot as plt
from skopt import BayesSearchCV, space, plots
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *


def main():
    # Preprocess data
    data, train, test, forecast, X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast = create_pipeline()

    param_dist = {
        'max_iter': randint(100, 1000000),
        'alpha_1': uniform(0, 1000000000),
        'alpha_2': uniform(0, 1000000000),
        'lambda_1': uniform(0, 10000),
        'lambda_2': uniform(0, 1000000000)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(BayesianRidge(), X_train, y_train, param_dist, 'models/ridge/ridge_model.pkl',
                                                            'models/ridge/ridge_hyperparameters.json',
                                                            n_iter=5000, num_folds=5)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/ridge/ridge_random_search_results.csv', param_dist)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_alpha_1': 'alpha 1', 'param_alpha_2': 'alpha 2', 'param_lambda_1': 'lambda 1', 'param_lambda_2': 'lambda 2',
                                      'param_max_iter': 'max_iter'})
    for param in ['alpha 1', 'alpha 2', 'lambda 1', 'lambda 2', 'max_iter']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/ridge/ridge_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/ridge/ridge_train_preds.csv', 'models/ridge/ridge_test_preds.csv', BayesianRidge,
                                 'models/ridge/ridge_model_refit.pkl', 'models/ridge/ridge_all_y_preds.csv', 'models/ridge/ridge_predictions.csv',
                                 'models/ridge/ridge_train_test_preds.png', 'models/ridge/ridge_forecast.png', X_train, y_train, X_test, y_test, X_forecast,
                                 datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast)


if __name__ == '__main__':
    main()
