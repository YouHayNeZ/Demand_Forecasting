# RANSAC regression

# Import necessary libraries
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import RANSACRegressor
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *


def main():
    # Preprocess data
    data, train, test, forecast, X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast = create_pipeline()

    # HP tuning
    # Define the range of hyperparameters
    param_dist = {
        'min_samples': randint(2000, 10000),
        'max_trials': randint(2, 5000),
        'residual_threshold': uniform(100, 300000)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(RANSACRegressor(), X_train, y_train, param_dist, 'models/ransac/ransac_model.pkl',
                                                            'models/ransac/ransac_hyperparameters.json',
                                                            n_iter=100, num_folds=5)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/ransac/ransac_random_search_results.csv', param_dist)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_min_samples': 'min_samples', 'param_max_trials': 'max_trials', 'param_residual_threshold': 'residual_threshold'})
    for param in ['min_samples', 'max_trials', 'residual_threshold']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/ransac/ransac_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/ransac/ransac_train_preds.csv', 'models/ransac/ransac_test_preds.csv', RANSACRegressor,
                                 'models/ransac/ransac_model_refit.pkl', 'models/ransac/ransac_all_y_preds.csv', 'models/ransac/ransac_predictions.csv',
                                 'models/ransac/ransac_train_test_preds.png', 'models/ransac/ransac_forecast.png', X_train, y_train, X_test, y_test, X_forecast,
                                 datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast)


if __name__ == '__main__':
    main()
