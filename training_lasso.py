# LASSO Regression

# Import necessary libraries
from sklearn.linear_model import Lasso
import matplotlib.pyplot as plt
from scipy.stats import uniform, randint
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
        'alpha': uniform(5000, 15000),
        'max_iter': [50000],
        'tol': uniform(0.001, 10000),
        'selection': ['random']
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(Lasso(), X_train, y_train, param_dist, 'models/lasso/lasso_model.pkl',
                                                            'models/lasso/lasso_hyperparameters.json',
                                                            n_iter=100, num_folds=5)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/lasso/lasso_random_search_results.csv', param_dist)

    # Parallel coordinate plot 
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_alpha': 'alpha', 'param_max_iter': 'max_iter', 'param_selection': 'selection', 'param_tol': 'tol'})
    for param in ['alpha', 'tol']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['selection', 'std_test_score', 'rank_test_score', 'max_iter'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/lasso/lasso_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/lasso/lasso_train_preds.csv', 'models/lasso/lasso_test_preds.csv', Lasso,
                                 'models/lasso/lasso_model_refit.pkl', 'models/lasso/lasso_all_y_preds.csv', 'models/lasso/lasso_predictions.csv',
                                 'models/lasso/lasso_train_test_preds.png', 'models/lasso/lasso_forecast.png', X_train, y_train, X_test, y_test, X_forecast,
                                 datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast)


if __name__ == '__main__':
    main()
