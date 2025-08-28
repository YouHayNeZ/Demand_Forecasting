# ElastidNet regression

# Import necessary libraries
from scipy.stats import uniform, randint
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet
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
        'alpha': uniform(0.0001, 100),
        'l1_ratio': uniform(0.4, 0.6),
        'max_iter': randint(50, 50000),
        'tol': uniform(0.0001, 100)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(ElasticNet(), X_train, y_train, param_dist, 'models/elasticnet/elasticnet_model.pkl',
                                                            'models/elasticnet/elasticnet_hyperparameters.json',
                                                            n_iter=5000, num_folds=5)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/elasticnet/elasticnet_random_search_results.csv', param_dist)

    # Parallel coordinate plot without
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_alpha': 'alpha', 'param_l1_ratio': 'l1_ratio', 'param_max_iter': 'max_iter', 'param_tol': 'tol'})
    for param in ['alpha', 'l1_ratio', 'max_iter', 'tol']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/elasticnet/elasticnet_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/elasticnet/elasticnet_train_preds.csv', 'models/elasticnet/elasticnet_test_preds.csv', ElasticNet,
                                 'models/elasticnet/elasticnet_model_refit.pkl', 'models/elasticnet/elasticnet_all_y_preds.csv',
                                 'models/elasticnet/elasticnet_predictions.csv', 'models/elasticnet/elasticnet_train_test_preds.png',
                                 'models/elasticnet/elasticnet_forecast.png', X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test,
                                 datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)


if __name__ == '__main__':
    main()
