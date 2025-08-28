# Multi-Layer Perceptron (MLP)

# Import necessary libraries
from sklearn.neural_network import MLPRegressor
from scipy.stats import randint, uniform
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import random
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *

# Set random set globally for this script
random_seed = 42
random.seed(random_seed)


def main():
    # Preprocess data
    data, train, test, forecast, X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast = create_pipeline()

    # Define the range of layer sizes
    layer_sizes = [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 600, 700, 800, 900, 1000]

    # Function to generate hidden layer sizes with random number of layers between 2 and 20
    def random_hidden_layers():
        num_layers = random.randint(10, 20)
        return tuple(random.choice(layer_sizes) for _ in range(num_layers))

    # Define the range of hyperparameters
    param_dist = {
        'hidden_layer_sizes': [random_hidden_layers() for _ in range(1000)],
        'activation': ['relu'],
        'solver': ['adam'],
        'alpha': uniform(10, 50.0),
        'learning_rate': ['adaptive'],
        'early_stopping': [True],
        'tol': randint(1, 100000),
        'n_iter_no_change': randint(3, 8),
        'max_iter': randint(500, 2000)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(MLPRegressor(), X_train, y_train, param_dist, 'models/mlp/mlp_model.pkl',
                                                            'models/mlp/mlp_hyperparameters.json',
                                                            n_iter=75, num_folds=5, compressed=True)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/mlp/mlp_random_search_results.csv', param_dist)

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/mlp/mlp_train_preds.csv', 'models/mlp/mlp_test_preds.csv', MLPRegressor, 'models/mlp/mlp_model_refit.pkl',
                                 'models/mlp/mlp_all_y_preds.csv', 'models/mlp/mlp_predictions.csv', 'models/mlp/mlp_train_test_preds.png',
                                 'models/mlp/mlp_forecast.png', X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast,
                                 datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(
        columns={'param_hidden_layer_sizes': 'hidden_layer_sizes', 'param_activation': 'activation', 'param_solver': 'solver', 'param_alpha': 'alpha',
                 'param_learning_rate': 'learning_rate', 'param_early_stopping': 'early_stopping', 'param_max_iter': 'max_iter', 'param_tol': 'tol',
                 'param_n_iter_no_change': 'n_iter_no_change'})
    for param in ['alpha', 'max_iter', 'tol', 'n_iter_no_change']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['hidden_layer_sizes', 'activation', 'solver', 'early_stopping', 'learning_rate', 'std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/mlp/mlp_parallel_coordinates.png')


if __name__ == '__main__':
    main()
