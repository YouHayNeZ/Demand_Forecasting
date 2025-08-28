"""
training_lstm.py

This script is responsible for training an LSTM model for time series forecasting. It involves setting up the environment,
defining hyperparameters, preprocessing the data, performing hyperparameter optimization, and fitting and evaluating the model.

Key steps include:
1. Environment Setup: Setting random seeds and TensorFlow log level to ensure reproducibility and suppress debug info.
2. Hyperparameter Definition: Specifying the range and distribution of hyperparameters for RandomizedSearchCV.
3. Data Preprocessing: Creating a data pipeline that preprocesses the input data and creates sequences for LSTM training.
4. Hyperparameter Optimization: Using RandomizedSearchCV to find the best hyperparameters for the LSTM model.
5. Model Training and Evaluation: Fitting the model with the best hyperparameters, making predictions, and evaluating the model.
6. Forecasting: Using the trained model to make future forecasts and save the results.

The script integrates helper functions from 'lstm_helper_functions.py' and saves the results and best models for future use.
"""

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow debug info
import random
import sys
import time

import tensorflow as tf
import numpy as np
from scikeras.wrappers import KerasRegressor
from scipy.stats import uniform, randint
from training.helper_functions import save_results
from lstm_helper_functions import search_cv_lstm, create_pipeline_lstm, create_lstm, fit_predict_evaluate_lstm, \
    forecasting_lstm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow debug info
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


def main():
    testing_mode = True
    lookback: int = 8
    # Data preprocessing
    data, train, test, X_train, y_train, X_test, y_test, scaler = create_pipeline_lstm(lookback)
    num_features = X_train.shape[2]

    if not testing_mode:
        # Hyperparameter Definition
        param_dist = {
            'hidden_size': randint(50, 1000),
            'num_layers': randint(1, 10),
            'learning_rate': uniform(0.01, 0.0001),
            'epochs': randint(10, 100),
            'batch_size': [32, 64, 128, 256]
        }

        # Hyperparameter optimization
        model: KerasRegressor = KerasRegressor(model=create_lstm, hidden_size=100, num_layers=3, learning_rate=0.001,
                                               num_features=num_features, lookback=lookback)

        random_search, best_model, X_train, y_train = search_cv_lstm(model,
                                                                     X_train,
                                                                     y_train,
                                                                     param_dist,
                                                                     f'../models/lstm/lstm_model.keras',
                                                                     f'../models/lstm/lstm_hyperparameters.json',
                                                                     n_iter=5,
                                                                     num_folds=5,
                                                                     successive_halving=False)

        # Save results of RandomizedSearchCV
        results_path = f'../models/lstm/lstm_random_search_results.csv'
        save_results(random_search, results_path, param_dist)
        print(f"Search results saved to {results_path}")
        #  Fit, predict, and evaluate the model on given data
        best_model_refit = fit_predict_evaluate_lstm(best_model, lookback, num_features, data,
                                                     f'../models/lstm/lstm_hyperparameters.json')

    else:
        best_model_refit = tf.keras.models.load_model("../models/lstm/lstm_model_refit.keras")

    # Forecasting
    forecasting_lstm(best_model_refit, lookback, num_features, data)
