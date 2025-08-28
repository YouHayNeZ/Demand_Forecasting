# Support Vector Machine (SVM)

# Import necessary libraries
from scipy.stats import uniform
from sklearn.svm import LinearSVR
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates
import os
import matplotlib.pyplot as plt
from scipy.stats import uniform, randint
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *


def main():
    # Preprocess data
    data, train, test, forecast, X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast = create_pipeline()

    # HP tuning
    param_dist = {
        'C': uniform(500, 400),
        'epsilon': uniform(1, 10000),
        'max_iter': [100000],
        'tol': uniform(1, 1000)
    }

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(LinearSVR(), X_train, y_train, param_dist, 'models/svm/svm_model.pkl',
                                                            'models/svm/svm_hyperparameters.json',
                                                            n_iter=5000, num_folds=5)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/svm/svm_random_search_results.csv', param_dist)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_C': 'C', 'param_epsilon': 'epsilon', 'param_tol': 'tol', 'param_max_iter': 'max_iter'})
    for param in ['C', 'epsilon', 'tol']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['max_iter', 'std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/svm/svm_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/svm/svm_train_preds.csv', 'models/svm/svm_test_preds.csv', LinearSVR, 'models/svm/svm_model_refit.pkl',
                                 'models/svm/svm_all_y_preds.csv', 'models/svm/svm_predictions.csv', 'models/svm/svm_train_test_preds.png',
                                 'models/svm/svm_forecast.png', X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast,
                                 datetimes, product_id_train, product_id_test, product_ids, product_id_forecast)


if __name__ == '__main__':
    main()
