# Random Forest (rf) model

# Import necessary libraries
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint
import matplotlib.pyplot as plt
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
        'n_estimators': randint(350, 800),
        'max_features': ["sqrt"],
        'max_depth': randint(30, 63),
        'min_samples_split': randint(5, 18),
        'min_samples_leaf': randint(2, 10),
        'bootstrap': [True]
    }
    
    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(RandomForestRegressor(), X_train, y_train, param_dist, 'models/rf/rf_model.pkl',
                                                            'models/rf/rf_hyperparameters.json',
                                                            n_iter=100, num_folds=5, search='random_search', compressed=True)

    # Save results of RandomizedSearchCV
    results = save_results(random_search, 'models/rf/rf_random_search_results.csv', param_dist)

    # Parallel coordinate plot
    scaler = MinMaxScaler()
    results = results.rename(columns={'param_n_estimators': 'n_estimators', 'param_max_depth': 'max_depth', 'param_min_samples_split': 'min_samples_split',
                                      'param_min_samples_leaf': 'min_samples_leaf'})
    for param in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
        results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
    results = results.drop(columns=['param_max_features', 'param_bootstrap', 'std_test_score', 'rank_test_score'])
    plt.figure(figsize=(14, 7))
    parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha=0.25)
    plt.legend().remove()
    plt.savefig('models/rf/rf_parallel_coordinates.png')

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, 'models/rf/rf_train_preds.csv', 'models/rf/rf_test_preds.csv', RandomForestRegressor,
                                 'models/rf/rf_model_refit.pkl', 'models/rf/rf_all_y_preds.csv', 'models/rf/rf_predictions.csv',
                                 'models/rf/rf_train_test_preds.png', 'models/rf/rf_forecast.png', X_train, y_train, X_test, y_test, X_forecast, datetime_train,
                                 datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast,
                                 compressed=True)

    # Feature importance plot top 15
    feature_importance_plot(best_model, X_all, 'models/rf/rf_feature_importance.json', 'models/rf/rf_feature_importance.png')


if __name__ == '__main__':
    main()
