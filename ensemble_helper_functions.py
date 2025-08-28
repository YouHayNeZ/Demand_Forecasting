# Ensemble helper functions
import os
import sys
import numpy as np
import pandas as pd
from math import inf
from sklearn.metrics import mean_squared_error
from scipy.stats import randint, uniform, loguniform
from lightgbm import LGBMRegressor
from pandas.plotting import parallel_coordinates
from sklearn.preprocessing import MinMaxScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *
from training.helper_functions import *
from sklearn.ensemble import RandomForestRegressor
import pandas as pd


def load_data_for_ensemble(models):
    # Load initial train and test predictions for 'rf'
    rf_train_preds = pd.read_csv('models/rf/rf_train_preds.csv')
    train_preds = rf_train_preds[['datetime', 'product_id', 'real_demand']]
    train_preds = train_preds.sort_values(by=['datetime', 'product_id'])
    train_preds.reset_index(drop=True, inplace=True)

    rf_test_preds = pd.read_csv('models/rf/rf_test_preds.csv')
    test_preds = rf_test_preds[['datetime', 'product_id', 'real_demand']]
    test_preds = test_preds.sort_values(by=['datetime', 'product_id'])
    test_preds.reset_index(drop=True, inplace=True)

    # Iterate over the list of models and append their predictions
    for model in models:
        data_train = pd.read_csv(f'models/{model}/{model}_train_preds.csv')
        data_train = data_train.sort_values(by=['datetime', 'product_id'])
        data_train.reset_index(drop=True, inplace=True)

        data_test = pd.read_csv(f'models/{model}/{model}_test_preds.csv')
        data_test = data_test.sort_values(by=['datetime', 'product_id'])
        data_test.reset_index(drop=True, inplace=True)

        train_preds[f'demand_{model}'] = data_train['demand']
        test_preds[f'demand_{model}'] = data_test['demand']

    # Load forecasts and join predictions of train & test data after refitting
    rf_forecast = pd.read_csv('models/rf/rf_predictions.csv')
    forecast = rf_forecast[['datetime', 'product_id']]
    forecast = forecast.sort_values(by=['datetime', 'product_id'])
    forecast.reset_index(drop=True, inplace=True)

    rf_train_test_preds = pd.read_csv('models/rf/rf_all_y_preds.csv')
    train_test_preds = rf_train_test_preds[['datetime', 'product_id', 'real_demand']]
    train_test_preds = train_test_preds.sort_values(by=['datetime', 'product_id'])
    train_test_preds.reset_index(drop=True, inplace=True)

    for model in models:
        forecast_data = pd.read_csv(f'models/{model}/{model}_predictions.csv')
        forecast_data = forecast_data.sort_values(by=['datetime', 'product_id'])
        forecast_data.reset_index(drop=True, inplace=True)
        forecast[f'demand_{model}'] = forecast_data['demand']

        train_test_preds_data = pd.read_csv(f'models/{model}/{model}_all_y_preds.csv')
        train_test_preds_data = train_test_preds_data.sort_values(by=['datetime', 'product_id'])
        train_test_preds_data.reset_index(drop=True, inplace=True)
        train_test_preds[f'demand_{model}'] = train_test_preds_data['demand']

    # Convert datetime columns to datetime objects
    train_preds["datetime"] = pd.to_datetime(train_preds["datetime"])
    test_preds["datetime"] = pd.to_datetime(test_preds["datetime"])
    forecast["datetime"] = pd.to_datetime(forecast["datetime"])
    train_test_preds["datetime"] = pd.to_datetime(train_test_preds["datetime"])

    return train_test_preds, forecast, test_preds, train_preds


def extract_features_for_ensemble(train_preds, test_preds, forecast):
    # Extract datetime
    datetime_train = train_preds['datetime']
    datetime_test = test_preds['datetime']
    datetime_forecast = forecast['datetime']
    datetimes = pd.concat([datetime_train, datetime_test])

    # Extract product_id
    product_id_train = train_preds['product_id']
    product_id_test = test_preds['product_id']
    product_id_forecast = forecast['product_id']
    product_ids = pd.concat([product_id_train, product_id_test])

    # Extract real_demand
    y_train = train_preds['real_demand']
    y_test = test_preds['real_demand']

    # Extract base model features
    base_model_features = [col for col in train_preds.columns if col not in ['datetime', 'product_id', 'real_demand']]

    return (datetime_train, datetime_test, datetime_forecast, datetimes,
            product_id_train, product_id_test, product_id_forecast, product_ids,
            y_train, y_test, base_model_features)


def add_new_features_for_robustness_check(train_preds, test_preds, train_test_preds, forecast):
    data, train, test, forecast_all, X_train_all, y_train_all, X_test_all, y_test_all, X_forecast_all, datetime_train2, datetime_test2, datetime_forecast2, datetimes2, product_id_train2, product_id_test2, product_ids2, product_id_forecast2 = create_pipeline(
        feature_selection=False)

    # concatenate everything

    X_train_all = pd.concat([datetime_train2, X_train_all], axis=1)
    X_train_all = pd.concat([product_id_train2, X_train_all], axis=1)

    X_test_all = pd.concat([datetime_test2, X_test_all], axis=1)
    X_test_all = pd.concat([product_id_test2, X_test_all], axis=1)

    X_forecast_all = pd.concat([datetime_forecast2, X_forecast_all], axis=1)
    X_forecast_all = pd.concat([product_id_forecast2, X_forecast_all], axis=1)

    # Reset index of X_train, X_test, X_forecast
    X_train_all.reset_index(drop=True, inplace=True)
    X_test_all.reset_index(drop=True, inplace=True)
    X_forecast_all.reset_index(drop=True, inplace=True)
    X_train_test_preds_all = pd.concat([X_train_all, X_test_all])
    X_train_test_preds_all.reset_index(drop=True, inplace=True)

    # Concatenate train, test, forecast with ... train_test_preds
    train_preds = pd.merge(train_preds, X_train_all, on=['datetime', 'product_id'], how='left')
    test_preds = pd.merge(test_preds, X_test_all, on=['datetime', 'product_id'], how='left')
    forecast = pd.merge(forecast, X_forecast_all, on=['datetime', 'product_id'], how='left')
    train_test_preds = pd.merge(train_test_preds, X_train_test_preds_all, on=['datetime', 'product_id'], how='left')

    # Load all features
    features = pd.read_csv('feature_selection/1st_iteration/rf_importance_1st_iteration.csv')
    feature_list = features['feature'].tolist()

    # Calculate the number of entries that make up the first x%
    num_entries_5_percent = int(len(feature_list) * 0.05)
    num_entries_20_percent = int(len(feature_list) * 0.20)
    num_entries_50_percent = int(len(feature_list) * 0.50)
    num_entries_100_percent = int(len(feature_list) * 1)

    # Get the first 10% of the entries
    first_5_percent = feature_list[:num_entries_5_percent]
    first_20_percent = feature_list[:num_entries_20_percent]
    first_50_percent = feature_list[:num_entries_50_percent]
    first_100_percent = feature_list[:num_entries_100_percent]

    return (train_preds, test_preds, train_test_preds, forecast,
            first_5_percent, first_20_percent, first_50_percent, first_100_percent)


def run_model_iteration(train_preds, test_preds, forecast, train_test_preds, model_num, base_features, percentile_features, param_dist, y_train, y_test,
                        datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast):
    # For the robustness check we will use the base features and the top 5%, 20%, 50%, and 100% of the features
    train_preds2 = train_preds.copy()
    test_preds2 = test_preds.copy()
    forecast2 = forecast.copy()
    train_test_preds2 = train_test_preds.copy()

    X_train = train_preds2[base_features + list(percentile_features)]
    X_test = test_preds2[base_features + list(percentile_features)]
    X_forecast = forecast2[base_features + list(percentile_features)]
    X_train_test_preds = train_test_preds2[base_features + list(percentile_features)]

    # RandomSearchCV for HPO
    random_search, best_model, X_train, y_train = search_cv(RandomForestRegressor(), X_train, y_train, param_dist,
                                                            f'models/ensemble/ensemble_robust_check_{model_num}/rf_model.pkl',
                                                            f'models/ensemble/ensemble_robust_check_{model_num}/rf_hyperparameters.json', n_iter=1, num_folds=5,
                                                            search='random_search', compressed=True)

    # Save results of RandomizedSearchCV
    save_results(random_search, f'models/ensemble/ensemble_robust_check_{model_num}/rf_random_search_results.csv', param_dist)

    # Fit, predict, and evaluate the model
    X_all = fit_predict_evaluate(best_model, f'models/ensemble/ensemble_robust_check_{model_num}/rf_train_preds.csv',
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_test_preds.csv', RandomForestRegressor,
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_model_refit.pkl',
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_all_y_preds.csv',
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_predictions.csv',
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_train_test_preds.png',
                                 f'models/ensemble/ensemble_robust_check_{model_num}/rf_forecast.png', X_train, y_train, X_test, y_test, X_forecast,
                                 datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids,
                                 product_id_forecast, compressed=True, ensemble=True, train_test_preds=X_train_test_preds)

    # Feature importance plot top 15
    feature_importance_plot(best_model, X_all, f'models/ensemble/ensemble_robust_check_{model_num}/rf_feature_importance.json',
                            f'models/ensemble/ensemble_robust_check_{model_num}/rf_feature_importance.png')


# Helper function to evaluate ensemble model
def averaging_evaluation(train_preds, test_preds, forecast, train_test_preds,
                         train_path, test_path, model_name,
                         path_forecast, path_all_y,
                         image_path_train_test_preds, image_path_forecast):
    # Save train and test preds as csv files
    train_preds_to_save = train_preds[['datetime', 'product_id', 'real_demand', model_name]]
    train_preds_to_save = train_preds_to_save.rename(columns={model_name: 'demand'})
    test_preds_to_save = test_preds[['datetime', 'product_id', 'real_demand', model_name]]
    test_preds_to_save = test_preds_to_save.rename(columns={model_name: 'demand'})
    train_preds_to_save['demand'] = train_preds_to_save['demand'].apply(lambda x: 0 if x < 0 else x)
    test_preds_to_save['demand'] = test_preds_to_save['demand'].apply(lambda x: 0 if x < 0 else x)
    train_preds_to_save.to_csv(train_path, index=False)
    test_preds_to_save.to_csv(test_path, index=False)

    # Aggregate predictions per datetime
    train_preds_agg = train_preds.groupby('datetime').agg({'real_demand': 'sum', model_name: 'sum'}).reset_index()
    test_preds_agg = test_preds.groupby('datetime').agg({'real_demand': 'sum', model_name: 'sum'}).reset_index()

    # Ensure datetime columns are datetime objects
    train_preds_agg['datetime'] = pd.to_datetime(train_preds_agg['datetime'])
    test_preds_agg['datetime'] = pd.to_datetime(test_preds_agg['datetime'])

    # Separate real_demand and ensemble into separate dataframes
    train_real_demand_agg = train_preds_agg[['real_demand', 'datetime']].set_index('datetime')
    train_predicted_demand_agg = train_preds_agg[[model_name, 'datetime']].set_index('datetime')
    test_real_demand_agg = test_preds_agg[['real_demand', 'datetime']].set_index('datetime')
    test_predicted_demand_agg = test_preds_agg[[model_name, 'datetime']].set_index('datetime')

    # Merge real demand (train and test)
    real_demand_agg = pd.concat([train_real_demand_agg, test_real_demand_agg], axis=0)

    # Visualize ensemble predictions vs. actual demand (real_demand, test predictions, and forecast)
    plt.figure(figsize=(14, 7))
    plt.plot(real_demand_agg, label='Actual')
    plt.plot(train_predicted_demand_agg, label='Training Predictions')
    plt.plot(test_predicted_demand_agg, label='Test Predictions')
    plt.title('Ensemble Predictions vs. Real Demand (Unweighted Averaging)')
    plt.xlabel('Datetime')
    plt.ylabel('Demand')
    plt.legend()
    plt.savefig(image_path_train_test_preds)

    # Save forecast and train_test_preds
    forecast_to_save = forecast[['datetime', 'product_id', model_name]]
    train_test_preds_to_save = train_test_preds[['datetime', 'product_id', model_name]]
    forecast_to_save = forecast_to_save.rename(columns={model_name: 'demand'})
    train_test_preds_to_save = train_test_preds_to_save.rename(columns={model_name: 'demand'})
    train_test_preds_to_save = train_test_preds_to_save.rename(columns={model_name: 'demand'})
    forecast_to_save['demand'] = forecast_to_save['demand'].apply(lambda x: 0 if x < 0 else x)
    train_test_preds_to_save['demand'] = train_test_preds_to_save['demand'].apply(lambda x: 0 if x < 0 else x)
    forecast_to_save.to_csv(path_forecast, index=False)
    train_test_preds_to_save.to_csv(path_all_y, index=False)

    # Aggregate predictions per datetime
    train_test_preds_agg = train_test_preds.groupby('datetime').agg({model_name: 'sum'}).reset_index()
    forecast_agg = forecast.groupby('datetime').agg({model_name: 'sum'}).reset_index()

    # Concatenate train_real_demand_agg and test_real_demand_agg (reindex to get datetime as column)
    train_test_real_demand_agg = pd.concat([train_real_demand_agg, test_real_demand_agg], axis=0).reset_index()
    train_test_real_demand_agg = train_test_real_demand_agg.rename(columns={'real_demand': 'demand'})
    train_test_real_demand_agg = train_test_real_demand_agg.drop(columns=['datetime'])

    # Add train_test_real_demand_agg to train_test_preds_agg
    train_test_preds_agg = pd.concat([train_test_preds_agg, train_test_real_demand_agg], axis=1)

    # Ensure datetime columns are datetime objects
    train_test_preds_agg['datetime'] = pd.to_datetime(train_test_preds_agg['datetime'])
    forecast_agg['datetime'] = pd.to_datetime(forecast_agg['datetime'])

    # Separate demand and ensemble into separate dataframes
    train_test_demand_agg = train_test_preds_agg[['demand', 'datetime']].set_index('datetime')
    train_test_predicted_demand_agg = train_test_preds_agg[[model_name, 'datetime']].set_index('datetime')
    forecast_predicted_demand_agg = forecast_agg[[model_name, 'datetime']].set_index('datetime')

    # Visualize ensemble predictions vs. actual demand (train, test, and forecast)
    plt.figure(figsize=(14, 7))
    plt.plot(train_test_demand_agg, label='Actual')
    plt.plot(train_test_predicted_demand_agg, label='Predictions (Train & Test)')
    plt.plot(forecast_predicted_demand_agg, label='Forecast')
    plt.title('Ensemble Predictions vs. Real Demand (Unweighted Averaging)')
    plt.xlabel('Datetime')
    plt.ylabel('Demand')
    plt.legend()
    plt.savefig(image_path_forecast)
