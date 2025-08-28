# Ensemble
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from training.ensemble_helper_functions import *


# Define SMAPE function
def smape(y_true, y_pred):
    if isinstance(y_true, pd.DataFrame):
        y_true = y_true.values.flatten()
    if isinstance(y_pred, pd.DataFrame):
        y_pred = y_pred.values.flatten()
    abs_diff = np.abs(y_pred - y_true)
    sum_fc_act = np.abs(y_pred) + np.abs(y_true)
    smape = np.sum(abs_diff) / np.sum(sum_fc_act) * 100
    return smape


def main():
    # Load data
    models = ['rf', 'xgboost', 'lgbm', 'mlp', 'svm', 'ridge', 'lasso', 'elasticnet', 'ransac', 'individual_sarima']
    train_test_preds, forecast, test_preds, train_preds = load_data_for_ensemble(models)

    # UNWEIGHTED AVERAGING OF PREDICTIONS (w/o lstm)
    train_preds['uwa_wo_lstm_ensemble'] = (
                                                  train_preds['demand_rf'] + train_preds['demand_xgboost'] + train_preds['demand_lgbm'] + train_preds[
                                              'demand_mlp'] + train_preds['demand_svm'] +
                                                  train_preds['demand_ridge'] + train_preds['demand_lasso'] + train_preds['demand_elasticnet'] + train_preds[
                                                      'demand_ransac'] +
                                                  train_preds['demand_individual_sarima']
                                          ) / 10

    test_preds['uwa_wo_lstm_ensemble'] = (
                                                 test_preds['demand_rf'] + test_preds['demand_xgboost'] + test_preds['demand_lgbm'] + test_preds['demand_mlp'] +
                                                 test_preds['demand_svm'] +
                                                 test_preds['demand_ridge'] + test_preds['demand_lasso'] + test_preds['demand_elasticnet'] + test_preds[
                                                     'demand_ransac'] +
                                                 test_preds['demand_individual_sarima']
                                         ) / 10

    smape_train = smape(train_preds['real_demand'], train_preds['uwa_wo_lstm_ensemble'])

    print(f'SMAPE (train): {smape_train}')

    # Save smape in json
    pd.DataFrame({'smape_train': smape_train}, index=[0]).to_json('models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_smape.json', orient='records')

    # Weighted Averaging of forecasts
    forecast['uwa_wo_lstm_ensemble'] = (
                                               forecast['demand_rf'] + forecast['demand_xgboost'] + forecast['demand_lgbm'] + forecast['demand_mlp'] + forecast[
                                           'demand_svm'] +
                                               forecast['demand_ridge'] + forecast['demand_lasso'] + forecast['demand_elasticnet'] + forecast['demand_ransac'] +
                                               forecast['demand_individual_sarima']
                                       ) / 10

    # Weighted Averaging of train test preds
    train_test_preds['uwa_wo_lstm_ensemble'] = (
                                                       train_test_preds['demand_rf'] + train_test_preds['demand_xgboost'] + train_test_preds['demand_lgbm'] +
                                                       train_test_preds['demand_mlp'] + train_test_preds['demand_svm'] +
                                                       train_test_preds['demand_ridge'] + train_test_preds['demand_lasso'] + train_test_preds[
                                                           'demand_elasticnet'] + train_test_preds['demand_ransac'] +
                                                       train_test_preds['demand_individual_sarima']
                                               ) / 10

    # Averaging evaluation (unweighted averaging)
    averaging_evaluation(train_preds, test_preds, forecast, train_test_preds,
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_train_preds.csv',
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_test_preds.csv', 'uwa_wo_lstm_ensemble',
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_forecast.csv',
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_all_y_preds.csv',
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_train_test_preds.png',
                         'models/ensemble/unweighted_averaging/ensemble_uwa_wo_lstm_forecast.png')

    # WEIGHTED AVERAGING OF PREDICTIONS (w/o lstm)
    best_smape_train = np.inf
    best_weights = None
    weight_combinations = []

    iteration = 0
    max_iterations = 250000

    # Set up KFold cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    while iteration <= max_iterations:
        # Random initialization of 10 weights, summing up to 1
        weights = np.random.rand(10)
        weights /= np.sum(weights)

        smape_fold_scores = []

        for train_index, val_index in kf.split(train_preds):
            train_fold, val_fold = train_preds.iloc[train_index], train_preds.iloc[val_index]
            train_fold['wa_wo_lstm_ensemble'] = (
                    weights[0] * train_fold['demand_rf'] + weights[1] * train_fold['demand_xgboost'] + weights[2] * train_fold['demand_lgbm'] +
                    weights[3] * train_fold['demand_mlp'] + weights[4] * train_fold['demand_svm'] + weights[5] * train_fold['demand_ridge'] +
                    weights[6] * train_fold['demand_lasso'] + weights[7] * train_fold['demand_elasticnet'] + weights[8] * train_fold['demand_ransac'] +
                    weights[9] * train_fold['demand_individual_sarima']
            )

            val_fold['wa_wo_lstm_ensemble'] = (
                    weights[0] * val_fold['demand_rf'] + weights[1] * val_fold['demand_xgboost'] + weights[2] * val_fold['demand_lgbm'] +
                    weights[3] * val_fold['demand_mlp'] + weights[4] * val_fold['demand_svm'] + weights[5] * val_fold['demand_ridge'] +
                    weights[6] * val_fold['demand_lasso'] + weights[7] * val_fold['demand_elasticnet'] + weights[8] * val_fold['demand_ransac'] +
                    weights[9] * val_fold['demand_individual_sarima']
            )

            smape_fold = smape(val_fold['real_demand'], val_fold['wa_wo_lstm_ensemble'])
            smape_fold_scores.append(smape_fold)

        avg_smape_fold = np.mean(smape_fold_scores)

        print('finished iteration:', iteration)

        if avg_smape_fold < best_smape_train:
            best_smape_train = avg_smape_fold
            train_preds['wa_wo_lstm_ensemble'] = (
                    weights[0] * train_preds['demand_rf'] + weights[1] * train_preds['demand_xgboost'] + weights[2] * train_preds['demand_lgbm'] +
                    weights[3] * train_preds['demand_mlp'] + weights[4] * train_preds['demand_svm'] + weights[5] * train_preds['demand_ridge'] +
                    weights[6] * train_preds['demand_lasso'] + weights[7] * train_preds['demand_elasticnet'] + weights[8] * train_preds['demand_ransac'] +
                    weights[9] * train_preds['demand_individual_sarima']
            )
            test_preds['wa_wo_lstm_ensemble'] = (
                    weights[0] * test_preds['demand_rf'] + weights[1] * test_preds['demand_xgboost'] + weights[2] * test_preds['demand_lgbm'] +
                    weights[3] * test_preds['demand_mlp'] + weights[4] * test_preds['demand_svm'] + weights[5] * test_preds['demand_ridge'] +
                    weights[6] * test_preds['demand_lasso'] + weights[7] * test_preds['demand_elasticnet'] + weights[8] * test_preds['demand_ransac'] +
                    weights[9] * test_preds['demand_individual_sarima']
            )
            best_weights = weights

        weight_combinations.append((weights.tolist(), avg_smape_fold))
        iteration += 1

    print(f'Best SMAPE (train): {best_smape_train}')
    print(f'Best weights: {best_weights}')

    # Save all weight combinations and their scores
    weight_combinations_df = pd.DataFrame(weight_combinations, columns=['weights', 'smape_train'])
    weight_combinations_df = pd.concat([weight_combinations_df['weights'].apply(pd.Series), weight_combinations_df['smape_train']], axis=1)
    weight_combinations_df.columns = ['w_rf', 'w_xgboost', 'w_lgbm', 'w_mlp', 'w_svm', 'w_ridge', 'w_lasso', 'w_elasticnet', 'w_ransac', 'w_sarima',
                                      'smape_train']
    weight_combinations_df = weight_combinations_df.sort_values(by='smape_train')
    weight_combinations_df.to_csv('models/ensemble/weighted_averaging/ensemble_wa_all_weight_combinations.csv', index=False)

    # Save best weight combination in json
    best_weights_dict = {
        'rf': best_weights[0], 'xgboost': best_weights[1], 'lgbm': best_weights[2], 'mlp': best_weights[3], 'svm': best_weights[4],
        'ridge': best_weights[5], 'lasso': best_weights[6], 'elasticnet': best_weights[7], 'ransac': best_weights[8],
        'sarima': best_weights[9]
    }
    pd.DataFrame(best_weights_dict, index=[0]).to_json('models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_weights.json', orient='records')

    # Weighted Averaging of forecasts
    forecast['wa_wo_lstm_ensemble'] = (
            best_weights[0] * forecast['demand_rf'] + best_weights[1] * forecast['demand_xgboost'] + best_weights[2] * forecast['demand_lgbm'] +
            best_weights[3] * forecast['demand_mlp'] + best_weights[4] * forecast['demand_svm'] + best_weights[5] * forecast['demand_ridge'] +
            best_weights[6] * forecast['demand_lasso'] + best_weights[7] * forecast['demand_elasticnet'] + best_weights[8] * forecast['demand_ransac'] +
            best_weights[9] * forecast['demand_individual_sarima']
    )

    # Weighted Averaging of train test preds
    train_test_preds['wa_wo_lstm_ensemble'] = (
            best_weights[0] * train_test_preds['demand_rf'] + best_weights[1] * train_test_preds['demand_xgboost'] + best_weights[2] * train_test_preds[
        'demand_lgbm'] +
            best_weights[3] * train_test_preds['demand_mlp'] + best_weights[4] * train_test_preds['demand_svm'] + best_weights[5] * train_test_preds[
                'demand_ridge'] +
            best_weights[6] * train_test_preds['demand_lasso'] + best_weights[7] * train_test_preds['demand_elasticnet'] + best_weights[8] * train_test_preds[
                'demand_ransac'] +
            best_weights[9] * train_test_preds['demand_individual_sarima']
    )

    # Averaging evaluation (weighted averaging w/o lstm)
    averaging_evaluation(train_preds, test_preds, forecast, train_test_preds,
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_train_preds.csv',
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_test_preds.csv', 'wa_wo_lstm_ensemble',
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_forecast.csv',
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_all_y_preds.csv',
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_train_test_preds.png',
                         'models/ensemble/weighted_averaging/ensemble_wa_wo_lstm_forecast.png')


# ############################################################################################################

# META-LEARNER ENSEMBLE - Preparation

# META-LEARNER ENSEMBLE - Preparation

# # Datetime
# datetime_train = train_preds['datetime']

# datetime_test = test_preds['datetime']

# datetime_forecast = forecast['datetime']
# datetimes = pd.concat([datetime_train, datetime_test])

# # Product_id
# product_id_train = train_preds['product_id']
# product_id_test = test_preds['product_id']
# product_id_forecast = forecast['product_id']
# product_ids = pd.concat([product_id_train, product_id_test])

# y_train = train_preds['real_demand']
# y_test = test_preds['real_demand']

# base_model_features = [col for col in train_preds.columns if col not in ['datetime', 'product_id', 'real_demand']]

# # ############################################################################################################
# # # Get all the features for the robustness check

# data, train, test, forecast_all, X_train_all, y_train_all, X_test_all, y_test_all, X_forecast_all, datetime_train2, datetime_test2, datetime_forecast2, datetimes2, product_id_train2, product_id_test2, product_ids2, product_id_forecast2 = create_pipeline(feature_selection=False)

# # concatenate everything

# X_train_all = pd.concat([datetime_train2, X_train_all], axis=1)
# X_train_all = pd.concat([product_id_train2, X_train_all], axis=1)

# X_test_all = pd.concat([datetime_test2, X_test_all], axis=1)
# X_test_all = pd.concat([product_id_test2, X_test_all], axis=1)

# X_forecast_all = pd.concat([datetime_forecast2, X_forecast_all], axis=1)
# X_forecast_all = pd.concat([product_id_forecast2, X_forecast_all], axis=1)

# # Reset index of X_train, X_test, X_forecast
# X_train_all.reset_index(drop=True, inplace=True)
# X_test_all.reset_index(drop=True, inplace=True)
# X_forecast_all.reset_index(drop=True, inplace=True)
# # X_train_test_preds_all = pd.concat([X_train_all, X_test_all])
# # X_train_test_preds_all.reset_index(drop=True, inplace=True)

# # Concatenate train, test, forecast with ... train_test_preds
# train_preds = pd.merge(train_preds, X_train_all, on=['datetime', 'product_id'], how='left')
# test_preds = pd.merge(test_preds, X_test_all, on=['datetime', 'product_id'], how='left')
# forecast = pd.merge(forecast, X_forecast_all, on=['datetime', 'product_id'], how='left')
# # train_test_preds = pd.merge(train_test_preds, X_train_test_preds_all, on=['datetime', 'product_id'], how='left')

# # Load all features
# features = pd.read_csv('feature_selection/1st_iteration/rf_importance_1st_iteration.csv')
# feature_list = features['feature'].tolist()

# # Calculate the number of entries that make up the first x%
# num_entries_5_percent = int(len(feature_list) * 0.05)
# num_entries_20_percent = int(len(feature_list) * 0.20)
# num_entries_50_percent = int(len(feature_list) * 0.50)
# num_entries_100_percent = int(len(feature_list) * 1)

# # Get the first 10% of the entries
# first_5_percent = feature_list[:num_entries_5_percent]
# first_20_percent = feature_list[:num_entries_20_percent]
# first_50_percent = feature_list[:num_entries_50_percent]
# first_100_percent = feature_list[:num_entries_100_percent]

# param_dist = {
#     'n_estimators': [664],
#     'max_features': ["sqrt"],
#     'max_depth': [64],
#     'min_samples_split': [4],
#     'min_samples_leaf': [3],
#     'bootstrap': [True]
# }

# # 1st model (as is)
# # get the features for the first model
# X_train_1 = train_preds[base_model_features]
# X_test_1 = test_preds[base_model_features]
# X_forecast_1 = forecast[base_model_features]

# # RandomSearchCV for HPO
# random_search, best_model, X_train_1, y_train = search_cv(RandomForestRegressor(), X_train_1, y_train, param_dist, 'models/ensemble/ensemble_1/rf_model.pkl', 'models/ensemble/ensemble_1/rf_hyperparameters.json',
#                                                                n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/ensemble_1/rf_random_search_results.csv', param_dist)


# # Fit, predict, and evaluate the model
# X_all_1 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_1/rf_train_preds.csv', 'models/ensemble/ensemble_1/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/ensemble_1/rf_model_refit.pkl', 'models/ensemble/ensemble_1/rf_all_y_preds.csv', 'models/ensemble/ensemble_1/rf_predictions.csv', 'models/ensemble/ensemble_1/rf_train_test_preds.png', 'models/ensemble/ensemble_1/rf_forecast.png', X_train_1, y_train, X_test_1, y_test, X_forecast_1, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all_1, 'models/ensemble/ensemble_1/rf_feature_importance.json', 'models/ensemble/ensemble_1/rf_feature_importance.png')


# # 2nd model (base learner preds + top 5 % of features from 1st iteration)
# X_train_2 = train_preds[base_model_features + first_5_percent]
# X_test_2 = test_preds[base_model_features + first_5_percent]
# X_forecast_2 = forecast[base_model_features + first_5_percent]

# # RandomSearchCV for HPO
# random_search, best_model, X_train_2, y_train = search_cv(RandomForestRegressor(), X_train_2, y_train, param_dist, 'models/ensemble/ensemble_2/rf_model.pkl', 'models/ensemble/ensemble_2/rf_hyperparameters.json',
#                                                             n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/ensemble_2/rf_random_search_results.csv', param_dist)

# # Fit, predict, and evaluate the model
# X_all_2 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_2/rf_train_preds.csv', 'models/ensemble/ensemble_2/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/ensemble_2/rf_model_refit.pkl', 'models/ensemble/ensemble_2/rf_all_y_preds.csv', 'models/ensemble/ensemble_2/rf_predictions.csv', 'models/ensemble/ensemble_2/rf_train_test_preds.png', 'models/ensemble/ensemble_2/rf_forecast.png', X_train_2, y_train, X_test_2, y_test, X_forecast_2, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all_2, 'models/ensemble/ensemble_2/rf_feature_importance.json', 'models/ensemble/ensemble_2/rf_feature_importance.png')


# # 3rd model (base learner preds + top 20 % of features from 1st iteration)
# X_train_3 = train_preds[base_model_features + first_20_percent]
# X_test_3 = test_preds[base_model_features + first_20_percent]
# X_forecast_3 = forecast[base_model_features + first_20_percent]

# # RandomSearchCV for HPO
# random_search, best_model, X_train_3, y_train = search_cv(RandomForestRegressor(), X_train_3, y_train, param_dist, 'models/ensemble/ensemble_3/rf_model.pkl', 'models/ensemble/ensemble_3/rf_hyperparameters.json',
#                                                             n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/ensemble_3/rf_random_search_results.csv', param_dist)

# # Fit, predict, and evaluate the model
# X_all_3 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_3/rf_train_preds.csv', 'models/ensemble/ensemble_3/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/ensemble_3/rf_model_refit.pkl', 'models/ensemble/ensemble_3/rf_all_y_preds.csv', 'models/ensemble/ensemble_3/rf_predictions.csv', 'models/ensemble/ensemble_3/rf_train_test_preds.png', 'models/ensemble/ensemble_3/rf_forecast.png', X_train_3, y_train, X_test_3, y_test, X_forecast_3, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all_3, 'models/ensemble/ensemble_3/rf_feature_importance.json', 'models/ensemble/ensemble_3/rf_feature_importance.png')


# # 4th model (base learner preds + top 50 % of features from 1st iteration)
# X_train_4 = train_preds[base_model_features + first_50_percent]
# X_test_4 = test_preds[base_model_features + first_50_percent]
# X_forecast_4 = forecast[base_model_features + first_50_percent]

# # RandomSearchCV for HPO
# random_search, best_model, X_train_4, y_train = search_cv(RandomForestRegressor(), X_train_4, y_train, param_dist, 'models/ensemble/ensemble_4/rf_model.pkl', 'models/ensemble/ensemble_4/rf_hyperparameters.json',
#                                                             n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/ensemble_4/rf_random_search_results.csv', param_dist)

# # Fit, predict, and evaluate the model
# X_all_4 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_4/rf_train_preds.csv', 'models/ensemble/ensemble_4/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/ensemble_4/rf_model_refit.pkl', 'models/ensemble/ensemble_4/rf_all_y_preds.csv', 'models/ensemble/ensemble_4/rf_predictions.csv', 'models/ensemble/ensemble_4/rf_train_test_preds.png', 'models/ensemble/ensemble_4/rf_forecast.png', X_train_4, y_train, X_test_4, y_test, X_forecast_4, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all_4, 'models/ensemble/ensemble_4/rf_feature_importance.json', 'models/ensemble/ensemble_4/rf_feature_importance.png')

# # 5th model (base learner preds + all features from 1st iteration)
# X_train_5 = train_preds[base_model_features + first_100_percent]
# X_test_5 = test_preds[base_model_features + first_100_percent]
# X_forecast_5 = forecast[base_model_features + first_100_percent]

# # RandomSearchCV for HPO
# random_search, best_model, X_train_5, y_train = search_cv(RandomForestRegressor(), X_train_5, y_train, param_dist, 'models/ensemble/ensemble_5/rf_model.pkl', 'models/ensemble/ensemble_5/rf_hyperparameters.json',
#                                                             n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/ensemble_5/rf_random_search_results.csv', param_dist)

# # Fit, predict, and evaluate the model
# X_all_5 = fit_predict_evaluate(best_model, 'models/ensemble/ensemble_5/rf_train_preds.csv', 'models/ensemble/ensemble_5/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/ensemble_5/rf_model_refit.pkl', 'models/ensemble/ensemble_5/rf_all_y_preds.csv', 'models/ensemble/ensemble_5/rf_predictions.csv', 'models/ensemble/ensemble_5/rf_train_test_preds.png', 'models/ensemble/ensemble_5/rf_forecast.png', X_train_5, y_train, X_test_5, y_test, X_forecast_5, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all_5, 'models/ensemble/ensemble_5/rf_feature_importance.json', 'models/ensemble/ensemble_5/rf_feature_importance.png')


# ############################################################################################################

# # Parallel coordinate plot - You can comment it out if you only have n_iter = 1
# scaler = MinMaxScaler()
# results = results.rename(columns={'param_n_estimators': 'n_estimators', 'param_max_depth': 'max_depth', 'param_min_samples_split': 'min_samples_split', 'param_min_samples_leaf': 'min_samples_leaf'})
# for param in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
#     results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
# results = results.drop(columns=['param_max_features', 'param_bootstrap', 'std_test_score', 'rank_test_score'])
# plt.figure(figsize=(14, 7))
# parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha = 0.25)
# plt.legend().remove()
# plt.savefig('models/ensemble/ensemble_1/rf_parallel_coordinates.png')

# param_dist = {
#     'n_estimators': randint(250, 671),
#     'max_features': ["sqrt"],
#     'max_depth': randint(12, 38),
#     'min_samples_split': randint(3, 13),
#     'min_samples_leaf': randint(7, 15),
#     'bootstrap': [True]
# }

# param_dist = {
#     'n_estimators': randint(270, 630),
#     'max_features': ["sqrt"],
#     'max_depth': randint(16, 32),
#     'min_samples_split': randint(9, 13),
#     'min_samples_leaf': randint(7, 9),
#     'bootstrap': [True]
# }

# Random Forest Ensemble
# HP tuning
# Define the range of hyperparameters
# param_dist = {
#     'n_estimators': randint(200, 750),
#     'max_features': ["sqrt"],
#     'max_depth': randint(17, 78),
#     'min_samples_split': randint(3, 17),
#     'min_samples_leaf': randint(2, 10),
#     'bootstrap': [True]
# }
# param_dist = {
#     'n_estimators': randint(219, 671),
#     'max_features': ["sqrt"],
#     'max_depth': randint(21, 74),
#     'min_samples_split': randint(3, 10),
#     'min_samples_leaf': randint(2, 5),
#     'bootstrap': [True]
# }


# # RandomSearchCV for HPO
# random_search, best_model, X_train, y_train = search_cv(RandomForestRegressor(), X_train, y_train, param_dist, 'models/ensemble/rf_without_lstm/rf_model.pkl', 'models/ensemble/rf_without_lstm/rf_hyperparameters.json',
#                                                                n_iter=1, num_folds=5, search = 'random_search', compressed = True)

# # Save results of RandomizedSearchCV
# results = save_results(random_search, 'models/ensemble/rf_without_lstm/rf_random_search_results.csv', param_dist)

# # Parallel coordinate plot
# scaler = MinMaxScaler()
# results = results.rename(columns={'param_n_estimators': 'n_estimators', 'param_max_depth': 'max_depth', 'param_min_samples_split': 'min_samples_split', 'param_min_samples_leaf': 'min_samples_leaf'})
# for param in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
#     results[param] = scaler.fit_transform(results[param].values.reshape(-1, 1))
# results = results.drop(columns=['param_max_features', 'param_bootstrap', 'std_test_score', 'rank_test_score'])
# plt.figure(figsize=(14, 7))
# parallel_coordinates(results, 'mean_test_score', colormap='viridis', alpha = 0.25)
# plt.legend().remove()
# plt.savefig('models/ensemble/rf_without_lstm/rf_parallel_coordinates.png')

# # Fit, predict, and evaluate the model
# X_all = fit_predict_evaluate(best_model, 'models/ensemble/rf_without_lstm/rf_train_preds.csv', 'models/ensemble/rf_without_lstm/rf_test_preds.csv', RandomForestRegressor, 'models/ensemble/rf_without_lstm/rf_model_refit.pkl', 'models/ensemble/rf_without_lstm/rf_all_y_preds.csv', 'models/ensemble/rf_without_lstm/rf_predictions.csv', 'models/ensemble/rf_without_lstm/rf_train_test_preds.png', 'models/ensemble/rf_without_lstm/rf_forecast.png', X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast, compressed=True)

# # Feature importance plot top 15
# feature_importance_plot(best_model, X_all, 'models/ensemble/rf_without_lstm/rf_feature_importance.json', 'models/ensemble/rf_without_lstm/rf_feature_importance.png')


# ############################################################################################################
# # Ensemble Selection
# # Random forest
# with open('models/rf/rf_hyperparameters.json', 'r') as f:
#     param_dist_rf = json.load(f)

# # Wrapping the parameters in a list to make them iterable for RandomizedSearchCV
# param_dist_rf_iterable = {k: [v] for k, v in param_dist_rf.items()}

# random_search_rf, best_model, X_train, y_train = search_cv(RandomForestRegressor(),
#                                                         X_train,
#                                                         y_train,
#                                                         param_dist_rf_iterable,
#                                                         'models/ensemble/ensemble_selection/rf_model_without_lstm.pkl',
#                                                         'models/ensemble/ensemble_selection/rf_hyperparameters_without_lstm.json',
#                                                         n_iter=1,
#                                                         num_folds=5,
#                                                         search = 'random_search',
#                                                         compressed = True)

# results = save_results(random_search_rf, 'models/ensemble/ensemble_selection/rf_random_search_results_without_lstm.csv', param_dist_rf_iterable)

# ############################################################################################################


# # Split off observations after 2022-01-01 as validation set
# X = train_preds.drop(columns=['real_demand','product_id'])
# y = train_preds[['datetime', 'real_demand']]

# cutoff_test = pd.to_datetime('2022-01-01')
# X_train2 = X[X['datetime'] <= cutoff_test]
# y_train2 = y[y['datetime'] <= cutoff_test]
# X_val = X[X['datetime'] > cutoff_test]
# y_val = y[y['datetime'] > cutoff_test]
# X_train2 = X_train2.drop(columns=['datetime'])
# y_train2 = y_train2.drop(columns=['datetime'])
# X_val = X_val.drop(columns=['datetime'])
# y_val = y_val.drop(columns=['datetime'])

# # LGBM
# with open('models/lgbm/lgbm_hyperparameters.json', 'r') as f:
#     param_dist_lgbm = json.load(f)

# # Wrapping the parameters in a list to make them iterable for RandomizedSearchCV
# param_dist_lgbm_iterable = {k: [v] for k, v in param_dist_lgbm.items()}

# random_search_lgbm, best_model, X_train, y_train = search_cv(LGBMRegressor(objective='regression',
#                                                                   metric='rmse',
#                                                                   early_stopping_round=10),
#                                                                   X_train2,
#                                                                   y_train2,
#                                                                   param_dist_lgbm_iterable,
#                                                                   'models/ensemble/ensemble_selection/lgbm_model_without_lstm.pkl',
#                                                                   'models/ensemble/ensemble_selection/lgbm_hyperparameters_without_lstm.json',
#                                                                   n_iter=1,
#                                                                   num_folds=5,
#                                                                   validation=True,
#                                                                   X_val=X_val,
#                                                                   y_val=y_val,
#                                                                   lgbm = True)
# results = save_results(random_search_lgbm, 'models/ensemble/ensemble_selection/lgbm_random_search_results_without_lstm.csv', param_dist_lgbm_iterable)

# ############################################################################################################
# # XGBoost
# with open('models/xgboost/xgboost_hyperparameters.json', 'r') as f:
#     param_dist_xgboost = json.load(f)

# # Wrapping the parameters in a list to make them iterable for RandomizedSearchCV
# param_dist_xgboost_iterable = {k: [v] for k, v in param_dist_xgboost.items()}

# random_search_xgboost, best_model, X_train, y_train = search_cv(XGBRegressor(eval_metric='rmse',
#                                                                      early_stopping_rounds=10),
#                                                                      X_train2,
#                                                                      y_train2,
#                                                                      param_dist_xgboost_iterable,
#                                                                      'models/ensemble/ensemble_selection/xgboost_model_without_lstm.pkl',
#                                                                      'models/ensemble/ensemble_selection/xgboost_hyperparameters_without_lstm.json',
#                                                                      n_iter=1,
#                                                                      num_folds=5,
#                                                                      validation=True,
#                                                                      X_val=X_val,
#                                                                      y_val=y_val)

# results = save_results(random_search_xgboost, 'models/ensemble/ensemble_selection/xgboost_random_search_results_without_lstm.csv', param_dist_xgboost_iterable)

if __name__ == '__main__':
    main()
