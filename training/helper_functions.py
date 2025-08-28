# Helper Functions (for training)

import numpy as np
import pandas as pd
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, HalvingRandomSearchCV
from skopt import BayesSearchCV
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, make_scorer
import pickle
import joblib
import gzip
import warnings

warnings.filterwarnings("ignore")


def search_cv(model, X_train, y_train, param_dist, model1_path, best_params1_path, n_iter=5, num_folds=3,
              validation=False, X_val=None, y_val=None, search='random_search', max_resources=500, compressed=False, lgbm=False):
    # Define cross validation
    cv = TimeSeriesSplit(n_splits=num_folds)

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

    # Create customized scoring function
    score = make_scorer(smape, greater_is_better=False)

    if search == 'random_search':
        # Use RandomizedSearchCV to find the best hyperparameters
        search = RandomizedSearchCV(estimator=model,
                                    param_distributions=param_dist,
                                    n_iter=n_iter,
                                    cv=cv,
                                    scoring=score,
                                    n_jobs=-1,
                                    verbose=3,
                                    random_state=42,
                                    )

    elif search == 'halving_random_search':
        search = HalvingRandomSearchCV(estimator=model,
                                       param_distributions=param_dist,
                                       cv=cv,
                                       max_resources=max_resources,
                                       scoring=score,
                                       n_jobs=-1,
                                       verbose=3,
                                       random_state=42)

    else:  # use bayesian optimization
        search = BayesSearchCV(estimator=model,
                               search_spaces=param_dist,
                               n_iter=n_iter,
                               cv=cv,
                               scoring=score,
                               n_jobs=-1,
                               verbose=3,
                               random_state=42)

    # Fit the model

    with joblib.parallel_backend('threading'):
        if validation:
            if lgbm == False:
                search.fit(X_train, y_train,
                           eval_set=[(X_val, y_val)],
                           verbose=True
                           )
            else:
                search.fit(X_train, y_train,
                           eval_set=[(X_val, y_val)],
                           )
        else:
            search.fit(X_train, y_train)

    if X_val is not None and y_val is not None:
        X_train = pd.concat([X_train, X_val])
        y_train = pd.concat([y_train, y_val])

    # Save the best model and hyperparameters
    best_model = search.best_estimator_

    if not compressed:
        with open(model1_path, 'wb') as model_file:
            pickle.dump(best_model, model_file)
    else:
        with gzip.open(model1_path, 'wb') as model_file:
            pickle.dump(best_model, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    hyperparameters = search.best_params_

    with open(best_params1_path, 'w') as f:
        json.dump(hyperparameters, f)

    return search, best_model, X_train, y_train


# Save results of RandomizedSearchCV
def save_results(search, path, param_dist):
    results = pd.DataFrame(search.cv_results_)
    interested_columns = ['param_' + param for param in param_dist.keys()] + ['mean_test_score', 'std_test_score', 'rank_test_score']
    results = results[interested_columns]
    results = results.sort_values(by='rank_test_score')
    results['mean_test_score'] = -results['mean_test_score']
    results.to_csv(path)

    return results


# Model fitting, prediction, and evaluation
def fit_predict_evaluate(best_model,
                         train_preds_path, test_preds_path,
                         estimator, model2_path,
                         all_y_preds_path, predictions_path,
                         train_test_preds_png_path, forecast_png_path,
                         X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train,
                         product_id_test, product_ids, product_id_forecast,
                         early_stopping=False, hyperparameters_path=None, compressed=False, ensemble=False, train_test_preds=None):
    # Make predictions
    train_preds = best_model.predict(X_train)
    test_preds = best_model.predict(X_test)

    # Create dataframe with real demand
    internal_data = pd.read_csv('data/demand_data_IFX.csv')
    internal_data['datetime'] = pd.to_datetime(internal_data['reporting_month_start']).dt.to_period('M').dt.to_timestamp()
    internal_data = internal_data[['datetime', 'product_id', 'demand']]
    internal_data.rename(columns={'demand': 'real_demand'}, inplace=True)
    real_demand_train_df = internal_data[internal_data['datetime'].isin(datetime_train)]
    real_demand_test_df = internal_data[internal_data['datetime'].isin(datetime_test)]

    # Create data frames with demand predictions
    train_preds_df = pd.DataFrame({'demand': train_preds, 'datetime': datetime_train, 'product_id': product_id_train})
    test_preds_df = pd.DataFrame({'demand': test_preds, 'datetime': datetime_test, 'product_id': product_id_test})

    # Merge real demand with predictions on datetime and product_id
    train_preds_df = pd.merge(real_demand_train_df, train_preds_df, on=['datetime', 'product_id'], how='left')
    train_preds_df.to_csv(train_preds_path, index=False)
    test_preds_df = pd.merge(real_demand_test_df, test_preds_df, on=['datetime', 'product_id'], how='left')
    test_preds_df.to_csv(test_preds_path, index=False)

    # Retrain model on all data
    if ensemble:
        X_all = train_test_preds
    else:
        X_all = pd.concat([X_train, X_test])

    y_all = pd.concat([y_train, y_test])

    if early_stopping:
        with open(hyperparameters_path, 'r') as f:
            best_params = json.load(f)
        best_model_refit = estimator(**best_params)
        best_model_refit = best_model_refit.set_params(n_estimators=best_model._best_iteration)
    else:
        best_model_refit = estimator(**best_model.get_params())
    best_model_refit.fit(X_all, y_all)

    if not compressed:
        with open(model2_path, 'wb') as model_file:
            pickle.dump(best_model_refit, model_file)
    else:
        with gzip.open(model2_path, 'wb') as model_file:
            pickle.dump(best_model_refit, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    y_preds = best_model_refit.predict(X_all)

    # Make predictions for the next 9 months
    predictions = best_model_refit.predict(X_forecast)

    # Create data frames with all values (y_preds, predictions) and datetime (set as index)
    y_all = pd.DataFrame(y_all)
    y_all['datetime'] = datetimes

    datetime_preds = pd.DataFrame(list(datetimes))
    datetime_preds['datetime'] = datetime_preds[0]
    y_preds = pd.DataFrame(list(y_preds))
    y_preds['datetime'] = datetime_preds['datetime']

    datetime_predictions = pd.DataFrame(list(datetime_forecast))
    datetime_predictions['datetime'] = datetime_predictions[0]
    predictions = pd.DataFrame(list(predictions))
    predictions['datetime'] = datetime_predictions['datetime']

    # Create data frame with demand predictions (train+test)
    y_preds_df = pd.DataFrame({'demand': y_preds[0], 'datetime': y_preds['datetime'], 'product_id': list(product_ids)})

    # Create data frame with real demand
    real_demand_all_y_df = pd.concat([real_demand_train_df, real_demand_test_df])
    real_demand_all_y_df = real_demand_all_y_df[real_demand_all_y_df['datetime'].isin(datetimes)]

    # Merge real demand with predictions (train+test) on datetime and product_id
    train_test_preds_df = pd.merge(real_demand_all_y_df, y_preds_df, on=['datetime', 'product_id'], how='left')
    train_test_preds_df.to_csv(all_y_preds_path, index=False)

    # Save forecast predictions
    pd.DataFrame({'demand': predictions[0], 'datetime': predictions['datetime'], 'product_id': list(product_id_forecast)}).to_csv(predictions_path, index=False)

    # Aggregate demand values by datetime (sum)
    train_preds_df = train_preds_df.groupby('datetime').sum().reset_index()
    train_preds_df.set_index('datetime', inplace=True)

    test_preds_df = test_preds_df.groupby('datetime').sum().reset_index()
    test_preds_df.set_index('datetime', inplace=True)

    predictions = predictions.groupby('datetime').sum().reset_index()
    predictions.set_index('datetime', inplace=True)

    train_test_preds_df = train_test_preds_df.groupby('datetime').sum().reset_index()
    train_test_preds_df.set_index('datetime', inplace=True)

    # Plot aggregated demand of train_preds, test_preds and y_all against datetime
    plt.figure(figsize=(14, 7))
    plt.plot(train_test_preds_df['real_demand'], label='Actual')
    plt.plot(train_preds_df['demand'], label='Training Predictions')
    plt.plot(test_preds_df['demand'], label='Test Predictions')
    plt.legend()
    plt.savefig(train_test_preds_png_path)
    plt.close()

    # Plot aggregated demand demand of y_preds, predictions and y_all against datetime
    plt.figure(figsize=(14, 7))
    plt.plot(train_test_preds_df['real_demand'], label='Actual')
    plt.plot(train_test_preds_df['demand'], label='Training Predictions')
    plt.plot(predictions, label='Forecast')
    plt.legend()
    plt.savefig(forecast_png_path)
    plt.close()

    return X_all


# Feature importance plot
def feature_importance_plot(best_model, X_all, path1, path2, num_features=15):
    importance = best_model.feature_importances_
    features = X_all.columns
    importance_scores = dict(zip(features, importance))
    importance_scores = dict(sorted(importance_scores.items(), key=lambda x: x[1], reverse=True))
    importance_scores = pd.DataFrame(importance_scores.items(), columns=['feature', 'importance'])
    importance_scores.to_csv(path1)

    top_15_features = importance_scores.head(15)

    plt.figure(figsize=(14, 7))
    plt.bar(top_15_features['feature'], top_15_features['importance'])
    plt.ylabel('Feature Importance')
    plt.xlabel('Feature')
    plt.xticks(rotation=90)
    plt.title(f'Top {num_features} Feature Importances')
    plt.savefig(path2)
    plt.close()


def test_models_get_data(X_train, y_train,
                         X_val=None, y_val=None):
    if X_val is not None and y_val is not None:
        X_train = pd.concat([X_train, X_val])
        y_train = pd.concat([y_train, y_val])

    return X_train, y_train


# This is for reconstructing the results
# Model fitting, prediction, and evaluation
def test_models(base_learner, model, model_refit,
                X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test,
                product_ids, product_id_forecast,
                ensemble=False, train_test_preds=None):
    # Load model prediction images
    if ensemble:
        train_test_image = plt.imread(f'models/ensemble/ensemble_{base_learner}/{base_learner}_train_test_preds.png')
        forecast_image = plt.imread(f'models/ensemble/ensemble_{base_learner}/{base_learner}_forecast.png')

    else:
        train_test_image = plt.imread(f'models/{base_learner}/{base_learner}_train_test_preds.png')
        forecast_image = plt.imread(f'models/{base_learner}/{base_learner}_forecast.png')

    # Make predictions
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    # Create dataframe with real demand
    internal_data = pd.read_csv('data/demand_data_IFX.csv')
    internal_data['datetime'] = pd.to_datetime(internal_data['reporting_month_start']).dt.to_period('M').dt.to_timestamp()
    internal_data = internal_data[['datetime', 'product_id', 'demand']]
    internal_data.rename(columns={'demand': 'real_demand'}, inplace=True)
    real_demand_train_df = internal_data[internal_data['datetime'].isin(datetime_train)]
    real_demand_test_df = internal_data[internal_data['datetime'].isin(datetime_test)]

    # Create data frames with demand predictions
    train_preds_df = pd.DataFrame({'demand': train_preds, 'datetime': datetime_train, 'product_id': product_id_train})
    test_preds_df = pd.DataFrame({'demand': test_preds, 'datetime': datetime_test, 'product_id': product_id_test})

    # Merge real demand with predictions on datetime and product_id
    train_preds_df = pd.merge(real_demand_train_df, train_preds_df, on=['datetime', 'product_id'], how='left')
    test_preds_df = pd.merge(real_demand_test_df, test_preds_df, on=['datetime', 'product_id'], how='left')

    # Retrain model on all data
    if ensemble:
        X_all = train_test_preds
    else:
        X_all = pd.concat([X_train, X_test])

    y_all = pd.concat([y_train, y_test])

    y_preds = model_refit.predict(X_all)

    # Make predictions for the next 9 months
    predictions = model_refit.predict(X_forecast)

    # Create data frames with all values (y_preds, predictions) and datetime (set as index)
    y_all = pd.DataFrame(y_all)
    y_all['datetime'] = datetimes

    datetime_preds = pd.DataFrame(list(datetimes))
    datetime_preds['datetime'] = datetime_preds[0]
    y_preds = pd.DataFrame(list(y_preds))
    y_preds['datetime'] = datetime_preds['datetime']

    datetime_predictions = pd.DataFrame(list(datetime_forecast))
    datetime_predictions['datetime'] = datetime_predictions[0]
    predictions = pd.DataFrame(list(predictions))
    predictions['datetime'] = datetime_predictions['datetime']

    # Create data frame with demand predictions (train+test)
    y_preds_df = pd.DataFrame({'demand': y_preds[0], 'datetime': y_preds['datetime'], 'product_id': list(product_ids)})

    # Create data frame with real demand
    real_demand_all_y_df = pd.concat([real_demand_train_df, real_demand_test_df])
    real_demand_all_y_df = real_demand_all_y_df[real_demand_all_y_df['datetime'].isin(datetimes)]

    # Merge real demand with predictions (train+test) on datetime and product_id
    train_test_preds_df = pd.merge(real_demand_all_y_df, y_preds_df, on=['datetime', 'product_id'], how='left')

    # Save forecast predictions
    pd.DataFrame({'demand': predictions[0], 'datetime': predictions['datetime'], 'product_id': list(product_id_forecast)})

    # Aggregate demand values by datetime (sum)
    train_preds_df = train_preds_df.groupby('datetime').sum().reset_index()
    train_preds_df.set_index('datetime', inplace=True)

    test_preds_df = test_preds_df.groupby('datetime').sum().reset_index()
    test_preds_df.set_index('datetime', inplace=True)

    predictions = predictions.groupby('datetime').sum().reset_index()
    predictions.set_index('datetime', inplace=True)

    train_test_preds_df = train_test_preds_df.groupby('datetime').sum().reset_index()
    train_test_preds_df.set_index('datetime', inplace=True)

    # Create the first plot (train + test)
    fig1, ax1 = plt.subplots(figsize=(14, 7))
    ax1.plot(train_test_preds_df['real_demand'], label='Actual')
    ax1.plot(train_preds_df['demand'], label='Training Predictions')
    ax1.plot(test_preds_df['demand'], label='Test Predictions')
    ax1.legend()
    fig1.canvas.draw()  # Ensure the figure is drawn
    image1 = np.frombuffer(fig1.canvas.tostring_rgb(), dtype='uint8').reshape(fig1.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig1)  # Close the figure to prevent it from displaying

    # Create the second plot (forecast)
    fig2, ax2 = plt.subplots(figsize=(14, 7))
    ax2.plot(train_test_preds_df['real_demand'], label='Actual')
    ax2.plot(train_test_preds_df['demand'], label='Training Predictions')
    ax2.plot(predictions, label='Forecast')
    ax2.legend()
    fig2.canvas.draw()  # Ensure the figure is drawn
    image2 = np.frombuffer(fig2.canvas.tostring_rgb(), dtype='uint8').reshape(fig2.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig2)  # Close the figure to prevent it from displaying

    # Combine images into two plots with two subplots each
    fig_combined_1, axs_combined_1 = plt.subplots(1, 2, figsize=(28, 14))
    # First combined plot
    axs_combined_1[0].imshow(train_test_image)
    axs_combined_1[0].axis('off')
    axs_combined_1[0].set_title('Actual Train/Test')

    axs_combined_1[1].imshow(image1)
    axs_combined_1[1].axis('off')
    axs_combined_1[1].set_title('Reconstructed Train/Test')

    plt.tight_layout()
    plt.show()

    # Second combined plot
    fig_combined_2, axs_combined_2 = plt.subplots(1, 2, figsize=(28, 14))
    axs_combined_2[0].imshow(forecast_image)
    axs_combined_2[0].axis('off')
    axs_combined_2[0].set_title('Actual Forecast')

    axs_combined_2[1].imshow(image2)
    axs_combined_2[1].axis('off')
    axs_combined_2[1].set_title('Reconstructed Forecast')

    plt.tight_layout()
    plt.show()
