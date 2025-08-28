"""
lstm_helper_functions.py

This module contains helper functions for creating, training, and evaluating LSTM models for time series forecasting.
These functions handle data preprocessing, sequence creation, model building, hyperparameter search, and forecasting.

Key functions include:
1. Data Preparation:
   - create_dataset_internal_external_clustering: Prepares and merges internal and external data, adds demand clusters, and imputes missing values.
   - encode: Encodes categorical variables and drops unnecessary columns.
   - remove_products_with_insufficient_data: Filters out products with insufficient data for the specified lookback period.
   - create_both_sequences: Creates feature and target sequences for LSTM training.

2. Pipeline Creation:
   - create_pipeline_lstm: Creates and preprocesses input data for LSTM models, including encoding, sorting, and handling missing values.
   - scale_and_cast_data: Scales numerical features and converts boolean values to floats for compatibility with LSTM.

3. Model Building:
   - create_lstm: Builds and compiles an LSTM model with specified hyperparameters.
   - reshape_3Dto2D and reshape_2Dto3D: Reshape functions for data compatibility.

4. Hyperparameter Search:
   - search_cv_lstm: Performs hyperparameter search using RandomizedSearchCV or HalvingRandomSearchCV with custom scoring.

5. Predictions and Evaluation:
   - preds_to_demand: Converts model predictions to demand values.
   - inverse_scaled_demand: Inverse scales demand values to original scale.
   - data_to_preds: Generates predictions using the trained model and saves them.
   - fit_predict_evaluate_lstm: Fits the model on training data, makes predictions, and evaluates the model.

6. Forecasting:
   - forecasting_lstm: Uses the trained LSTM model to make future forecasts and save the results.

The module ensures reproducibility and scalability in LSTM-based time series forecasting tasks.
"""

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow debug info
import random
import joblib
import time
from typing import Optional, Union

import tensorflow as tf
import numpy as np
from numpy import ndarray, array, where, number
import pandas as pd
import json
from keras import layers, models, optimizers
from sklearn.preprocessing import StandardScaler
from pandas import DataFrame, Timestamp, Series, to_datetime, to_numeric
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, HalvingRandomSearchCV
from sklearn.metrics import make_scorer

from preprocessing import load_internal_indicators, load_and_lag_external_indicators, \
    load_demand_pattern_classification, encode_and_impute, merge_internal_external

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


def create_dataset_internal_external_clustering() -> DataFrame:
    """
    Read the dataset and create a products timeseries dictionary.

    Returns:
    DataFrame: Processed data with internal and external indicators, demand cluster, and imputed values.
    """

    internal_data: DataFrame = load_internal_indicators(False, False)

    external_data: DataFrame = load_and_lag_external_indicators(0, lagging=False)

    product_cluster: DataFrame = load_demand_pattern_classification()

    # Add demand cluster to internal data
    internal_data['demand_cluster'] = internal_data['product_id'].map(product_cluster['demand_cluster'])

    # Impute data
    data = encode_and_impute(internal_data, encoding=False)

    # merge and reorder data
    data = merge_internal_external(data, external_data)

    data = data[
        ['datetime', 'product_id'] + [col for col in data.columns.tolist() if col not in ['datetime', 'product_id']]]
    return data


def encode(data: DataFrame) -> DataFrame:
    """
    Encode categorical variables and drop unnecessary columns.

    Parameters:
    data (DataFrame): The input data

    Returns:
    DataFrame: Encoded data
    """
    # Encode product id
    data['product_id'] = data['product_id'].str.lstrip('P')
    data['product_id'] = to_numeric(data['product_id'])

    # Split datetime
    data['month'] = data['datetime'].dt.month
    data['year'] = data['datetime'].dt.year

    # Drop columns as parameters
    data = data.drop(
        columns=['product_application', 'product_marketing_name', 'product_main_family', 'product_basic_type'])

    # Get dummies for all categorical variables
    data = pd.get_dummies(data, columns=['year', 'month'] + [col for col in data.columns if
                                                             data[
                                                                 col].dtype == 'object'])  # ['planning_method_latest', 'planning_method_reporting_month', 'demand_cluster']

    return data


def remove_products_with_insufficient_data(data: DataFrame, lookback: int) -> DataFrame:
    """
    Remove products with insufficient data for the specified lookback period.

    Parameters:
    data (DataFrame): The input data
    lookback (int): The lookback period

    Returns:
    DataFrame: Filtered data with sufficient data for the lookback period
    """
    # Count the occurrences of each product_id
    product_counts = data['product_id'].value_counts()

    # Filter out product_ids with count less than lookback
    filtered_product_ids = product_counts[product_counts >= lookback].index

    # Return a new DataFrame with only the desired product_ids
    return data[data['product_id'].isin(filtered_product_ids)]


def create_both_sequences(data: DataFrame, lookback: int) -> (ndarray, ndarray):
    """
    Create sequences for LSTM training.

    Parameters:
    data (DataFrame): The input data
    lookback (int): The lookback period

    Returns:
    tuple: Feature sequences and target sequences
    """
    # Minimum requirement: len(data) > lookback
    X, y = [], []

    for product_id in data['product_id'].unique():
        product_data = data[data['product_id'] == product_id]

        for i in range(len(product_data) - lookback):
            feature = product_data[i:i + lookback]
            target = product_data[i + 1:i + lookback + 1]
            X.append(feature)
            y.append(target)

    X = array(X)
    y = array(y)
    return X, y


def create_pipeline_lstm(lookback: int):
    """
    Create and preprocess the input data for LSTMs.

    Parameters:
    lookback (int): The lookback period for LSTM

    Returns:
    tuple: Processed data, train data, test data, train sequences, train targets, test sequences, test targets, scaler
    """
    # Preprocessing
    data: DataFrame = create_dataset_internal_external_clustering()

    # Encode data
    data = encode(data)

    # Order data by datetime
    data = data.sort_values('datetime')

    # Cut off last 9 months of data (everything after 2023-01-01)
    cutoff_test: Timestamp = to_datetime('2023-01-01')
    train: DataFrame = data[data['datetime'] <= cutoff_test]
    test: DataFrame = data[data['datetime'] > cutoff_test]

    # Drop datetime column
    train = train.drop(columns=['datetime'])
    test = test.drop(columns=['datetime'])

    # Drop rows with missing values in 'demand' column from train and test
    train = train.dropna(subset=['demand'])
    test = test.dropna(subset=['demand'])

    # Remove products which have fewer observations than lookback
    train = remove_products_with_insufficient_data(train, lookback)
    test = remove_products_with_insufficient_data(test, lookback)

    # Handle missing values
    if train['demand'].isnull().any():
        missing_indices = train[train['demand'].isnull()].index
        train = train.drop(index=missing_indices)

    train, test, scaler = scale_and_cast_data(train, test)

    # Create data sequences for each product
    X_train, y_train = create_both_sequences(train, lookback)
    X_test, y_test = create_both_sequences(test, lookback)

    return data, train, test, X_train, y_train, X_test, y_test, scaler


def scale_and_cast_data(train: DataFrame, test: Optional[DataFrame]) -> (
        DataFrame, Optional[DataFrame], StandardScaler):
    """
    Scale numerical features in the train and test datasets using StandardScaler and convert boolean values to float for compatibility since LSTM cannot handle them (True becomes 1.0, False becomes 0.0).

    Parameters:
    train (DataFrame): Training data
    test (DataFrame | None): Testing data, can be None

    Returns:
    tuple: Scaled training data, scaled testing data (if provided), StandardScaler object
    """
    train, test, scaler = scale_numerical_data(train, test)
    train, test = cast_data(train, test)

    return train, test, scaler


def cast_data(train: DataFrame, test: Optional[DataFrame]) -> (DataFrame, Optional[DataFrame]):
    """
    Convert boolean values to float for compatibility since LSTM cannot handle them (True becomes 1.0, False becomes 0.0)

    Parameters:
    train (DataFrame): The training data
    test (DataFrame | None): The testing data, can be None

    Returns:
    tuple: Converted training data, converted testing data (if provided), or None
    """
    bool_features = train.select_dtypes(include=['bool']).columns
    train = train.astype({col: 'float64' for col in bool_features})
    if test is not None:
        test = test.astype({col: 'float64' for col in bool_features})
    return train, test


def scale_numerical_data(train: DataFrame, test: DataFrame) -> (
        DataFrame, Optional[DataFrame], StandardScaler):
    """
    Scale numerical features in the train and test datasets using StandardScaler.

    Parameters:
    train (DataFrame): Training data
    test (DataFrame): Testing data
    numerical_features (list): List of numerical features to scale

    Returns:
    tuple: Scaled training data, scaled testing data, and the scaler object
    """
    numerical_features = train.select_dtypes(include=[number]).columns
    scaler = StandardScaler()
    scaler.fit(train)

    train[numerical_features] = scaler.fit_transform(train[numerical_features])

    if test is not None:
        test[numerical_features] = scaler.transform(test[numerical_features])

    return train, test, scaler


def create_lstm(hidden_size: int, num_layers: int, learning_rate: float, num_features: int, lookback: int) -> models.Sequential:
    """
    Create an LSTM model with the specified parameters.

    Parameters:
    hidden_size (int): The number of hidden units in each LSTM layer
    num_layers (int): The number of LSTM layers
    learning_rate (float): The learning rate for the optimizer
    num_features (int): The number of input features
    lookback (int): The lookback period

    Returns:
    Sequential: The compiled LSTM model
    """
    model = models.Sequential()

    # Reshape the input back to 3D
    model.add(layers.Reshape((lookback, num_features), input_shape=(lookback * num_features,)))

    for i in range(num_layers):
        if i == 0:
            model.add(layers.LSTM(hidden_size, return_sequences=True, input_shape=(lookback, num_features)))
        else:
            model.add(layers.LSTM(hidden_size, return_sequences=True))
    model.add(layers.TimeDistributed(layers.Dense(num_features)))

    # Convert predictions back to 2D, to be able to compare with labels
    model.add(layers.Reshape((lookback * num_features,)))

    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate), loss='mse')
    return model


def reshape_3Dto2D(input_arr: ndarray) -> ndarray:
    """
    Reshape 3D data to 2D for compatibility with RandomSearchCV.

    Parameters:
    input_arr (ndarray): Input 3D array

    Returns:
    ndarray: Reshaped 2D array
    """

    # (observations, lookback, num_features) -> (observations, lookback * num_features)
    return input_arr.reshape((input_arr.shape[0], -1))


def reshape_2Dto3D(input_arr: ndarray, lookback: int, num_features: int) -> ndarray:
    """
    Reshape 2D data back to 3D to its original shape.

    Parameters:
    input_arr (ndarray): Input 2D array
    lookback (int): The lookback period
    num_features (int): The number of input features

    Returns:
    ndarray: Reshaped 3D array
    """

    # (observations, lookback * num_features) -> (observations, lookback, num_features)
    return input_arr.reshape((input_arr.shape[0], lookback, num_features))


def search_cv_lstm(model, X_train: ndarray, y_train: ndarray, param_dist: dict, best_model_path: str, best_params_path: str,
                   n_iter: int = 5, num_folds: int = 3, successive_halving: bool = False):
    """
    Perform hyperparameter search using RandomizedSearchCV or HalvingRandomSearchCV.

    Parameters:
    model (Sequential): The LSTM model
    X_train (ndarray): Training features
    y_train (ndarray): Training targets
    param_dist (dict): Parameter distributions for the search
    best_model_path (str): Path to save the best model
    best_params_path (str): Path to save the best hyperparameters
    n_iter (int): Number of iterations for RandomizedSearchCV
    num_folds (int): Number of folds for cross-validation
    successive_halving (bool): Whether to use successive halving

    Returns:
    tuple: Search results, best model, training features, training targets
    """
    # Define cross validation
    cv = TimeSeriesSplit(n_splits=num_folds)

    # Define SMAPE function for 3D data
    def smape_3d(y_true: ndarray, y_pred: ndarray) -> float:
        """
        Calculate SMAPE for 3D data.

        Parameters:
        y_true (ndarray): True labels with shape (observations, lookback, num_features)
        y_pred (ndarray): Predicted labels with shape (observations, lookback, num_features)

        Returns:
        float: SMAPE value
        """
        # Ensure input arrays are numpy arrays
        y_true = array(y_true)
        y_pred = array(y_pred)

        # Compute absolute differences and sums
        abs_diff = np.abs(y_pred - y_true)
        sum_fc_act = np.abs(y_pred) + np.abs(y_true)

        # Avoid division by zero
        non_zero_mask = sum_fc_act != 0
        smape = np.zeros_like(abs_diff)
        smape[non_zero_mask] = (abs_diff[non_zero_mask] / sum_fc_act[non_zero_mask]) * 100

        # Handling the case where all elements are zero in sum_fc_act
        if np.sum(non_zero_mask) == 0:
            return 0.0

        # Calculate mean SMAPE over all elements
        mean_smape = np.mean(smape)

        return mean_smape

    # Create customized scoring function
    score = make_scorer(smape_3d, greater_is_better=False)

    if not successive_halving:
        # Use RandomizedSearchCV to find the best hyperparameters
        search = RandomizedSearchCV(estimator=model,
                                    param_distributions=param_dist,
                                    n_iter=n_iter,
                                    cv=cv,
                                    scoring=score,
                                    n_jobs=-1,
                                    verbose=3,
                                    random_state=42)
    else:
        search = HalvingRandomSearchCV(estimator=model,
                                       param_distributions=param_dist,
                                       cv=cv,
                                       max_resources=500,
                                       scoring=score,
                                       # n_jobs=-1,
                                       verbose=3,
                                       random_state=42)

    X_train_reshaped = reshape_3Dto2D(X_train)
    y_train_reshaped = reshape_3Dto2D(y_train)

    print(f'Fit start: {time.strftime("%Y%m%d-%H%M%S")}')
    # Fit the model
    with joblib.parallel_backend('threading'):
        search.fit(X_train_reshaped, y_train_reshaped, verbose=1)

    print(f'Fit end: {time.strftime("%Y%m%d-%H%M%S")}')

    # Save the best model and hyperparameters
    best_model = search.best_estimator_.model_

    # Save the best model
    best_model.save(best_model_path)
    print(f"Best model saved to {best_model_path}")

    hyperparameters = search.best_params_

    with open(best_params_path, 'w') as f:
        json.dump(hyperparameters, f)
    print(f"Best parameters saved to {best_params_path}")

    # print("X_train_shape", X_train.shape)
    # print("y_train_shape", y_train.shape)

    return search, best_model, X_train, y_train


def preds_to_demand(preds_all: Union[ndarray, DataFrame], demand_index: int) -> ndarray:
    """
    Convert predictions to a demand array.

    Parameters:
    preds_all (ndarray or DataFrame): The predictions
    demand_index (int): The index of the demand column

    Returns:
    ndarray: Array of demand values
    """
    # Convert preds_all to a numpy array if it's not already
    preds_all_array = preds_all.values if isinstance(preds_all, DataFrame) else preds_all

    # Initialize an empty list to store the new array data
    array_list = []

    # Loop over the observations
    for i in range(preds_all_array.shape[0]):
        if i == 0:
            # For the first observation, take the demand of all 8 entries of the second dimension
            array_list.extend(preds_all_array[i, :, demand_index])
        else:
            # For the rest, take the demand only of the last entry of the second dimension
            array_list.append(preds_all_array[i, -1, demand_index])

    # Convert the list to a numpy array
    return array(array_list)


def inverse_scaled_demand(scaled_demand: ndarray, scaler: StandardScaler) -> ndarray:
    """
    Inverse scale the demand to its original values.

    Parameters:
    scaled_demand (ndarray): The scaled demand values
    scaler (StandardScaler): The scaler object

    Returns:
    ndarray: The original demand values
    """
    # Scale demand back
    scaled_demand_full = np.zeros((len(scaled_demand), len(scaler.feature_names_in_)))
    scaled_demand_full[:, where(scaler.feature_names_in_ == 'demand')[0][0]] = scaled_demand
    inversed_demand_full = scaler.inverse_transform(scaled_demand_full)
    return inversed_demand_full[:, where(scaler.feature_names_in_ == 'demand')[0][0]]


def create_single_sequence(data: DataFrame, lookback: int) -> ndarray:
    """
    Create a single sequence for prediction.

    Parameters:
    data (DataFrame): The input data
    lookback (int): The lookback period

    Returns:
    ndarray: The created sequence
    """

    # Minimum requirement: len(data) >= lookback
    X = []

    for i in range(len(data) - lookback + 1):
        feature = data[i:i + lookback]
        X.append(feature)

    X = array(X)
    return X


def data_to_preds(model: models.Sequential, data_original: DataFrame, scaler: StandardScaler, data_scaled: DataFrame, lookback: int, num_features: int,
                  preds_path: str = None) -> DataFrame:
    """
    Generate predictions using the trained model.

    Parameters:
    model (Sequential): The trained LSTM model
    data_original (DataFrame): The original data
    scaler (StandardScaler): The scaler object
    data_scaled (DataFrame): The scaled data
    lookback (int): The lookback period
    num_features (int): The number of input features
    preds_path (str): Path to save the predictions (optional)

    Returns:
    DataFrame: The predictions
    """
    preds_list = []

    for product_id in data_scaled['product_id'].unique():
        product_data_scaled = data_scaled[data_scaled['product_id'] == product_id]
        product_data_original = data_original[data_scaled['product_id'] == product_id]

        original_length = len(product_data_scaled)

        # Backfill to meet lookback
        if original_length < lookback:
            first_row = product_data_scaled.iloc[0]
            new_rows = DataFrame([first_row] * (lookback - original_length), columns=product_data_scaled.columns)
            product_data_scaled = pd.concat([new_rows, product_data_scaled], ignore_index=True)

        # Duplicate first row for prediction
        X_product_dup = pd.concat([DataFrame([product_data_scaled.iloc[0]]), product_data_scaled])
        X_product_seq = create_single_sequence(X_product_dup, lookback)
        X_product_2D = reshape_3Dto2D(X_product_seq)

        # Predict for product
        pred_product_2D = model.predict(X_product_2D, verbose=0)

        # Drop last prediction as we don't want to predict future
        pred_product_2D = pred_product_2D[:-1, :]

        # Get demand predictions
        demand_index = product_data_scaled.columns.get_loc("demand")
        pred_product_3D = reshape_2Dto3D(pred_product_2D, lookback, num_features)
        pred_demand = preds_to_demand(pred_product_3D, demand_index)

        # Drop backward fill
        if original_length < lookback:
            pred_demand = pred_demand[(lookback - original_length):]

        # Invert scaling back to original
        pred_demand_unscaled = inverse_scaled_demand(pred_demand, scaler)

        # Concatenate predicted demand with product_id, datetime & real demand
        product_preds = DataFrame({'datetime': product_data_original['datetime'],
                                   'product_id': [f"P{num}" for num in product_data_original['product_id']],
                                   'real_demand': product_data_original['demand'],
                                   'demand': pred_demand_unscaled})

        preds_list.append(product_preds)

    preds = pd.concat(preds_list, ignore_index=True)

    # # Remove negative values
    # preds['demand'] = preds['demand'].clip(lower=0)

    if preds_path is not None:
        preds.to_csv(preds_path, index=False)
        print(f"Predictions saved to {preds_path}")

    return preds


def fit_predict_evaluate_lstm(best_model: models.Sequential, lookback: int, num_features: int, data: DataFrame,
                              hyperparameters_path: str) -> models.Sequential:
    """
    Fit, predict, and evaluate the LSTM model.

    Parameters:
    best_model (Sequential): The best LSTM model
    lookback (int): The lookback period
    num_features (int): The number of input features
    data (DataFrame): The input data
    hyperparameters_path (str): Path to the best hyperparameters file

    Returns:
    Sequential: The refitted LSTM model
    """
    # Create new train & test data with all entries (split, drop, scale)
    cutoff_test: Timestamp = to_datetime('2023-01-01')
    test_original: DataFrame = data[data['datetime'] > cutoff_test]
    train_original: DataFrame = data[data['datetime'] <= cutoff_test]
    train_original = train_original.dropna(subset=['demand'])
    test_original = test_original.dropna(subset=['demand'])
    # Keep original data
    train_scaled = train_original.copy()
    test_scaled = test_original.copy()
    train_scaled = train_scaled.drop(columns=['datetime'])
    test_scaled = test_scaled.drop(columns=['datetime'])
    train_scaled, test_scaled, scaler = scale_and_cast_data(train_scaled, test_scaled)

    # Train predictions
    print("Start train predictions")
    data_to_preds(best_model, train_original, scaler, train_scaled, lookback, num_features,
                  f'../models/lstm/lstm_train_preds.csv')

    # Test predictions
    print("Start test predictions")
    data_to_preds(best_model, test_original, scaler, test_scaled, lookback, num_features,
                  f'../models/lstm/lstm_test_preds.csv')

    # Refit model
    all_data_original = pd.concat([train_original, test_original], ignore_index=True)
    all_data_scaled = pd.concat([train_scaled, test_scaled], ignore_index=True)

    X_all, y_all = create_both_sequences(all_data_scaled, lookback)
    X_all_2D = reshape_3Dto2D(X_all)
    y_all_2D = reshape_3Dto2D(y_all)

    with open(hyperparameters_path, 'r') as f:
        best_params = json.load(f)

    filtered_params = {key: best_params[key] for key in ["hidden_size", "num_layers", "learning_rate"]}
    best_model_refit = create_lstm(num_features=num_features, lookback=lookback, **filtered_params)

    with joblib.parallel_backend('threading'):
        best_model_refit.fit(X_all_2D, y_all_2D, epochs=best_params['epochs'], batch_size=best_params['batch_size'])

    best_model_refit.save(f'../models/lstm/lstm_model_refit.keras')

    # all_y predictions
    data_to_preds(best_model_refit, all_data_original, scaler, all_data_scaled, lookback, num_features,
                  f'../models/lstm/lstm_all_y_preds.csv')

    return best_model_refit


def forecasting_lstm(model: models.Sequential, lookback: int, num_features: int, data: DataFrame) -> DataFrame:
    """
    Perform forecasting using the LSTM model.

    Parameters:
    model (Sequential): The trained LSTM model
    lookback (int): The lookback period
    num_features (int): The number of input features
    data (DataFrame): The input data

    Returns:
    DataFrame: The forecasted values
    """
    datetime_months_to_pred: list[Timestamp] = [to_datetime(m) for m in
                                                ['2023-11-01', '2023-12-01', '2024-01-01', '2024-02-01', '2024-03-01',
                                                 '2024-04-01', '2024-05-01', '2024-06-01', '2024-07-01']]

    # Filter the data for the last 8 months before the prediction, keeping only the products that are still sold & imputating the data which is missi    products_still_sold: Series = data[data['datetime'] == to_datetime('2023-10-01')]['product_id']
    products_still_sold: Series = data[data['datetime'] == to_datetime('2023-10-01')]['product_id']
    last_months_before_prediction: DataFrame = data[data['datetime'] >= to_datetime('2023-03-01')]
    last_months_original = last_months_before_prediction[
        last_months_before_prediction['product_id'].isin(products_still_sold)]
    # last_months_original: DataFrame = fill_missing_months(last_months_before_prediction)  # imputated missing months of data so all have [lookback] months

    # Keep original data
    last_months_scaled = last_months_original.copy()

    # Scale numerical & categorical features
    last_months_scaled = last_months_scaled.drop(columns=['datetime'])
    last_months_scaled, _, scaler = scale_and_cast_data(last_months_scaled, None)

    forecasts_list = []
    # Predict for each remaining product
    for product_id in products_still_sold:
        # Get scaled product data based on original product_id
        product_data_scaled = last_months_scaled[last_months_original['product_id'] == product_id]

        # Backfill to meet lookback
        if len(product_data_scaled) < lookback:
            first_row = product_data_scaled.iloc[0]
            new_rows = DataFrame([first_row] * (lookback - len(product_data_scaled)),
                                 columns=product_data_scaled.columns)
            product_data_scaled = pd.concat([new_rows, product_data_scaled], ignore_index=True)

        forecasted_demands = []
        for month in datetime_months_to_pred:
            # Create input sequence
            X_product_seq = create_single_sequence(product_data_scaled, lookback)

            # Reshape to 2D
            X_product_2D = reshape_3Dto2D(X_product_seq)

            # Predict for product
            pred_product_2D = model.predict(X_product_2D, verbose=0)

            # Reshape back to 3D
            pred_product_3D = reshape_2Dto3D(pred_product_2D, lookback, num_features)

            # Get prediction for new month
            new_month_scaled = pred_product_3D[0, -1]

            # Prepare new input for next iteration
            # Extract the last lookback - 1 entries from the dataframe
            last_months = product_data_scaled.iloc[-(lookback - 1):]
            # Convert the ndarray to a DataFrame with the same column names
            new_month_scaled = DataFrame([new_month_scaled], columns=product_data_scaled.columns)
            # Convert back to dataframe with shape (lookback, num_features)
            product_data_scaled = pd.concat([last_months, new_month_scaled], ignore_index=True)

            # Get unscaled predicted demand
            pred_demand_scaled = new_month_scaled["demand"]

            # Invert scaling back to original
            pred_demand_unscaled = inverse_scaled_demand(pred_demand_scaled, scaler)

            # Append forecasted demand
            forecasted_demands.extend(pred_demand_unscaled)

        # Create dataframe for product
        product_preds = DataFrame({'datetime': datetime_months_to_pred,
                                   'product_id': [f"P{product_id}" for _ in range(9)],
                                   'demand': forecasted_demands})

        forecasts_list.append(product_preds)

    # Concatenate forecasts to entire dataframe
    forecasts = pd.concat(forecasts_list, ignore_index=True)

    # # Remove negative values
    # forecasts['demand'] = forecasts['demand'].clip(lower=0)

    forecasts.to_csv(f'../models/lstm/lstm_predictions.csv', index=False)
    print(f"Forecasts saved to ../models/lstm/lstm_predictions.csv")

    return forecasts
