import itertools
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from sklearn.metrics import mean_squared_error
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from preprocessing import *

warnings.filterwarnings("ignore")


# Define SMAPE function to calculate the Symmetric Mean Absolute Percentage Error
def smape(y_true, y_pred):
    abs_diff = np.abs(y_pred - y_true)
    sum_fc_act = np.abs(y_pred) + np.abs(y_true)
    smape = np.sum(abs_diff) / np.sum(sum_fc_act) * 100
    return smape


# Function to aggregate data by datetime
def aggregate_data(data):
    data['datetime'] = pd.to_datetime(data['datetime'])
    aggregated_data = data.groupby('datetime').sum().reset_index()
    return aggregated_data


# Function to train the SARIMA model
def train_sarima(data, p, d, q, P, D, Q, m):
    try:
        model = SARIMAX(data['demand'], order=(p, d, q), seasonal_order=(P, D, Q, m))
        model_fit = model.fit(disp=False)
        return model_fit
    except (np.linalg.LinAlgError, ValueError) as e:
        print(f"Error: {e}")
        # Return a model that predicts all zeros if an error occurs
        return None


# Function for expanding window validation
def expanding_window_validation(data, start_date, initial_train_end, step_size, forecast_steps):
    # Define parameter ranges
    p_values = range(0, 2)
    d_values = range(0, 2)
    q_values = range(0, 2)
    P_values = range(0, 2)
    D_values = range(0, 2)
    Q_values = range(0, 2)
    m_values = [12]
    parameters = list(itertools.product(p_values, d_values, q_values, P_values, D_values, Q_values, m_values))

    best_overall_smape = float("inf")
    best_overall_params = None

    # Iterate over parameter combinations
    for param in parameters:
        current_train_end = initial_train_end
        total_smape = 0

        # Perform cross-validation
        for _ in range(4):
            train = data[(data['datetime'] >= start_date) & (data['datetime'] <= current_train_end)]
            test_start = current_train_end + pd.DateOffset(months=1)
            test_end = test_start + pd.DateOffset(months=forecast_steps - 1)
            test = data[(data['datetime'] >= test_start) & (data['datetime'] <= test_end)]

            if len(test) < forecast_steps:
                break

            sarima_model = train_sarima(train, *param)
            if sarima_model is None:
                forecast = np.zeros(forecast_steps)
            else:
                forecast = sarima_model.get_forecast(steps=forecast_steps).predicted_mean
            smape_score = smape(test['demand'], forecast)
            total_smape += smape_score

            current_train_end += step_size

        average_smape = total_smape / 4
        if average_smape < best_overall_smape:
            best_overall_smape = average_smape
            best_overall_params = param

    return best_overall_params, best_overall_smape


# Function to train SARIMA model for individual products and forecast demand
def train_individual_sarima(data, params, forecast_steps=9):
    # Create the output DataFrame with the extended date range
    predictions_df = pd.DataFrame(index=pd.date_range(start=data.index[0], periods=len(data) + forecast_steps, freq='MS'), columns=data.columns)

    for column in data.columns:
        try:
            model = SARIMAX(data[column], order=(params[0], params[1], params[2]), seasonal_order=(params[3], params[4], params[5], params[6]))
            model_fit = model.fit(disp=False)
            train_preds = model_fit.fittedvalues
            test_preds = model_fit.forecast(steps=forecast_steps)

            # Combine train and test predictions
            combined_preds = pd.concat([train_preds, test_preds], axis=0)

            # Ensure the combined_preds matches the length of the prediction DataFrame
            combined_preds = combined_preds.reindex(predictions_df.index)

            # Add combined predictions to the predictions DataFrame
            predictions_df[column] = combined_preds
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"0 is automatically predicted for product {column}: {e}")
            predictions_df[column] = 0  # Set predictions to 0 if model fitting fails

    # Reset index to get 'datetime' as a column
    predictions_df = predictions_df.reset_index()
    predictions_df = predictions_df.rename(columns={'index': 'datetime'})

    # Melt the DataFrame to get the desired format
    melted_df = predictions_df.melt(id_vars=['datetime'], var_name='product_id', value_name='pred_demand')

    return melted_df


def main():
    # Load the data
    data = load_internal_indicators(False, False)
    cluster = load_demand_pattern_classification()

    # Filter necessary columns and map demand clusters
    data = data[["datetime", "product_id", "demand"]]
    data['demand_cluster'] = data['product_id'].map(cluster['demand_cluster'])

    # Initialize global dataframes to store results
    train_data_complete = pd.DataFrame()
    test_data_complete = pd.DataFrame()
    train_full_data_complete = pd.DataFrame()
    filtered_predicted_data_complete = pd.DataFrame()
    rmse_per_product_complete = pd.DataFrame()

    # Iterate through unique values in demand_cluster
    unique_clusters = data['demand_cluster'].unique()
    for cluster_value in unique_clusters:
        data_cluster = data[data['demand_cluster'] == cluster_value]
        data_cluster = data_cluster.drop(columns=['demand_cluster'])

        aggregated_data = aggregate_data(data_cluster)
        aggregated_data.drop(columns=["product_id"], inplace=True)

        start_date = pd.to_datetime('2018-09-01')
        initial_train_end = pd.to_datetime('2021-07-01')
        step_size = pd.DateOffset(months=3)
        forecast_steps = 9

        best_params, best_smape = expanding_window_validation(aggregated_data, start_date, initial_train_end, step_size, forecast_steps)
        # Save the best parameters as JSON
        best_params_dict = {
            'p': best_params[0],
            'd': best_params[1],
            'q': best_params[2],
            'P': best_params[3],
            'D': best_params[4],
            'Q': best_params[5],
            'm': best_params[6]
        }
        with open(f'models/individual_sarima/individual_sarima_hyperparameters_{cluster_value}.json', 'w') as f:
            json.dump(best_params_dict, f)

        print(f"Best parameters for {cluster_value}: {best_params}")
        print(f"Best SMAPE for {cluster_value}: {best_smape}")

        pivoted_data = data_cluster.pivot(index='datetime', columns='product_id', values='demand').fillna(0)

        # Define the test set period
        test_start = pd.to_datetime('2023-02-01')
        test_end = pd.to_datetime('2023-10-01')

        # Split the data into training and test sets
        train_data = pivoted_data[pivoted_data.index < test_start]
        test_data = pivoted_data[(pivoted_data.index >= test_start) & (pivoted_data.index <= test_end)]

        predicted_df = train_individual_sarima(train_data, best_params)

        merged_df = pd.merge(data_cluster, predicted_df, on=['datetime', 'product_id'], how='left')

        # Split the data into training and test sets
        train_data = merged_df[merged_df['datetime'] < test_start]
        test_data = merged_df[(merged_df['datetime'] >= test_start) & (merged_df['datetime'] <= test_end)]

        # Aggregate results into global dataframes
        train_data_complete = pd.concat([train_data_complete, train_data], ignore_index=True)
        test_data_complete = pd.concat([test_data_complete, test_data], ignore_index=True)

        # Forecast for nine months
        forecast = train_individual_sarima(pivoted_data, best_params, forecast_steps=9)

        # Define the test set period
        training_end = pd.to_datetime('2023-10-01')

        # Split the data into training and test sets
        train_full_data = forecast[forecast['datetime'] <= training_end]
        predicted_data = forecast[forecast['datetime'] > training_end]

        merged_trained_df = pd.merge(data_cluster, train_full_data, on=['datetime', 'product_id'], how='left')

        # Find unique products in merged_df that have a timestamp in '2023-10-01'
        unique_products = merged_trained_df[merged_trained_df['datetime'] == training_end]['product_id'].unique()

        # Filter predicted_data to include only products in the unique_products list
        filtered_predicted_data = predicted_data[predicted_data['product_id'].isin(unique_products)]

        # Aggregate forecast results into global dataframes
        train_full_data_complete = pd.concat([train_full_data_complete, merged_trained_df], ignore_index=True)
        filtered_predicted_data_complete = pd.concat([filtered_predicted_data_complete, filtered_predicted_data], ignore_index=True)

    # Get the minimum datetime for each product in train_full_data_complete dataset and replace the pred_demand at the min datetime for each product with the pred_demand value in the next month using backfill. If no value is found in the next month, the value remains the same as the min datetime.
    min_datetimes = train_full_data_complete.groupby('product_id')['datetime'].min().reset_index()
    for index, row in min_datetimes.iterrows():
        product_id = row['product_id']
        min_datetime = row['datetime']
        next_month = min_datetime + pd.DateOffset(months=1)
        next_month_value = \
        train_full_data_complete[(train_full_data_complete['product_id'] == product_id) & (train_full_data_complete['datetime'] == next_month)]['pred_demand']
        if next_month_value.empty:
            next_month_value = \
            train_full_data_complete[(train_full_data_complete['product_id'] == product_id) & (train_full_data_complete['datetime'] == min_datetime)][
                'pred_demand']
        train_full_data_complete.loc[
            (train_full_data_complete['product_id'] == product_id) & (train_full_data_complete['datetime'] == min_datetime), 'pred_demand'] = \
        next_month_value.values[0]

    # Get the minimum datetime for each product in train_data_complete dataset and replace the pred_demand at the min datetime for each product with the pred_demand value in the next month using backfill. If no value is found in the next month, the value remains the same as the min datetime.
    min_datetimes = train_data_complete.groupby('product_id')['datetime'].min().reset_index()
    for index, row in min_datetimes.iterrows():
        product_id = row['product_id']
        min_datetime = row['datetime']
        next_month = min_datetime + pd.DateOffset(months=1)
        next_month_value = train_data_complete[(train_data_complete['product_id'] == product_id) & (train_data_complete['datetime'] == next_month)][
            'pred_demand']
        if next_month_value.empty:
            next_month_value = train_data_complete[(train_data_complete['product_id'] == product_id) & (train_data_complete['datetime'] == min_datetime)][
                'pred_demand']
        train_data_complete.loc[(train_data_complete['product_id'] == product_id) & (train_data_complete['datetime'] == min_datetime), 'pred_demand'] = \
        next_month_value.values[0]

    # Aggregate demand values by datetime (sum)
    y_train = train_data_complete.groupby('datetime').sum().reset_index()
    y_train.set_index('datetime', inplace=True)
    # Drop the row with the minimum datetime
    # min_datetime = y_train.index.min()
    # y_train = y_train[y_train.index != min_datetime]

    y_preds = test_data_complete.groupby('datetime').sum().reset_index()
    y_preds.set_index('datetime', inplace=True)

    y_all = train_full_data_complete.groupby('datetime').sum().reset_index()
    y_all.set_index('datetime', inplace=True)
    y_all2 = y_all.copy()
    # Drop the row with the minimum datetime
    # min_datetime = y_all2.index.min()
    # y_all2 = y_all2[y_all2.index != min_datetime]

    y_all_preds = filtered_predicted_data_complete.groupby('datetime').sum().reset_index()
    y_all_preds.set_index('datetime', inplace=True)

    # Plot the actual, training predictions, and test predictions
    plt.figure(figsize=(14, 7))
    plt.plot(y_all.index, y_all["demand"], label='Actual')
    plt.plot(y_train.index, y_train["pred_demand"], label='Training Predictions')
    plt.plot(y_preds.index, y_preds["pred_demand"], label='Test Predictions')
    plt.legend()
    plt.xlabel('Datetime')
    plt.ylabel('Demand')
    plt.title('Actual vs Training and Test Predictions')
    plt.savefig('models/individual_sarima/sarima_train_test_preds.png')
    plt.show()
    plt.close()

    # Plot aggregated demand of y_preds, predictions and y_all against datetime
    plt.figure(figsize=(14, 7))
    plt.plot(y_all.index, y_all["demand"], label='Actual')
    plt.plot(y_all2["pred_demand"], label='Training Predictions')
    plt.plot(y_all_preds.index, y_all_preds["pred_demand"], label='Forecast')
    plt.legend()
    plt.xlabel('Datetime')
    plt.ylabel('Demand')
    plt.title('Actual vs Training Predictions and Forecast')
    plt.savefig('models/individual_sarima/sarima_forecast.png')
    plt.show()
    plt.close()

    # Save the results to CSV and rename columns for compatibility with the ensemble model
    train_data_complete.rename(columns={'demand': 'real_demand', 'pred_demand': 'demand'}, inplace=True)
    train_data_complete.to_csv('models/individual_sarima/individual_sarima_train_preds.csv', index=False)

    test_data_complete.rename(columns={'demand': 'real_demand', 'pred_demand': 'demand'}, inplace=True)
    test_data_complete.to_csv('models/individual_sarima/individual_sarima_test_preds.csv', index=False)

    train_full_data_complete.drop(columns='demand', inplace=True)
    train_full_data_complete.rename(columns={'pred_demand': 'demand'}, inplace=True)
    train_full_data_complete.to_csv('models/individual_sarima/individual_sarima_all_y_preds.csv', index=False)

    filtered_predicted_data_complete.rename(columns={'pred_demand': 'demand'}, inplace=True)
    filtered_predicted_data_complete.to_csv('models/individual_sarima/individual_sarima_predictions.csv', index=False)
    rmse_per_product_complete.to_csv('models/individual_sarima/rmse_per_product_id.csv', index=False)


if __name__ == "__main__":
    main()
