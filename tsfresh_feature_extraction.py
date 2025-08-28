from tsfresh import extract_features, select_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.utilities.dataframe_functions import roll_time_series
from tsfresh.feature_selection.relevance import calculate_relevance_table
from tsfresh import extract_relevant_features
import matplotlib.pyplot as plt
from pandas.tseries.offsets import DateOffset
from preprocessing import *
import pandas as pd
import numpy as np

import warnings

warnings.filterwarnings("ignore")


# Disclaimer: Specifically this script is computationally expensive and may take a long time to run (> 1 hour).

# Loads and preprocesses demand data, applies rolling windows for feature extraction,
# selects relevant features, and handles missing initial data by filling with remaining values.
# Finally, it combines all processed data into a single dataframe and saves it to a compressed CSV file.

def main():
    # Step 1: Load and preprocess the data
    data = load_internal_indicators(False, False)  # Load the dataset
    data = data[['demand', 'datetime', 'product_id']]  # Select relevant columns
    data = data.sort_values('datetime')  # Sort data by datetime
    data = data.dropna(subset=['demand'])  # Drop rows with missing demand values

    # Step 2: Apply rolling windows of 6 months for feature extraction
    rolling_window_size = 5  # Define the rolling window size
    rolled_data = roll_time_series(data,
                                   column_id="product_id",
                                   column_sort="datetime",
                                   max_timeshift=rolling_window_size,  # Set max timeshift to 5 (0 to 5)
                                   min_timeshift=rolling_window_size)  # Ensure at least 6-month windows
    rolled_data.drop(columns=['product_id'], inplace=True)  # Drop the 'product_id' column

    # Step 3: Extract features using tsfresh
    extraction_settings = EfficientFCParameters()  # Define feature extraction settings
    all_features = extract_features(rolled_data,
                                    column_id='id',
                                    column_sort='datetime',
                                    default_fc_parameters=extraction_settings,
                                    impute_function=impute)  # Extract features
    all_features = impute(all_features)  # Impute missing values

    # Step 4: Extract the 'demand' column as a series with the 'product_id' and 'datetime' indices
    y = data.set_index(['product_id', 'datetime'])['demand']  # Set multi-index on 'product_id' and 'datetime'
    common_indices = all_features.index.intersection(y.index)  # Find common indices
    all_features = all_features.loc[common_indices]  # Filter features to common indices
    y = y.loc[common_indices]  # Filter target to common indices

    # Step 5: Perform feature selection using tsfresh
    important_features = select_features(all_features, y, fdr_level=0.05, ml_task='regression')  # Select relevant features
    important_features_list = important_features.columns.tolist()  # Store important features list

    # Step 6: Merge selected features back to the main data frame
    data = pd.concat([important_features, y], axis=1)  # Merge features with target
    data.reset_index(inplace=True)  # Reset index to turn MultiIndex into columns
    data.rename(columns={'level_0': 'product_id', 'level_1': 'datetime'}, inplace=True)  # Rename columns
    data["datetime"] = pd.to_datetime(data['datetime']).dt.to_period('M').dt.to_timestamp()  # Convert datetime to timestamp
    column_types = {col: data[col].dtype for col in data.columns}  # Get column types
    data = data.astype({col: 'float32' for col, dtype in column_types.items() if dtype == 'float64'})  # Change dtype to float32

    # Save the intermediate data for later merging with other dataframes
    intermediate_data = data.copy()

    # Step 7: Handle missing initial 6 months by filling with remaining values
    results = {}  # Initialize a dictionary to store results

    for i in range(rolling_window_size - 1, 0, -1):  # Iterate from rolling_window_size-1 to 1
        # Load and preprocess data again
        data = load_internal_indicators(False, False)
        data = data[['demand', 'datetime', 'product_id']]
        data = data.sort_values('datetime')
        data = data.dropna(subset=['demand'])

        first_elements = data.groupby('product_id').head(i + 1)  # Select the first i+1 elements per product
        rolled_data = roll_time_series(first_elements,
                                       column_id="product_id",
                                       column_sort="datetime",
                                       max_timeshift=i,
                                       min_timeshift=i)  # Apply rolling windows
        rolled_data.drop(columns=['product_id'], inplace=True)  # Drop 'product_id' column

        # Step 3: Extract features using tsfresh
        new_data_features = extract_features(rolled_data,
                                             column_id='id',
                                             column_sort='datetime',
                                             default_fc_parameters=extraction_settings,
                                             impute_function=impute)  # Extract features
        new_data_features = impute(new_data_features)  # Impute missing values
        new_data_features = new_data_features[important_features_list]  # Filter to important features

        # Step 4: Extract the 'demand' column as a series with the 'product_id' and 'datetime' indices
        y = first_elements.set_index(['product_id', 'datetime'])['demand']  # Set multi-index on 'product_id' and 'datetime'
        common_indices = new_data_features.index.intersection(y.index)  # Find common indices
        new_data_features = new_data_features.loc[common_indices]  # Filter features to common indices
        y = y.loc[common_indices]  # Filter target to common indices

        # Step 5: Merge selected features back to the main data frame
        data = pd.concat([new_data_features, y], axis=1)  # Merge features with target
        data.reset_index(inplace=True)  # Reset index to turn MultiIndex into columns
        data.rename(columns={'level_0': 'product_id', 'level_1': 'datetime'}, inplace=True)  # Rename columns
        data["datetime"] = pd.to_datetime(data['datetime']).dt.to_period('M').dt.to_timestamp()  # Convert datetime to timestamp
        column_types = {col: data[col].dtype for col in data.columns}  # Get column types
        data = data.astype({col: 'float32' for col, dtype in column_types.items() if dtype == 'float64'})  # Change dtype to float32

        # Step 6: Store the processed data in the results dictionary
        results[f'window_{i}'] = data

        # Step 7: Duplicate the data by backshift (not done for the products introduced in January 2023)
        if i == 1:
            duplicated_data = data.copy()  # Duplicate the data
            duplicated_data['datetime'] = duplicated_data['datetime'] - DateOffset(months=1)
            # If the product is first introduced in January 2023, backfill is not applied to avoid information leakage
            filtered_data = duplicated_data[duplicated_data['datetime'] != pd.Timestamp(2023, 1, 1)]
            # Only add to results if there are remaining rows after filtering
            if not filtered_data.empty:
                results[f'window_{i - 1}'] = filtered_data  # Store the filtered data in the results dictionary

    # Step 8: Combine all dataframes into a single dataframe
    dataframe_list = []  # Initialize a list to collect dataframes
    for key, df in results.items():  # Iterate through results dictionary
        dataframe_list.append(df)  # Add each dataframe to the list

    dataframe_list.append(intermediate_data)  # Add intermediate data to the list

    combined_dataframe = pd.concat(dataframe_list, ignore_index=True)  # Concatenate all dataframes
    combined_dataframe.sort_values(['product_id', 'datetime'], inplace=True)  # Sort combined dataframe
    combined_dataframe.reset_index(drop=True, inplace=True)  # Reset index

    # Step 9: Save the final dataframe to a compressed CSV file
    combined_dataframe.to_csv('data/extracted_tsfresh_features_complete.csv.gz', index=False, compression='gzip')  # Save to CSV


if __name__ == "__main__":
    main()  # Execute main function
