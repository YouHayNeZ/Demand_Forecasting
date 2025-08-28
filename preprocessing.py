# Preprocessing of the data

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json
import warnings

warnings.filterwarnings("ignore")


# loads internal demand data from different CSV files based on the provided boolean parameters demand_shifting and extended.
# It processes the data by converting date columns to a standard format and dropping unnecessary columns.
def load_internal_indicators(demand_shifting=True, extended=True):
    if (demand_shifting and extended) or (demand_shifting and not extended):
        internal_data = pd.read_csv('data/demand_data_shifted.csv')
    elif (not demand_shifting) and extended:
        internal_data = pd.read_csv('data/internal_demand_extended.csv')
    else:
        internal_data = pd.read_csv('data/demand_data_IFX.csv')
        # Use datetime column for further processing
        internal_data['datetime'] = pd.to_datetime(internal_data['reporting_month_start']).dt.to_period('M').dt.to_timestamp()
        # Drop reporting_month_end and reporting_month_start
        internal_data.drop(columns=['reporting_month_end', 'reporting_month_start'], inplace=True)

    return internal_data


# oads and processes TSFRESH features from a CSV file, with different handling based on whether the demand_shifted flag is set.
def load_tsfresh_features(demand_shifted=True):
    if demand_shifted:
        tsfresh = pd.read_csv('data/tsfresh_data_shifted.csv.gz', compression='gzip')
    else:
        tsfresh = pd.read_csv('data/extracted_tsfresh_features_imputed.csv.gz', compression='gzip')
        tsfresh['datetime'] = pd.to_datetime(tsfresh['datetime']).dt.to_period('M').dt.to_timestamp()
        tsfresh.drop(columns=['demand'], inplace=True)
    return tsfresh

# loads a CSV file containing product demand cluster information, sets the product_id column as the index,
# and returns the resulting DataFrame.
def load_demand_pattern_classification():
    product_cluster = pd.read_csv("data/product_demand_cluster.csv")
    product_cluster.set_index('product_id', inplace=True)
    return product_cluster


# merges internal datasets with TSFRESH features and adds a demand cluster classification.
def merge_internal_datasets(internal_data, tsfresh, product_cluster):
    internal_data['datetime'] = pd.to_datetime(internal_data['datetime']).dt.to_period('M').dt.to_timestamp()
    tsfresh['datetime'] = pd.to_datetime(tsfresh['datetime']).dt.to_period('M').dt.to_timestamp()
    data = pd.merge(internal_data, tsfresh, on=['product_id', 'datetime'], how='outer')
    data['demand_cluster'] = data['product_id'].map(product_cluster['demand_cluster'])
    return data


# Encode dates to get dummies
def encode_dates(data):
    # Extract the year and month from the 'datetime' column
    data['datetime'] = pd.to_datetime(data['datetime'])
    data['year'] = data['datetime'].dt.year
    data['month'] = data['datetime'].dt.month

    return data


# Encode categorical variables to get dummies and impute missing values for prices
def encode_and_impute(data, encoding=True):
    if encoding:
        dates = data['datetime']
        product_id = data['product_id']

        # Drop 'datetime' and 'product_id' columns as parameters
        data.drop(['datetime', 'product_id'], axis=1, inplace=True)

        # Get dummies for all categorical variables
        data = pd.get_dummies(data, columns=[col for col in data.columns if data[col].dtype == 'object'])

        # Get dummies for all indicator variables
        data = pd.get_dummies(data, columns=[col for col in data.columns if 'indicator' in col])
        data = pd.get_dummies(data, columns=['year'])
        data = pd.get_dummies(data, columns=['month'])

        data = pd.concat([product_id, dates, data], axis=1)

    # Impute missing values for prices through inter- and extrapolation
    pricing_columns = ['asp_max', 'asp_min', 'asp_qty_weighted', 'asp_qty_weighted_12ma']
    for col in pricing_columns:
        data[col] = data.groupby('product_id')[col].transform(lambda x: x.interpolate())
        data[col] = data.groupby('product_id')[col].ffill()
        data[col] = data.groupby('product_id')[col].bfill()
        data[f'{col}_nan_indicator'] = data[col].isnull().astype(int)
        data[col] = data[col].fillna(0)

    # Impute rest of missing values (only tsfresh features) across all columns with forward filling
    data = data.sort_values(['datetime', 'product_id'])
    data = data.ffill()

    return data

# rocesses and cleans various external economic and financial datasets, transforming them into a
# consistent format for further analysis. It reads data from CSV files, performs necessary transformations,
# and returns a list of cleaned DataFrames.
def clean_optional_external_variables():
    ### Chinese GDP QoQ growth rate
    # Retrieved from https://ycharts.com/indicators/china_real_gdp_growth_quarterly
    # Bringing the Chinese GDP growth rates in the right format and table
    china = pd.read_csv('external_data/china_gdp_QoQ_growth_rate.csv')
    china['Date'] = pd.to_datetime(china['Date'])
    china['Value'] = china['Value'].str.replace('%', '').astype(float) / 100
    china = china.iloc[::-1].reset_index(drop=True).drop(columns="Unnamed: 0")
    # Calculate monthly growth rates using exponential interpolation
    china['monthly_growth'] = (1 + china['Value']).pow(1 / 3) - 1
    # Initialize a list to hold DataFrames for each month
    monthly_frames = []
    # Populate the list with DataFrames for each month
    for index, row in china.iterrows():
        start_date = row['Date']
        for i in range(3):
            month_date = start_date + pd.DateOffset(months=i)
            monthly_frames.append(pd.DataFrame({'month': [month_date], 'monthly_growth': [row['monthly_growth']]}))
    # Concatenate all monthly DataFrames into a single DataFrame
    china_GDP_growth_rate = pd.concat(monthly_frames, ignore_index=True)
    # Rename the 'month' column to 'reporting_month_start' and change the dates and names accordingly
    china_GDP_growth_rate.rename(columns={'monthly_growth': 'chinese_GDP_growth_rate'}, inplace=True)
    china_GDP_growth_rate['month'] = pd.to_datetime(china_GDP_growth_rate['month'])
    china_GDP_growth_rate['date'] = china_GDP_growth_rate['month'].dt.to_period('M').dt.to_timestamp()
    china_GDP_growth_rate['date'] = pd.to_datetime(china_GDP_growth_rate['date'], utc=True)
    china_GDP_growth_rate.rename(columns={'date': 'reporting_month_start'}, inplace=True)
    china_GDP_growth_rate.drop(columns="month", inplace=True)

    ### NASDAQ OMX Global Automobile Index
    # Downloaded as a csv file from https://finance.yahoo.com/quote/%5EQAUTO/history/ 
    # Bringing the file in the right format and table
    automative_data = pd.read_csv('external_data/nasdaq_omx_automative_data.csv')
    automative_data.drop(["Unnamed: 0", "High", "Low", "Net Change"], inplace=True, axis=1)
    automative_data = automative_data.iloc[::-1].reset_index(drop=True)
    automative_data['Trade Date'] = pd.to_datetime(automative_data['Trade Date'])
    automative_data['reporting_month_start'] = automative_data['Trade Date'].dt.to_period('M').dt.to_timestamp()
    automative_data['reporting_month_start'] = pd.to_datetime(automative_data['Trade Date'], utc=True)
    automative_data.drop("Trade Date", inplace=True, axis=1)
    automative_data.rename(columns={'Index Value': 'index_value_QAUTO'}, inplace=True)
    # Taking the rows representing the first day of each month
    automative_data = automative_data[automative_data["reporting_month_start"].dt.day == 1].reset_index(drop=True)

    ### DAX Performance-Index
    # Downloaded as a csv file from https://finance.yahoo.com/quote/%5EGDAXI/history/
    dax_data = pd.read_csv('external_data/^GDAXI.csv')
    dax_data.drop(axis=0, index=108, inplace=True)
    dax_data = dax_data[["Date", "Close"]]
    dax_data['Date'] = pd.to_datetime(dax_data['Date'], utc=True)
    dax_data.rename(columns={'Close': 'index_value_DAX'}, inplace=True)
    dax_data.rename(columns={'Date': 'reporting_month_start'}, inplace=True)

    ### PHLX Semiconductor Sector Index
    # Downloaded as a csv file from https://finance.yahoo.com/quote/%5ESOX/history
    semiconductor_index = pd.read_csv('external_data/^philadelphia_semiconductor_index.csv')
    semiconductor_index = semiconductor_index[["Date", "Close"]]
    semiconductor_index['Date'] = pd.to_datetime(semiconductor_index['Date'], utc=True)
    semiconductor_index.rename(columns={'Close': 'index_value_SOX'}, inplace=True)
    semiconductor_index.rename(columns={'Date': 'reporting_month_start'}, inplace=True)
    semiconductor_index = semiconductor_index[:-1]

    ### Business confidence indicators from USA, Germany, G20, and China
    # Downloaded as a csv file from https://data-explorer.oecd.org/vis?lc=en&fs[0]=Topic%2C1%7CEconomy%23ECO%23%7CLeading%20indicators%23ECO_LEA%23&pg=0&fc=Topic&bp=true&snb=1&vw=ov&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_CLI&df[ag]=OECD.SDD.STES&df[vs]=4.1&pd=2014-01%2C2024-05&dq=G20%2BUSA%2BCHN%2BDEU.M.BCICP...AA...H&ly[rw]=TIME_PERIOD&ly[cl]=REF_AREA&to[TIME_PERIOD]=false
    bc_indicators = pd.read_csv("external_data/business_confidence_indicators.csv")
    bc_indicators = bc_indicators[['REF_AREA', 'TIME_PERIOD', 'OBS_VALUE']]
    bc_indicators["OBS_VALUE"] = bc_indicators["OBS_VALUE"].astype('float32')
    bc_indicators['reporting_month_start'] = pd.to_datetime(bc_indicators['TIME_PERIOD'], utc=True)
    bc_indicators = bc_indicators.drop(columns=['TIME_PERIOD'])
    grouped_data = bc_indicators.groupby('REF_AREA')

    # Create a list to store data tables
    business_confidence_tables = []

    for ref_area in grouped_data.groups.keys():
        data_table = grouped_data.get_group(ref_area).copy()
        data_table.rename(columns={'OBS_VALUE': f'{ref_area}_business_confidence'}, inplace=True)
        data_table.reset_index(drop=True, inplace=True)
        data_table.drop(columns=['REF_AREA'], inplace=True)
        business_confidence_tables.append(data_table)

    ### Shanghai Stock Exchange (SSE) Index
    # Downloaded as a csv file from https://finance.yahoo.com/quote/000001.SS/history?period1=1432598400&period2=1716707294&frequency=1mo
    shanghai_stock_exchange_index = pd.read_csv("external_data/shanghai_stock_exchange_index.csv")
    shanghai_stock_exchange_index = shanghai_stock_exchange_index[["Date", "Close"]]
    shanghai_stock_exchange_index['Date'] = pd.to_datetime(shanghai_stock_exchange_index['Date'], utc=True)
    shanghai_stock_exchange_index.rename(columns={'Close': 'index_value_SSE'}, inplace=True)
    shanghai_stock_exchange_index.rename(columns={'Date': 'reporting_month_start'}, inplace=True)
    shanghai_stock_exchange_index = shanghai_stock_exchange_index[:-1]

    # Combine all tables into one list
    all_tables = [china_GDP_growth_rate, automative_data, dax_data, semiconductor_index, shanghai_stock_exchange_index]
    all_tables.extend(business_confidence_tables)

    return all_tables


# Merge external dataframes
def merge_external_dataframes(external_data, other_dataframes):
    merged_dataframe = external_data
    for dataframe in other_dataframes:
        merged_dataframe = pd.merge(merged_dataframe, dataframe, on='reporting_month_start', how='outer')
    return merged_dataframe


# Load external indicators and lag them by 1-12 months
def load_and_lag_external_indicators(num_lags=12, lagging=True):
    external_data: pd.DataFrame = pd.read_csv('data/external_indicators_IFX.csv')
    external_data['reporting_month_start'] = pd.to_datetime(external_data['reporting_month_start'])

    # Combine external dataframes
    dataframes = clean_optional_external_variables()
    external_data = merge_external_dataframes(external_data, dataframes)

    # Use datetime column for further processing
    external_data['datetime'] = pd.to_datetime(external_data['reporting_month_start']).dt.to_period('M').dt.to_timestamp()
    external_data.drop(columns=['reporting_month_start'], inplace=True)

    # Drop highly correlated columns
    # external_data.drop(columns = ['us_manufacturing_yoy', 'inventories_computers_and_electronic_products_yoy'], inplace = True)

    external_data = external_data.sort_values('datetime')
    external_data = external_data.reset_index(drop=True)

    # Interpolate missing values using the mean of the previous and next values
    external_data.interpolate(method='linear', inplace=True)

    if lagging:
        for col in external_data.columns:
            if col not in ['datetime']:
                for i in range(1, num_lags + 1):
                    external_data[f'{col}_lag_{i}'] = external_data[col].shift(i)
    return external_data


# Merge internal and external data sets
def merge_internal_external(internal_data, external_data):
    data = pd.merge(internal_data, external_data, on='datetime', how='left')
    return data


# Scale numerical variables in dataset
def scale_data(X_train, X_val, X_test, X_forecast):
    numerical_features = X_train.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    if X_val is not None:
        X_val[numerical_features] = scaler.transform(X_val[numerical_features])
    X_test[numerical_features] = scaler.transform(X_test[numerical_features])
    X_forecast[numerical_features] = scaler.transform(X_forecast[numerical_features])

    if X_val is not None:
        return X_train, X_val, X_test, X_forecast
    else:
        return X_train, X_test, X_forecast

# preprocesses internal and external datasets, merges them, and optionally performs feature selection.
# It then splits the data into training, testing, and optionally validation sets, scales the features,
# and prepares the data for forecasting
def create_pipeline(demand_shifted=True, extended=True, num_lags=12, validation=False, feature_selection=True, selection_rounds=3):
    # Preprocessing
    data = load_internal_indicators(demand_shifted, extended)
    external_data = load_and_lag_external_indicators(num_lags)
    tsfresh = load_tsfresh_features(demand_shifted)
    product_cluster = load_demand_pattern_classification()
    data = merge_internal_datasets(data, tsfresh, product_cluster)
    data = encode_dates(data)
    data = encode_and_impute(data)
    data = merge_internal_external(data, external_data)

    if feature_selection:
        if selection_rounds == 1:
            # 1st iteration
            with open('feature_selection/1st_iteration/features_same_top_30.json', 'r') as f:
                selected_features_1st_iteration = json.load(f)
            selected_features_1st_iteration = list(selected_features_1st_iteration)
            data = data[['datetime', 'product_id'] + selected_features_1st_iteration + ['demand']]
        elif selection_rounds == 2:
            # 2nd iteration
            with open('feature_selection/2nd_iteration/features_same_top_60.json', 'r') as f:
                selected_features_2nd_iteration = json.load(f)
            selected_features_2nd_iteration = list(selected_features_2nd_iteration)
            data = data[['datetime', 'product_id'] + selected_features_2nd_iteration + ['demand']]
        elif selection_rounds == 3:
            # 3rd iteration
            with open('feature_selection/3rd_iteration/features_same_top_60.json', 'r') as f:
                selected_features_3rd_iteration = json.load(f)
            selected_features_3rd_iteration = list(selected_features_3rd_iteration)
            data = data[['datetime', 'product_id'] + selected_features_3rd_iteration + ['demand']]

    if demand_shifted:
        # Order data by datetime
        data = data.sort_values('datetime')

        # Cut off last 9 months of data (everything after 2023-01-01)
        cutoff_forecast = pd.to_datetime('2023-01-01')
        forecast = data[data['datetime'] > cutoff_forecast]
        data = data[data['datetime'] <= cutoff_forecast]

        # Drop product_ids that are not sold anymore (no timestamp for 2023-10-01 in forecast)
        product_ids_still_sold = forecast[forecast['datetime'] == pd.to_datetime('2023-10-01')]['product_id']
        forecast = forecast[forecast['product_id'].isin(product_ids_still_sold)]

        # Cut off last 9 months of data again (everything after 2022-04-01)
        cutoff_test = pd.to_datetime('2022-04-01')
        test = data[data['datetime'] > cutoff_test]
        train = data[data['datetime'] <= cutoff_test]

        # Drop rows with missing values in 'demand' column from train and test
        train = train.dropna(subset=['demand'])
        test = test.dropna(subset=['demand'])

        if validation:
            # Cut off last 3 months of data for validation (everything after 2022-01-01)
            cutoff_test = pd.to_datetime('2022-01-01')
            val = train[train['datetime'] > cutoff_test]
            train = train[train['datetime'] <= cutoff_test]

        # Define the features and target variable
        target = 'demand'
        dropped_columns = ['demand']
        features = [col for col in train.columns if col not in dropped_columns]

        # Split features and target
        X_train, y_train = train[features], train[target]
        X_test, y_test = test[features], test[target]
        X_forecast = forecast[features]

        if validation:
            X_val, y_val = val[features], val[target]

        # Save 'datetime' column for plotting
        if validation:
            datetime_train = train['datetime']
            datetime_val = val['datetime']
            datetime_train = pd.concat([datetime_train, datetime_val])
        else:
            datetime_train = train['datetime']
        datetime_test = test['datetime']
        datetime_forecast = X_forecast['datetime']

        # Add 9 months to 'datetime' column
        datetime_forecast = datetime_forecast + pd.DateOffset(months=9)
        datetime_test = datetime_test + pd.DateOffset(months=9)
        datetime_train = datetime_train + pd.DateOffset(months=9)

        # Save 'product_id' column for plotting
        if validation:
            product_id_train = train['product_id']
            product_id_val = val['product_id']
            product_id_train = pd.concat([product_id_train, product_id_val])
        else:
            product_id_train = train['product_id']
        product_id_test = test['product_id']
        product_id_forecast = X_forecast['product_id']

        # Concatenate datetimes
        datetimes = pd.concat([datetime_train, datetime_test])

        # Concatenate product_ids
        product_ids = pd.concat([product_id_train, product_id_test])

        # Drop 'datetime' column
        X_train = X_train.drop(columns=['datetime'])
        X_test = X_test.drop(columns=['datetime'])
        X_forecast = X_forecast.drop(columns=['datetime'])

        if validation:
            X_val = X_val.drop(columns=['datetime'])

        # Drop 'product_id' column
        X_train = X_train.drop(columns=['product_id'])
        X_test = X_test.drop(columns=['product_id'])
        X_forecast = X_forecast.drop(columns=['product_id'])

        if validation:
            X_val = X_val.drop(columns=['product_id'])

        # Handle missing values
        if y_train.isnull().any():
            missing_indices = y_train[y_train.isnull()].index
            X_train = X_train.drop(index=missing_indices)
            y_train = y_train.drop(index=missing_indices)

    # Scale train, val, test, and forecast dataframes
    if validation:
        X_train, X_val, X_test, X_forecast = scale_data(X_train, X_val, X_test, X_forecast)
    else:
        X_train, X_test, X_forecast = scale_data(X_train, None, X_test, X_forecast)

    if validation:
        return data, train, val, test, forecast, X_train, y_train, X_val, y_val, X_test, y_test, X_forecast, datetime_train, datetime_val, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_val, product_id_test, product_ids, product_id_forecast
    else:
        return data, train, test, forecast, X_train, y_train, X_test, y_test, X_forecast, datetime_train, datetime_test, datetime_forecast, datetimes, product_id_train, product_id_test, product_ids, product_id_forecast
