# src/pipeline/data_processor.py

import os
import pandas as pd
from src.utils.config import DATA_PATH, TRAIN_DATA, TEST_DATA, ID_COL, TARGET_COL, DATE_COL, CITY_COL, COUNTRY_COL, LATITUDE_COL, LONGITUDE_COL

class DataProcessor:
    """
    This part handles loading, cleaning, and preprocessing of air quality data...
    """
    def __init__(self):
        """Initialize the data processor"""
        self.train_data = None
        self.test_data = None

    def load_data(self):
        """
        Load training and test datasets from CSV files.
        ...
        """
        try:
            # Path Data
            train_path = os.path.join(DATA_PATH, TRAIN_DATA)
            test_path = os.path.join(DATA_PATH, TEST_DATA)

            # Loading data
            print(f"Loading train data from: {train_path}")
            self.train_data = pd.read_csv(train_path)

            print(f"Loading test data from: {test_path}")
            self.test_data = pd.read_csv(test_path)

            # Loaded successfully
            print("Data loaded successfully.")
            return self.train_data, self.test_data
            
        except FileNotFoundError as e:
            print(f"Error loading data: {e}. Check paths in config.py.")
            raise
    
    def forward_back_fill(self, df, cols, group_col, date_col):
        """
        Fill missing values using forward and backward fill within each group.
        
        This method handles missing values in time-series data while respecting 
        geographic boundaries by processing each group independently.
        
        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame to process
        cols : list
            List of columns to fill
        group_col : str
            Column to group by (e.g., 'city')
        date_col : str
            Date column for sorting
        
        Returns
        -------
        pandas.DataFrame
            DataFrame with missing values filled
        """

        print(f"Starting to fill missing values: {cols}")
        # Arrange the data by group and date - ensure that ffill and bfill work according to the correct time logic.
        df_sorted = df.sort_values(by=[group_col, date_col])

        # group by group_col and implement ffill() and bfill()
        df_sorted[cols] = df_sorted.groupby(group_col)[cols].ffill().bfill()

        print("Filling missing values: FINISHED")

        return df_sorted
    
    def handle_missing_values(self, train_df, test_df):
        """
        Handle missing values for time-series data with geographic groupings.
        
        Process both training and test datasets city by city to maintain 
        consistency across geographic boundaries.
        
        Parameters
        ----------
        train_df : pandas.DataFrame
            Training dataset with missing values
        test_df : pandas.DataFrame
            Test dataset with missing values
        
        Returns
        -------
        tuple
            Tuple of (train_processed, test_processed) DataFrames
        """

        print("\n Starting to Handle missing values")
        
        # Defining missing values cols to fill
        cols_to_fill = [TARGET_COL]

        # Processing for Training Dataset
        # Filter existed cols in train_df
        train_cols_present = [col for col in cols_to_fill if col in train_df.columns]
        if train_cols_present:
            print(f"Processing cols in Training Dataset: {train_cols_present}")
            train_processed = self.forward_back_fill(train_df, train_cols_present, CITY_COL, DATE_COL)
        else:
            train_processed = train_df.copy()

        # Processing for Testing Dataset
        # Filter existed cols in test_df
        test_cols_present = [col for col in cols_to_fill if col in test_df.columns]
        if test_cols_present:
            print(f"Processing cols in Testing Dataset: {test_cols_present}")
            test_processed = self.forward_back_fill(test_df, test_cols_present, CITY_COL, DATE_COL)
        else:
            print("No cols needed to be processed")
            test_processed = test_df.copy()
        
        print("Handling missing values COMPLETED")
        return train_processed, test_processed