# src/pipeline/data_processor.py

import os
import pandas as pd
from sklearn.model_selection import GroupKFold
from src.utils.config import DATA_PATH, TRAIN_FILE, TEST_FILE 
from src.utils.config import ID_COL, TARGET_COL, DATE_COL, CITY_COL, COUNTRY_COL, LATITUDE_COL, LONGITUDE_COL
from src.utils.config import MISSING_THRESHOLD, N_SPLITS

class DataProcessor:
    """
    This part handles loading, cleaning, and preprocessing of air quality data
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
            train_path = os.path.join(DATA_PATH, TRAIN_FILE)
            test_path = os.path.join(DATA_PATH, TEST_FILE)

            # Loading data
            print(f"Loading train data from: {train_path}")
            self.train_data = pd.read_csv(train_path)

            print(f"Loading test data from: {test_path}")
            self.test_data = pd.read_csv(test_path)

            # Loaded successfully
            print("Data loaded COMPLETED.")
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

        print("Filling missing values COMPLETED")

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
    
    def drop_high_missing_columns(self, train_df, test_df):
        """
        Drop columns with more than MISSING_THRESHOLD proportion of missing data.
        
        Analyzes missing data patterns in training set and applies the same
        column drops to both training and test sets to maintain consistency.
        
        Parameters
        ----------
        train_df : pandas.DataFrame
            Training dataset to analyze for missing data patterns
        test_df : pandas.DataFrame
            Test dataset to apply same column drops
        
        Returns
        -------
        tuple
            Tuple of (train_cleaned, test_cleaned) DataFrames with high-missing columns removed
        """

        print("\n Starting to Drop High Missing Columns")
        
        # Calculate missing ration
        missing_ratios = train_df.isnull().sum() / len(train_df)
        
        # Choose column with missing ratio > MISSING_THRESHOLD (70%)
        cols_to_drop = missing_ratios[missing_ratios > MISSING_THRESHOLD].index.tolist()
        
        if cols_to_drop:
            print(f"These following columns will be dropped (mission ratio > {MISSING_THRESHOLD*100}%): {cols_to_drop}")
            
            # Removing these columns in both datasets
            train_cleaned = train_df.drop(columns=cols_to_drop)
            test_cleaned = test_df.drop(columns=cols_to_drop)
            
            print(f"Number of columns in training dataset: {train_df.shape[1]} -> {train_cleaned.shape[1]}")
            print(f"Number of columns in testing dataset: {test_df.shape[1]} -> {test_cleaned.shape[1]}")
        else:
            print("No column misses data reaching out the ratio.")
            train_cleaned = train_df.copy()
            test_cleaned = test_df.copy()
            
        print("Dropping High Missing Columns COMPLETED")
        return train_cleaned, test_cleaned
    
    def create_geographic_folds(self, df):
        """
        Create cross-validation folds based on geographic grouping.
        
        Generate cross-validation folds that ensure complete cities are either 
        in training or validation, never both, to prevent data leakage.
        
        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame containing data with geographic grouping column
        
        Returns
        -------
        pandas.DataFrame
            DataFrame with 'folds' column added
        """

        # Create city-based folds using GroupKFold
        gkf = GroupKFold(n_splits=N_SPLITS)

        # Create a 'fold' column to save the result
        df['fold'] = -1

        # Get cities used for fold creation
        X = df.drop(TARGET_COL, axis = 1)   # features
        y = df[TARGET_COL]  # targer
        groups = df[CITY_COL]

        # Fold creation
        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
            df.loc[val_idx, 'fold'] = fold

        print("Creating Geographic Folds COMPLETED")
        return df