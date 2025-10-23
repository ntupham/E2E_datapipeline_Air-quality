# src/pipeline/feature_engineer.py

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression

from src.utils.config import TEMPORAL_FEATURES, N_FEATURES_SELECTKBEST, N_FEATURES_RFE, DATE_COL, LATITUDE_COL, LONGITUDE_COL, TARGET_COL

class FeatureEngineer:
    """
    This part handles temporal feature extraction, geographic feature creation, categorical encoding, and feature selection.
    """

    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_columns = None
        self.label_encoders = {}
        self.feature_selector = None
        self.selected_features = None

    def extract_temporal_features(self, df, date_col='date'):
        """
        Extract temporal features from a datetime column.
        
        Create time-based features that capture seasonal and cyclical patterns 
        in air quality data for improved model performance.
        
        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame containing datetime column
        date_col : str, default='date'
            Name of the datetime column to extract features from
        
        Returns
        -------
        pandas.DataFrame
            DataFrame with additional temporal features
        """
        print(f"Starting to extract temporal features: '{date_col}' ---")
        
        # 1. Copy df to avoid warining SettingWithCopyWarning
        df_out = df.copy()
        
        # 2. Ensure date_col as datetime
        df_out[date_col] = pd.to_datetime(df_out[date_col])
        
        # 3. Extract temporal features
        df_out['year'] = df_out[date_col].dt.year
        df_out['month'] = df_out[date_col].dt.month
        df_out['day'] = df_out[date_col].dt.day
        df_out['dayofweek'] = df_out[date_col].dt.dayofweek
        df_out['quarter'] = df_out[date_col].dt.quarter
        df_out['dayofyear'] = df_out[date_col].dt.dayofyear
        
        # 4. Create the periodic characteristics
        # Month
        df_out['month_sin'] = np.sin(2 * np.pi * df_out['month'] / 12)
        df_out['month_cos'] = np.cos(2 * np.pi * df_out['month'] / 12)
        
        # Weekdays
        df_out['dayofweek_sin'] = np.sin(2 * np.pi * df_out['dayofweek'] / 7)
        df_out['dayofweek_cos'] = np.cos(2 * np.pi * df_out['dayofweek'] / 7)
        
        # Days of year
        df_out['dayofyear_sin'] = np.sin(2 * np.pi * df_out['dayofyear'] / 365)
        df_out['dayofyear_cos'] = np.cos(2 * np.pi * df_out['dayofyear'] / 365)
        
        print("Feature Engineer COMPLETED.")
        return df_out
    
    def extract_geographic_features(self, df):
        """
        Create geographic features from latitude and longitude coordinates.
        
        Generate unique location identifiers by combining coordinate information
        to help models learn location-specific pollution patterns.
        
        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame with site_latitude and site_longitude columns
        
        Returns
        -------
        pandas.DataFrame
            DataFrame with additional geographic features
        """

        print(f"Starting to extract geographic features: '{LATITUDE_COL}', '{LONGITUDE_COL}'")
        
        # 1. Copy df to avoid SettingWithCopyWarning
        df_out = df.copy()

        # 2. Definition of accuracy
        # 6 decimal digits correspond to an accuracy
        # --> helping group coordinates that are almost identical (e.g., due to float rounding errors)
        precision = 6

        # 3. Create string with precision
        lat_str = df_out[LATITUDE_COL].round(precision).astype(str)
        long_str = df_out[LONGITUDE_COL].round(precision).astype(str)

        # 4. Location = Lat + Long
        df_out['location'] = lat_str + '_' + long_str
        
        print("Geographic Feature Engineer COMPLETED.")
        return df_out
    
    def encode_categorical_features(self, train_df, test_df):
        """
        Encode categorical features for machine learning models.
        
        Convert categorical variables to numerical format while ensuring 
        consistent encoding between training and test datasets.
        
        Parameters
        ----------
        train_df : pandas.DataFrame
            Training dataset with categorical features
        test_df : pandas.DataFrame
            Test dataset with categorical features
        
        Returns
        -------
        tuple
            Tuple containing:
            - train_encoded : pandas.DataFrame
                Encoded training DataFrame
            - test_encoded : pandas.DataFrame
                Encoded test DataFrame
            - feature_cols : list
                List of column names to use as model features
        """
        print("Starting to encode categorical features")

        # 1. Copy df to avoid SettingWithCopyWarning
        train_encoded = train_df.copy()
        test_encoded = test_df.copy()

        # 2. Find categorical column
        # Collect all 'object' or 'category' columns from train_enconded
        categorical_cols = train_encoded.select_dtypes(include=['object', 'category']).columns.tolist()

        # 3. Exclude DATE_COL and TARGET_COL
        cols_to_exclude = [DATE_COL, TARGET_COL]
        categorical_cols = [col for col in categorical_cols if col not in cols_to_exclude]

        if not categorical_cols:
            print("No categorical features found to encode")
        else:
            print(f"Found categorical features to encode: {categorical_cols}")

        # Delete old dict encoder (if any)
        self.label_encoders = {}
        nan_placeholder = 'MISSING' # using for NA values

        for col in categorical_cols:
            # 4. Solving NA values (LabelEncoder cannot process NA values)
            train_encoded[col] = train_encoded[col].fillna(nan_placeholder)
            test_encoded[col] = test_encoded[col].fillna(nan_placeholder)

            # 5. Fit on ALL unique values from both train and test, preventing the 'unseen label' error on the test set
            all_categories = pd.concat([train_encoded[col], test_encoded[col]]).unique()

            le = LabelEncoder()
            le.fit(all_categories)

            # 6. Implementing TRANSFORM on train and test dataset and saving encoder
            train_encoded[col] = le.transform(train_encoded[col])
            test_encoded[col] = le.transform(test_encoded[col])
            self.label_encoders[col] = le

        # 7. Identify the final list of features
        # Include all numerical columns, excluding the target column (TARGET_COL)
        all_numerical_cols = train_encoded.select_dtypes(include = np.number).columns.tolist()
        
        if TARGET_COL in all_numerical_cols:
            all_numerical_cols.remove(TARGET_COL)

        self.feature_columns = all_numerical_cols

        print(f"Encoding COMPLETED. {len(self.feature_columns)} features identified.")
        
        return train_encoded, test_encoded, self.feature_columns
    
    def select_features_selectkbest(self, X_train, y_train, k=15):
        """
        Select features using SelectKBest with f_regression scoring.
        
        Use statistical tests to identify features with the strongest linear 
        relationships to the target variable.
        
        Parameters
        ----------
        X_train : pandas.DataFrame or numpy.ndarray
            Training features
        y_train : pandas.Series or numpy.ndarray
            Training target values
        k : int, default=15
            Number of top features to select
        
        Returns
        -------
        tuple
            Tuple containing:
            - X_train_selected : numpy.ndarray
                Training features after selection
            - selected_features : numpy.ndarray
                Names of selected features
            - feature_scores : numpy.ndarray
                Scores for all features
        """
        print(f"Starting feature selection with SelectKBest (k={k})")

        # 1. Take features from the previous step
        if self.feature_columns is None:
            raise ValueError("self.feature_columns is not set. Run encode_categorical_features first.")
        if len(self.feature_columns) != X_train.shape[1]:
            raise ValueError(f"X_train shape ({X_train.shape[1]}) does not match self.feature_columns ({len(self.feature_columns)}).")
        
        feature_names = np.array(self.feature_columns)

        # 2. Adjust k if it is larger than the number of available features
        n_features_available = len(feature_names)

        # Use N_FEATURES_SELECTKBEST from config as the main 'k' value
        # k = 15 as above is for backup
        actual_k = k

        # 2.1. Start with k not being passed in
        actual_k = k 
        
        # 2.2. If k is not the default value (15), then check the config
        if k == 15 and N_FEATURES_SELECTKBEST is not None:
             actual_k = N_FEATURES_SELECTKBEST
             print(f"Using k={actual_k} from config file.")
        
        # 2.3. Adjust k if it is larger than the number of available features
        if actual_k > n_features_available:
            print(f"Warning: k={actual_k} (from config/default) > number of features ({n_features_available}). Using k={n_features_available}.")
            actual_k = n_features_available
        else:
            print(f"Selecting {actual_k} features.")

        # 3. Initialize and fit the selector with NaN in the score
        self.feature_selector = SelectKBest(score_func=f_regression, k=actual_k)
        
        try:
            self.feature_selector.fit(X_train, y_train)
        except ValueError as e:
            print(f"CRITICAL ERROR fitting SelectKBest: {e}")
            print("This error is commonly caused by NaN or Inf values in X_train or y_train.")
            print("Please ensure data is cleaned and imputed before feature selection.")
            raise e

        # 4. Get results
        feature_scores = self.feature_selector.scores_
        selected_mask = self.feature_selector.get_support()
        self.selected_features = feature_names[selected_mask]
        X_train_selected = self.feature_selector.transform(X_train)
        
        print(f"SelectKBest COMPLETED. Selected {len(self.selected_features)} features.")
        
        return X_train_selected, self.selected_features, feature_scores
    
    def select_features_rfe(self, X_train, y_train, n_features=15):
        """
        Select features using Recursive Feature Elimination.
        
        Use model-based recursive elimination to identify optimal feature 
        combinations that work well together.
        
        Parameters
        ----------
        X_train : pandas.DataFrame or numpy.ndarray
            Training features
        y_train : pandas.Series or numpy.ndarray
            Training target values
        n_features : int, default=15
            Number of features to select
        
        Returns
        -------
        tuple
            Tuple containing:
            - X_train_selected : numpy.ndarray
                Training features after selection
            - selected_features : numpy.ndarray
                Names of selected features
            - feature_rankings : numpy.ndarray
                Rankings for all features
        """
        print(f"Starting feature selection with RFE (passed n={n_features})")

        # 1. Check prerequisites (from the encode step)
        if self.feature_columns is None:
            raise ValueError("self.feature_columns is not set. Run encode_categorical_features first.")
        if len(self.feature_columns) != X_train.shape[1]:
            raise ValueError(f"X_train shape ({X_train.shape[1]}) does not match self.feature_columns ({len(self.feature_columns)}).")

        feature_names = np.array(self.feature_columns)

        # 2. Determine the number of features 'n'
        n_features_available = len(feature_names)
        actual_n = n_features   # Start with the value passed in

        # If the input value is DEFAULT (15), then check the config
        if n_features == 15 and N_FEATURES_RFE is not None:
            actual_n = N_FEATURES_RFE
            print(f"Using n_features={actual_n} from config file (N_FEATURES_RFE).")

        # 3. 'n' limit on the total number of available features
        if actual_n > n_features_available:
            print(f"Warning: n_features={actual_n} (from config/default) > available features ({n_features_available}). Using n={n_features_available}.")
            actual_n = n_features_available
        else:
            print(f"Selecting {actual_n} features.")

        # 4. Initialize Estimator (Model) and RFE
        estimator = LinearRegression()
        
        # Save the selector to 'self' so that .transform() can be used on the test set later
        self.feature_selector = RFE(estimator, n_features_to_select=actual_n, step=1)

        # 5. fit selector
        try:
            self.feature_selector.fit(X_train, y_train)
        except ValueError as e:
            print(f"CRITICAL ERROR fitting RFE: {e}")
            print("This error is commonly caused by NaN or Inf values in X_train or y_train.")
            print("Please ensure data is cleaned and imputed before feature selection.")
            raise e

        # 6. Get results
        # Ranking: 1 is the best feature
        feature_rankings = self.feature_selector.ranking_
        
        # mask True/False for selected features
        selected_mask = self.feature_selector.support_
        
        # Get the name and save it into 'self'
        self.selected_features = feature_names[selected_mask]
        
        # transform X_train
        X_train_selected = self.feature_selector.transform(X_train)
        
        print(f"RFE COMPLETED. Selected {len(self.selected_features)} features.")
        
        # 7. Return tuple
        return X_train_selected, self.selected_features, feature_rankings